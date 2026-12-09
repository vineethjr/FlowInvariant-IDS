"""Phase 1: Out-of-core deduplication and Parquet conversion using DuckDB.

Performs:
1. Exact-row deduplication count (all 45 columns)
2. Feature-space near-duplicate removal (37 non-identity features + Label)
   so DDoS floods differing only in random source ports/IPs are collapsed.
3. Saves deduplicated Parquet files to data/processed/ and updates docs/data_report.md.
"""

from pathlib import Path
import duckdb
from src.data.features import IDENTITY_COLS

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
REPORT_PATH = Path("docs/data_report.md")


def find_dataset_csvs() -> list[Path]:
    return sorted(p for p in RAW_DIR.rglob("NF-*.csv") if p.is_file())


def deduplicate_dataset(con: duckdb.DuckDBPyConnection, csv_path: Path) -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    stem = csv_path.stem  # e.g., NF-UNSW-NB15-v2
    out_parquet = PROCESSED_DIR / f"{stem}_dedup.parquet"
    path_str = csv_path.as_posix()

    schema_rows = con.execute(
        f"DESCRIBE SELECT * FROM read_csv_auto('{path_str}', header=true)"
    ).fetchall()
    all_cols = [r[0] for r in schema_rows]
    dedup_key_cols = [c for c in all_cols if c not in IDENTITY_COLS and c != "Attack"]
    non_key_cols = [c for c in all_cols if c not in dedup_key_cols]
    key_list_sql = ", ".join(f'"{c}"' for c in dedup_key_cols)
    agg_list_sql = ", ".join(f'MIN("{c}") AS "{c}"' for c in non_key_cols)

    raw_rows = con.execute(
        f"SELECT COUNT(*) FROM read_csv_auto('{path_str}', header=true)"
    ).fetchone()[0]

    # Collapse near-duplicates via streaming GROUP BY (much lower RAM than window sort)
    query = f"""
    COPY (
        SELECT {key_list_sql}, {agg_list_sql}
        FROM read_csv_auto('{path_str}', header=true)
        GROUP BY {key_list_sql}
    ) TO '{out_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """
    con.execute(query)

    dedup_rows = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{out_parquet.as_posix()}')"
    ).fetchone()[0]

    label_rows = con.execute(
        f"SELECT Label, COUNT(*) FROM read_parquet('{out_parquet.as_posix()}') GROUP BY Label ORDER BY Label"
    ).fetchall()

    unique_src_ips = con.execute(
        f"SELECT COUNT(DISTINCT IPV4_SRC_ADDR) FROM read_parquet('{out_parquet.as_posix()}')"
    ).fetchone()[0]

    removed = raw_rows - dedup_rows
    removed_pct = (removed / raw_rows) * 100 if raw_rows else 0.0

    print(f"\n=== Deduplicated: {stem} ===")
    print(f"  Raw rows:        {raw_rows:,}")
    print(f"  Unique rows:     {dedup_rows:,} (removed {removed:,} duplicates = {removed_pct:.2f}%)")
    print(f"  Unique Src IPs:  {unique_src_ips:,}")
    for lbl, cnt in label_rows:
        print(f"  Label={lbl}:        {cnt:,} ({cnt / dedup_rows * 100:.2f}%)")
    print(f"  Saved Parquet:   {out_parquet} ({out_parquet.stat().st_size / (1024**2):.2f} MB)")

    return {
        "name": stem,
        "raw_rows": raw_rows,
        "dedup_rows": dedup_rows,
        "removed": removed,
        "removed_pct": removed_pct,
        "unique_src_ips": unique_src_ips,
        "label_rows": label_rows,
        "parquet_mb": out_parquet.stat().st_size / (1024 ** 2),
    }


def append_dedup_report(stats: list[dict]) -> None:
    lines = [
        "",
        "---",
        "",
        "## Deduplication Report (Feature-Space Near-Duplicate Removal)",
        "",
        "Duplicates removed across all 37 non-identity flow features + `Label` (collapsing flood copies that only vary by random source port/IP).",
        "",
        "| Dataset | Raw Rows | Deduplicated Rows | Removed (%) | Unique Src IPs | Dedup Benign (0) | Dedup Attack (1) | Parquet Size |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in stats:
        lbl_map = dict(s["label_rows"])
        b_cnt = lbl_map.get(0, 0)
        a_cnt = lbl_map.get(1, 0)
        lines.append(
            f"| {s['name']} | {s['raw_rows']:,} | {s['dedup_rows']:,} | "
            f"{s['removed']:,} ({s['removed_pct']:.2f}%) | {s['unique_src_ips']:,} | "
            f"{b_cnt:,} ({b_cnt/s['dedup_rows']*100:.2f}%) | {a_cnt:,} ({a_cnt/s['dedup_rows']*100:.2f}%) | "
            f"{s['parquet_mb']:.2f} MB |"
        )
    section = "\n".join(lines) + "\n"
    marker = "## Deduplication Report"
    if REPORT_PATH.exists():
        existing = REPORT_PATH.read_text(encoding="utf-8")
        if marker in existing:
            idx = existing.find("\n---\n\n" + marker)
            if idx == -1:
                idx = existing.find(marker)
            existing = existing[:idx].rstrip()
        REPORT_PATH.write_text((existing + "\n" + section).lstrip("\n"), encoding="utf-8")
    else:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(section.lstrip("\n"), encoding="utf-8")
    print(f"\nUpdated deduplication report in {REPORT_PATH}")


def main() -> None:
    csv_files = find_dataset_csvs()
    if not csv_files:
        print("No NF-*.csv files found in data/raw.")
        return
    con = duckdb.connect()
    # Cap memory to stay safe on 16 GB RAM laptops and allow temp disk spill
    con.execute("SET memory_limit='8GB';")
    con.execute("SET threads=2;")
    con.execute("SET preserve_insertion_order=false;")
    con.execute("SET temp_directory='data/processed/duckdb_tmp';")
    stats = [deduplicate_dataset(con, p) for p in csv_files]
    append_dedup_report(stats)


if __name__ == "__main__":
    main()
