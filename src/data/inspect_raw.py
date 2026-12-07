"""Phase 1: Out-of-core raw dataset inspector using DuckDB.

Streams NF-*-v2.csv files in data/raw/ without loading them into RAM,
prints exact schema, row counts, null counts, and class distributions,
and writes docs/data_report.md.
"""

from pathlib import Path
import duckdb

RAW_DIR = Path("data/raw")
REPORT_PATH = Path("docs/data_report.md")


def find_dataset_csvs() -> list[Path]:
    return sorted(p for p in RAW_DIR.rglob("NF-*.csv") if p.is_file())


def inspect_with_duckdb(con: duckdb.DuckDBPyConnection, csv_path: Path) -> dict:
    size_mb = csv_path.stat().st_size / (1024 ** 2)
    path_str = csv_path.as_posix()

    schema_rows = con.execute(
        f"DESCRIBE SELECT * FROM read_csv_auto('{path_str}', header=true)"
    ).fetchall()
    columns = [(r[0], r[1]) for r in schema_rows]

    total_rows = con.execute(
        f"SELECT COUNT(*) FROM read_csv_auto('{path_str}', header=true)"
    ).fetchone()[0]

    label_rows = con.execute(
        f"SELECT Label, COUNT(*) AS cnt FROM read_csv_auto('{path_str}', header=true) GROUP BY Label ORDER BY Label"
    ).fetchall()

    attack_rows = con.execute(
        f"SELECT Attack, COUNT(*) AS cnt FROM read_csv_auto('{path_str}', header=true) GROUP BY Attack ORDER BY cnt DESC"
    ).fetchall()

    # Count nulls across all columns in one streaming pass
    null_exprs = ", ".join(f'SUM(CASE WHEN "{c}" IS NULL THEN 1 ELSE 0 END) AS "{c}"' for c, _ in columns)
    null_counts_tuple = con.execute(
        f"SELECT {null_exprs} FROM read_csv_auto('{path_str}', header=true)"
    ).fetchone()
    null_summary = {col: cnt for (col, _), cnt in zip(columns, null_counts_tuple) if cnt > 0}

    print(f"\n=== {csv_path.name} ({size_mb:.2f} MB) ===")
    print(f"Columns ({len(columns)}): {[c for c, _ in columns]}")
    print(f"Total rows: {total_rows:,}")
    print(f"Columns with NULLs: {null_summary if null_summary else 'None'}")
    print("Binary Label distribution:")
    for lbl, cnt in label_rows:
        print(f"  Label={lbl}: {cnt:,} ({cnt / total_rows * 100:.2f}%)")
    print("Attack category distribution:")
    for atk, cnt in attack_rows:
        print(f"  {atk}: {cnt:,} ({cnt / total_rows * 100:.2f}%)")

    return {
        "name": csv_path.name,
        "path": str(csv_path),
        "size_mb": size_mb,
        "columns": columns,
        "total_rows": total_rows,
        "label_rows": label_rows,
        "attack_rows": attack_rows,
        "null_summary": null_summary,
    }


def write_report(results: list[dict]) -> None:
    lines = [
        "# Phase 1: Real Dataset Inspection Report",
        "",
        "All numbers below were computed directly from the local CSV files using `duckdb`.",
        "",
    ]
    for r in results:
        lines.append(f"## {r['name']} ({r['size_mb']:.2f} MB)")
        lines.append(f"- **Total Rows:** {r['total_rows']:,}")
        lines.append(f"- **Total Columns:** {len(r['columns'])}")
        lines.append(f"- **Columns with NULLs:** `{r['null_summary'] if r['null_summary'] else 'None'}`")
        lines.append("")
        lines.append("### Binary Label Distribution")
        lines.append("| Label | Count | Percentage |")
        lines.append("|---|---:|---:|")
        for lbl, cnt in r["label_rows"]:
            lines.append(f"| {lbl} | {cnt:,} | {cnt / r['total_rows'] * 100:.2f}% |")
        lines.append("")
        lines.append("### Attack Category Distribution")
        lines.append("| Attack | Count | Percentage |")
        lines.append("|---|---:|---:|")
        for atk, cnt in r["attack_rows"]:
            lines.append(f"| {atk} | {cnt:,} | {cnt / r['total_rows'] * 100:.2f}% |")
        lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved report to {REPORT_PATH}")


def main() -> None:
    csv_files = find_dataset_csvs()
    if not csv_files:
        print(f"No NF-*.csv files found under {RAW_DIR.resolve()}")
        return

    con = duckdb.connect()
    results = [inspect_with_duckdb(con, p) for p in csv_files]
    write_report(results)


if __name__ == "__main__":
    main()
