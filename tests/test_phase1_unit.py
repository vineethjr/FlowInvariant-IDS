"""Phase 1: Fast synthetic-data unit tests (no multi-GB raw/processed data required)."""

from pathlib import Path
import duckdb
import pandas as pd
import pytest

from src.data import dedup, lodo_splits, stump_audit
from src.data.features import DEFAULT_ARTIFACT_COLS, IDENTITY_COLS, TARGET_COLS, get_feature_sets


def test_get_feature_sets_excludes_split_targets_and_identity() -> None:
    sample_cols = (
        IDENTITY_COLS
        + DEFAULT_ARTIFACT_COLS[:2]
        + TARGET_COLS
        + ["split", "IN_BYTES", "OUT_BYTES", "FLOW_DURATION_MILLISECONDS"]
    )
    fsets = get_feature_sets(sample_cols)

    for arm, cols in fsets.items():
        assert "split" not in cols, f"'split' leaked into {arm}"
        for t in TARGET_COLS:
            assert t not in cols, f"target {t} leaked into {arm}"

    assert "L4_SRC_PORT" in fsets["erm_all"]
    assert "L4_DST_PORT" in fsets["erm_all"]
    for id_col in IDENTITY_COLS:
        assert id_col not in fsets["erm_noport"]
        assert id_col not in fsets["clean"]

    for art in DEFAULT_ARTIFACT_COLS[:2]:
        assert art in fsets["erm_noport"]
        assert art not in fsets["clean"]


def test_assign_host_blocks_handles_mixed_host_missing_benign_edge_case() -> None:
    # 4 hosts: 3 have both attack & benign, 1 has attack only.
    # Ensures no split ends up with 0 benign or 0 attack flows.
    host_df = pd.DataFrame(
        {
            "IPV4_SRC_ADDR": ["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.4"],
            "n_benign": [100, 5, 5, 0],
            "n_attack": [10, 10, 10, 100],
        }
    )
    mapping = lodo_splits.assign_host_blocks(host_df, seed=42)
    assert set(mapping.keys()) == {"10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.4"}

    split_totals = {s: {"b": 0, "a": 0} for s in ("train", "val", "cal")}
    for _, row in host_df.iterrows():
        s = mapping[row["IPV4_SRC_ADDR"]]
        split_totals[s]["b"] += int(row["n_benign"])
        split_totals[s]["a"] += int(row["n_attack"])

    for s, totals in split_totals.items():
        assert totals["b"] > 0, f"Split '{s}' has 0 benign flows"
        assert totals["a"] > 0, f"Split '{s}' has 0 attack flows"


def test_deduplicate_dataset_and_idempotent_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert dedup.IDENTITY_COLS is IDENTITY_COLS

    raw_csv = tmp_path / "NF-SYNTH-v2.csv"
    # 3 identical attack flood flows differing only by IPV4_SRC_ADDR and L4_SRC_PORT + 1 benign flow
    df = pd.DataFrame(
        {
            "IPV4_SRC_ADDR": ["1.1.1.1", "1.1.1.2", "1.1.1.3", "2.2.2.2"],
            "IPV4_DST_ADDR": ["9.9.9.9", "9.9.9.9", "9.9.9.9", "9.9.9.9"],
            "L4_SRC_PORT": [10001, 10002, 10003, 50000],
            "L4_DST_PORT": [80, 80, 80, 443],
            "DNS_QUERY_ID": [0, 0, 0, 0],
            "FTP_COMMAND_RET_CODE": [0, 0, 0, 0],
            "IN_BYTES": [120, 120, 120, 450],
            "OUT_BYTES": [0, 0, 0, 900],
            "Label": [1, 1, 1, 0],
            "Attack": ["DoS", "DoS", "DoS", "Benign"],
        }
    )
    df.to_csv(raw_csv, index=False)

    processed_dir = tmp_path / "processed"
    report_path = tmp_path / "data_report.md"
    report_path.write_text("# Phase 1: Real Dataset Inspection Report\n\nExisting stats.\n", encoding="utf-8")

    monkeypatch.setattr(dedup, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(dedup, "REPORT_PATH", report_path)

    con = duckdb.connect()
    stats = dedup.deduplicate_dataset(con, raw_csv)
    assert stats["raw_rows"] == 4
    assert stats["dedup_rows"] == 2
    assert stats["removed"] == 2

    # Run append_dedup_report twice and verify only one Deduplication Report section exists
    dedup.append_dedup_report([stats])
    dedup.append_dedup_report([stats])
    report_text = report_path.read_text(encoding="utf-8")
    assert report_text.count("## Deduplication Report") == 1
    assert "Existing stats." in report_text


def test_build_splits_and_stump_audit_on_synthetic_parquet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for i in range(6):
        ip = f"10.0.0.{i + 1}"
        for j in range(10):
            # Benign flows have MIN_TTL=64, IN_BYTES varies; Attack flows have MIN_TTL=128
            rows.append(
                {
                    "IPV4_SRC_ADDR": ip,
                    "IPV4_DST_ADDR": "10.0.1.1",
                    "L4_SRC_PORT": 1000 + j,
                    "L4_DST_PORT": 80,
                    "DNS_QUERY_ID": 0,
                    "FTP_COMMAND_RET_CODE": 0,
                    "MIN_TTL": 64 if j % 2 == 0 else 128,
                    "IN_BYTES": 100 + j,
                    "Label": 0 if j % 2 == 0 else 1,
                    "Attack": "Benign" if j % 2 == 0 else "DDoS",
                }
            )
    dedup_df = pd.DataFrame(rows)
    dedup_parquet = processed_dir / "NF-SYNTH-v2_dedup.parquet"
    dedup_df.to_parquet(dedup_parquet, index=False)

    con = duckdb.connect()
    monkeypatch.setattr(lodo_splits, "PROCESSED_DIR", processed_dir)
    lodo_splits.build_splits_for_dataset(con, "NF-SYNTH-v2")

    splits_parquet = processed_dir / "NF-SYNTH-v2_splits.parquet"
    assert splits_parquet.exists()

    overlap = con.execute(
        f"""
        SELECT COUNT(*) FROM (
            SELECT IPV4_SRC_ADDR FROM read_parquet('{splits_parquet.as_posix()}')
            GROUP BY IPV4_SRC_ADDR HAVING COUNT(DISTINCT split) > 1
        )
        """
    ).fetchone()[0]
    assert overlap == 0

    results_csv = tmp_path / "results" / "stump_audit.csv"
    monkeypatch.setattr(stump_audit, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(stump_audit, "DATASETS", ["NF-SYNTH-v2"])
    monkeypatch.setattr(stump_audit, "RESULTS_PATH", results_csv)

    stump_audit.main()
    assert results_csv.exists()
    saved = pd.read_csv(results_csv)
    top_row = saved.iloc[0]
    assert top_row["feature"] == "MIN_TTL"
    assert top_row["mean_bacc"] == pytest.approx(1.0)
