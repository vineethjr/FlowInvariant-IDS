"""Phase 1: Automated leakage and schema-hygiene tests."""

from pathlib import Path
import duckdb
import pytest
from src.data.features import IDENTITY_COLS, get_feature_sets

PROCESSED_DIR = Path("data/processed")
DATASETS = ["NF-UNSW-NB15-v2", "NF-ToN-IoT-v2", "NF-BoT-IoT-v2"]


@pytest.mark.parametrize("name", DATASETS)
def test_zero_host_overlap_across_splits(name: str) -> None:
    path = PROCESSED_DIR / f"{name}_splits.parquet"
    assert path.exists(), f"Missing splits parquet: {path}"
    con = duckdb.connect()
    overlap = con.execute(
        f"""
        SELECT COUNT(*) FROM (
            SELECT IPV4_SRC_ADDR
            FROM read_parquet('{path.as_posix()}')
            GROUP BY IPV4_SRC_ADDR
            HAVING COUNT(DISTINCT split) > 1
        )
        """
    ).fetchone()[0]
    assert overlap == 0, f"{name}: {overlap} hosts appear in multiple splits!"


@pytest.mark.parametrize("name", DATASETS)
def test_all_splits_have_both_classes(name: str) -> None:
    path = PROCESSED_DIR / f"{name}_splits.parquet"
    con = duckdb.connect()
    rows = con.execute(
        f"""
        SELECT split,
               SUM(CASE WHEN Label = 0 THEN 1 ELSE 0 END) AS b,
               SUM(CASE WHEN Label = 1 THEN 1 ELSE 0 END) AS a
        FROM read_parquet('{path.as_posix()}')
        GROUP BY split
        """
    ).fetchall()
    assert len(rows) == 3, f"{name}: expected 3 splits (train, val, cal), got {len(rows)}"
    for split, b, a in rows:
        assert b > 0 and a > 0, f"{name} split '{split}' missing a class: benign={b}, attack={a}"


def test_clean_features_exclude_all_identity_cols() -> None:
    path = PROCESSED_DIR / f"{DATASETS[0]}_splits.parquet"
    con = duckdb.connect()
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path.as_posix()}')").fetchall()]
    cols = [c for c in cols if c != "split"]
    fsets = get_feature_sets(cols)
    for id_col in IDENTITY_COLS:
        assert id_col not in fsets["erm_noport"], f"{id_col} leaked into erm_noport!"
        assert id_col not in fsets["clean"], f"{id_col} leaked into clean!"
