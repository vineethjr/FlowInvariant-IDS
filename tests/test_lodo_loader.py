"""Unit tests for leak-free LODO fold loader using tiny synthetic Parquet files."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.data.features import DEFAULT_ARTIFACT_COLS, IDENTITY_COLS, TARGET_COLS
from src.data.lodo_loader import iter_lodo_folds, load_lodo_fold

SYNTH_DATASETS = ["DS-A", "DS-B", "DS-C"]


def _write_synth_splits(
    processed_dir: Path,
    name: str,
    in_bytes_offset: float = 0.0,
    inject_bad_values: bool = False,
) -> None:
    rows = []
    for idx, split in enumerate(("train", "train", "val", "cal")):
        for label in (0, 1):
            in_b = 10.0 + idx + label + in_bytes_offset
            out_b = 20.0 + idx * 2 + label
            if inject_bad_values and idx == 0 and label == 0:
                in_b = np.inf
                out_b = np.nan
            rows.append(
                {
                    "IPV4_SRC_ADDR": f"10.0.{idx}.1",
                    "IPV4_DST_ADDR": "10.0.9.9",
                    "L4_SRC_PORT": 1000 + idx,
                    "L4_DST_PORT": 80,
                    "DNS_QUERY_ID": 0,
                    "FTP_COMMAND_RET_CODE": 0,
                    "MIN_TTL": 64,
                    "IN_BYTES": in_b,
                    "OUT_BYTES": out_b,
                    "Label": label,
                    "Attack": "Benign" if label == 0 else "DoS",
                    "split": split,
                }
            )
    df = pd.DataFrame(rows)
    df.to_parquet(processed_dir / f"{name}_splits.parquet", index=False)


def test_lodo_fold_disjointness_and_full_target_test(tmp_path: Path) -> None:
    for name in SYNTH_DATASETS:
        _write_synth_splits(tmp_path, name)

    fold = load_lodo_fold("DS-C", arm="clean", scaler_type="none", processed_dir=tmp_path, datasets=SYNTH_DATASETS)
    assert fold.target_dataset == "DS-C"
    assert fold.source_datasets == ["DS-A", "DS-B"]
    # Each dataset has 4 train, 2 val, 2 cal rows -> 2 sources = 8 train, 4 val, 4 cal
    assert len(fold.train.y) == 8
    assert len(fold.val.y) == 4
    assert len(fold.cal.y) == 4
    # Target test combines all 8 rows of DS-C
    assert len(fold.test.y) == 8
    assert fold.test.env_id is None


def test_zero_scaler_leakage_from_target_test(tmp_path: Path) -> None:
    _write_synth_splits(tmp_path, "DS-A", in_bytes_offset=0.0)
    _write_synth_splits(tmp_path, "DS-B", in_bytes_offset=0.0)
    _write_synth_splits(tmp_path, "DS-C", in_bytes_offset=0.0)
    fold_normal = load_lodo_fold("DS-C", arm="clean", scaler_type="standard", processed_dir=tmp_path, datasets=SYNTH_DATASETS)

    # Overwrite target DS-C with massive values; train/val/cal scaled values must stay identical
    _write_synth_splits(tmp_path, "DS-C", in_bytes_offset=1_000_000.0)
    fold_extreme = load_lodo_fold("DS-C", arm="clean", scaler_type="standard", processed_dir=tmp_path, datasets=SYNTH_DATASETS)

    np.testing.assert_allclose(fold_normal.train.X, fold_extreme.train.X, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(fold_normal.val.X, fold_extreme.val.X, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(fold_normal.cal.X, fold_extreme.cal.X, rtol=1e-6, atol=1e-6)


def test_feature_arm_and_split_exclusion(tmp_path: Path) -> None:
    for name in SYNTH_DATASETS:
        _write_synth_splits(tmp_path, name)

    fold = load_lodo_fold("DS-C", arm="clean", scaler_type="robust", processed_dir=tmp_path, datasets=SYNTH_DATASETS)
    assert "split" not in fold.feature_names
    for col in IDENTITY_COLS + TARGET_COLS + [DEFAULT_ARTIFACT_COLS[0]]:
        assert col not in fold.feature_names
    assert fold.feature_names == ["IN_BYTES", "OUT_BYTES"]
    assert fold.train.X.shape[1] == len(fold.feature_names)


def test_env_id_integrity(tmp_path: Path) -> None:
    for name in SYNTH_DATASETS:
        _write_synth_splits(tmp_path, name)

    fold = load_lodo_fold("DS-B", arm="clean", scaler_type="robust", processed_dir=tmp_path, datasets=SYNTH_DATASETS)
    assert fold.source_datasets == ["DS-A", "DS-C"]
    assert set(np.unique(fold.train.env_id)) == {0, 1}
    assert np.sum(fold.train.env_id == 0) == 4
    assert np.sum(fold.train.env_id == 1) == 4


def test_sanitize_handles_inf_and_nan(tmp_path: Path) -> None:
    _write_synth_splits(tmp_path, "DS-A", inject_bad_values=True)
    _write_synth_splits(tmp_path, "DS-B")
    _write_synth_splits(tmp_path, "DS-C", inject_bad_values=True)

    fold = load_lodo_fold("DS-C", arm="clean", scaler_type="robust", processed_dir=tmp_path, datasets=SYNTH_DATASETS)
    assert np.isfinite(fold.train.X).all()
    assert np.isfinite(fold.test.X).all()
    assert fold.train.X.dtype == np.float32


def test_iter_lodo_folds_yields_all_three_folds(tmp_path: Path) -> None:
    for name in SYNTH_DATASETS:
        _write_synth_splits(tmp_path, name)

    folds = list(iter_lodo_folds(arm="clean", scaler_type="robust", processed_dir=tmp_path, datasets=SYNTH_DATASETS))
    assert [f.target_dataset for f in folds] == SYNTH_DATASETS