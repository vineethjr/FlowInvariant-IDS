"""Phase 2: Leak-free Leave-One-Dataset-Out (LODO) fold loader and preprocessing.

For each LODO fold:
- Uses 2 source datasets' (train, val, cal) splits with integer env_id (0, 1).
- Holds out the 3rd dataset completely (all rows combined) as target test.
- Fits feature scaling strictly on source-train, then transforms val, cal, and test.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import duckdb
import numpy as np
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.data.features import get_feature_sets
from src.data.lodo_splits import DATASETS, PROCESSED_DIR

VALID_ARMS = ("erm_all", "erm_noport", "clean")
VALID_SCALERS = ("robust", "standard", "none")


@dataclass
class SplitData:
    X: np.ndarray
    y: np.ndarray
    env_id: np.ndarray | None = None


@dataclass
class LodoFold:
    target_dataset: str
    source_datasets: list[str]
    arm: str
    feature_names: list[str]
    train: SplitData
    val: SplitData
    cal: SplitData
    test: SplitData
    scaler: RobustScaler | StandardScaler | None


def get_parquet_columns(con: duckdb.DuckDBPyConnection, parquet_path: Path) -> list[str]:
    rows = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{parquet_path.as_posix()}')"
    ).fetchall()
    return [r[0] for r in rows]


def load_split_parquet(
    con: duckdb.DuckDBPyConnection,
    parquet_path: Path,
    feature_cols: list[str],
    split_filter: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    col_sql = ", ".join(f'"{c}"' for c in feature_cols)
    where_sql = f"WHERE split = '{split_filter}'" if split_filter is not None else ""
    query = (
        f'SELECT {col_sql}, "Label" '
        f"FROM read_parquet('{parquet_path.as_posix()}') {where_sql}"
    )
    df = con.execute(query).df()
    if df.empty:
        raise ValueError(f"No rows found in {parquet_path} for split={split_filter!r}")

    X = df[feature_cols].to_numpy(dtype=np.float32, copy=True)
    y = df["Label"].to_numpy(dtype=np.int64, copy=True)
    return X, y


def sanitize_features(X: np.ndarray, clip_value: float = 1e9) -> np.ndarray:
    X_clean = np.array(X, dtype=np.float32, copy=True)
    X_clean[~np.isfinite(X_clean)] = 0.0
    np.clip(X_clean, -clip_value, clip_value, out=X_clean)
    return X_clean


def fit_and_apply_scaler(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_cal: np.ndarray,
    X_test: np.ndarray,
    scaler_type: str = "robust",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, RobustScaler | StandardScaler | None]:
    if scaler_type not in VALID_SCALERS:
        raise ValueError(f"Invalid scaler_type {scaler_type!r}; expected one of {VALID_SCALERS}")
    if scaler_type == "none":
        return X_train, X_val, X_cal, X_test, None

    scaler = RobustScaler() if scaler_type == "robust" else StandardScaler()
    scaler.fit(X_train)  # Fit strictly on source-train only

    return (
        scaler.transform(X_train).astype(np.float32),
        scaler.transform(X_val).astype(np.float32),
        scaler.transform(X_cal).astype(np.float32),
        scaler.transform(X_test).astype(np.float32),
        scaler,
    )


def load_lodo_fold(
    target_dataset: str,
    arm: str = "clean",
    scaler_type: str = "robust",
    processed_dir: Path = PROCESSED_DIR,
    datasets: list[str] = DATASETS,
) -> LodoFold:
    if target_dataset not in datasets:
        raise ValueError(f"Unknown target_dataset {target_dataset!r}; expected one of {datasets}")
    if arm not in VALID_ARMS:
        raise ValueError(f"Invalid arm {arm!r}; expected one of {VALID_ARMS}")

    source_datasets = [d for d in datasets if d != target_dataset]
    paths = {d: processed_dir / f"{d}_splits.parquet" for d in datasets}
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing splits parquet for {name}: {path}")

    con = duckdb.connect()
    first_cols = get_parquet_columns(con, paths[source_datasets[0]])
    for req in ("Label", "split"):
        if req not in first_cols:
            raise ValueError(f"Missing required column {req!r} in {paths[source_datasets[0]]}")

    feature_cols = get_feature_sets(first_cols)[arm]
    for name, path in paths.items():
        cols = set(get_parquet_columns(con, path))
        missing = [c for c in feature_cols + ["Label", "split"] if c not in cols]
        if missing:
            raise ValueError(f"{name} is missing columns: {missing}")

    source_splits: dict[str, SplitData] = {}
    for split_name in ("train", "val", "cal"):
        X_parts, y_parts, env_parts = [], [], []
        for env_id, src_name in enumerate(source_datasets):
            X_s, y_s = load_split_parquet(con, paths[src_name], feature_cols, split_filter=split_name)
            X_parts.append(sanitize_features(X_s))
            y_parts.append(y_s)
            env_parts.append(np.full(len(y_s), env_id, dtype=np.int64))
        source_splits[split_name] = SplitData(
            X=np.vstack(X_parts),
            y=np.concatenate(y_parts),
            env_id=np.concatenate(env_parts),
        )

    X_test_raw, y_test = load_split_parquet(con, paths[target_dataset], feature_cols, split_filter=None)
    X_test_clean = sanitize_features(X_test_raw)

    X_tr, X_va, X_ca, X_te, scaler = fit_and_apply_scaler(
        source_splits["train"].X,
        source_splits["val"].X,
        source_splits["cal"].X,
        X_test_clean,
        scaler_type=scaler_type,
    )

    return LodoFold(
        target_dataset=target_dataset,
        source_datasets=source_datasets,
        arm=arm,
        feature_names=feature_cols,
        train=SplitData(X=X_tr, y=source_splits["train"].y, env_id=source_splits["train"].env_id),
        val=SplitData(X=X_va, y=source_splits["val"].y, env_id=source_splits["val"].env_id),
        cal=SplitData(X=X_ca, y=source_splits["cal"].y, env_id=source_splits["cal"].env_id),
        test=SplitData(X=X_te, y=y_test, env_id=None),
        scaler=scaler,
    )


def iter_lodo_folds(
    arm: str = "clean",
    scaler_type: str = "robust",
    processed_dir: Path = PROCESSED_DIR,
    datasets: list[str] = DATASETS,
) -> Iterator[LodoFold]:
    for target in datasets:
        yield load_lodo_fold(
            target_dataset=target,
            arm=arm,
            scaler_type=scaler_type,
            processed_dir=processed_dir,
            datasets=datasets,
        )