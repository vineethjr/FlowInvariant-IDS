"""Phase 2: Reproducible 3-fold, 5-seed Leave-One-Dataset-Out (LODO) ERM baselines.

Trains and evaluates:
- Dummy baselines (always_attack, always_benign)
- LightGBM & EdgeMLP across 4 ERM arms:
  1. erm_all (leaky reference: includes L4_SRC_PORT, L4_DST_PORT + artifacts)
  2. erm_portbucket (coarsened IANA port buckets + artifacts)
  3. erm_noport (identity cols removed, artifacts kept)
  4. clean (identity cols + 8 approved artifact cols removed)

Strict zero-leakage rule: scalers, medians, class weights, and early stopping
use ONLY the two source datasets' train/val splits. Target data is touched ONLY
once for final metric computation.
"""

from pathlib import Path
import random
import duckdb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, TensorDataset

from src.data.features import add_port_buckets, get_feature_sets
from src.models.gbm import build_lgbm_classifier
from src.models.mlp import EdgeMLP
from src.training.metrics import compute_all_metrics, compute_dummy_baselines

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
DATASETS = ["NF-UNSW-NB15-v2", "NF-ToN-IoT-v2", "NF-BoT-IoT-v2"]
SEEDS = [42, 101, 202, 303, 404]
ARMS = ["erm_all", "erm_portbucket", "erm_noport", "clean"]
MAX_TRAIN_PER_SOURCE = 150_000


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_dataset(con: duckdb.DuckDBPyConnection, name: str) -> pd.DataFrame:
    path = PROCESSED_DIR / f"{name}_splits.parquet"
    df = con.execute(f"SELECT * FROM read_parquet('{path.as_posix()}')").df()
    return add_port_buckets(df)


def preprocess_arrays(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit imputation + log1p + RobustScaler ONLY on train_df; transform val & target."""
    def _clean(df: pd.DataFrame) -> np.ndarray:
        arr = df[feature_cols].to_numpy(dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        return np.clip(arr, -1e15, 1e15)

    x_tr = _clean(train_df)
    x_va = _clean(val_df)
    x_tg = _clean(target_df)

    # Source-train-only median imputation
    medians = np.nanmedian(x_tr, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    for arr in (x_tr, x_va, x_tg):
        inds = np.where(np.isnan(arr))
        arr[inds] = np.take(medians, inds[1])

    # log1p on non-negative features (determined strictly from source train min >= 0)
    non_neg_mask = np.min(x_tr, axis=0) >= 0.0
    for arr in (x_tr, x_va, x_tg):
        arr[:, non_neg_mask] = np.log1p(arr[:, non_neg_mask])

    scaler = RobustScaler()
    x_tr = scaler.fit_transform(x_tr).astype(np.float32)
    x_va = scaler.transform(x_va).astype(np.float32)
    x_tg = scaler.transform(x_tg).astype(np.float32)

    # Clip extreme post-scaling outliers to keep MLP gradients stable
    return (
        np.clip(x_tr, -20.0, 20.0),
        np.clip(x_va, -20.0, 20.0),
        np.clip(x_tg, -20.0, 20.0),
    )


def train_eval_mlp(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_tg: np.ndarray,
    seed: int,
    epochs: int = 15,
    batch_size: int = 2048,
) -> np.ndarray:
    set_seed(seed)
    model = EdgeMLP(in_features=x_tr.shape[1])

    n_b = max((y_tr == 0).sum(), 1)
    n_a = max((y_tr == 1).sum(), 1)
    total = n_b + n_a
    weights = torch.tensor([total / (2.0 * n_b), total / (2.0 * n_a)], dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr.astype(np.int64))),
        batch_size=batch_size,
        shuffle=True,
    )

    best_state = None
    best_val_mcc = -1.0
    x_va_t = torch.from_numpy(x_va)

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_probs = torch.softmax(model(x_va_t), dim=1)[:, 1].numpy()
        val_mcc = compute_all_metrics(y_va, va_probs)["mcc"]
        if val_mcc > best_val_mcc:
            best_val_mcc = val_mcc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        tg_probs = torch.softmax(model(torch.from_numpy(x_tg)), dim=1)[:, 1].numpy()
    return tg_probs


def run_lodo() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    data = {name: load_dataset(con, name) for name in DATASETS}

    raw_cols = [c for c in data[DATASETS[0]].columns if c not in {"split", "SRC_PORT_BUCKET", "DST_PORT_BUCKET"}]
    feature_sets = get_feature_sets(raw_cols)

    records = []
    attack_records = []

    for target_name in DATASETS:
        sources = [d for d in DATASETS if d != target_name]
        target_df = data[target_name]
        y_tg = target_df["Label"].to_numpy(dtype=np.int64)

        # Dummy baselines for this target
        dummies = compute_dummy_baselines(y_tg)
        for d_name, d_metrics in dummies.items():
            records.append({"target": target_name, "model": d_name, "arm": "dummy", "seed": 0, **d_metrics})

        # Build source train & val (strictly capped per source for balanced training)
        tr_parts, va_parts = [], []
        for s in sources:
            s_df = data[s]
            s_tr = s_df[s_df["split"] == "train"]
            if len(s_tr) > MAX_TRAIN_PER_SOURCE:
                s_tr = s_tr.sample(n=MAX_TRAIN_PER_SOURCE, random_state=42)
            s_va = s_df[s_df["split"] == "val"]
            if len(s_va) > 60_000:
                s_va = s_va.sample(n=60_000, random_state=42)
            tr_parts.append(s_tr)
            va_parts.append(s_va)

        src_tr = pd.concat(tr_parts, ignore_index=True)
        src_va = pd.concat(va_parts, ignore_index=True)
        y_tr = src_tr["Label"].to_numpy(dtype=np.int64)
        y_va = src_va["Label"].to_numpy(dtype=np.int64)

        for arm in ARMS:
            fcols = feature_sets[arm]
            x_tr, x_va, x_tg = preprocess_arrays(src_tr, src_va, target_df, fcols)

            for seed in SEEDS:
                # 1. LightGBM
                gbm = build_lgbm_classifier(seed=seed)
                gbm.fit(x_tr, y_tr)
                gbm_probs = gbm.predict_proba(x_tg)[:, 1]
                gbm_m = compute_all_metrics(y_tg, gbm_probs)
                records.append({"target": target_name, "model": "LightGBM", "arm": arm, "seed": seed, **gbm_m})

                # 2. EdgeMLP
                mlp_probs = train_eval_mlp(x_tr, y_tr, x_va, y_va, x_tg, seed=seed)
                mlp_m = compute_all_metrics(y_tg, mlp_probs)
                records.append({"target": target_name, "model": "EdgeMLP", "arm": arm, "seed": seed, **mlp_m})

                # Record per-attack-family recall for seed 42
                if seed == 42:
                    for m_label, probs in [("LightGBM", gbm_probs), ("EdgeMLP", mlp_probs)]:
                        preds = (probs >= 0.5).astype(int)
                        for atk_name, grp_idx in target_df.groupby("Attack").groups.items():
                            idx = np.asarray(list(grp_idx))
                            true_lbl = y_tg[idx][0]
                            recall = float((preds[idx] == true_lbl).mean())
                            attack_records.append({
                                "target": target_name,
                                "model": m_label,
                                "arm": arm,
                                "attack_family": atk_name,
                                "count": len(idx),
                                "recall": recall,
                            })

            print(f"Completed Fold Target={target_name} | Arm={arm}")

    res_df = pd.DataFrame(records)
    res_df.to_csv(RESULTS_DIR / "erm_baselines.csv", index=False)
    pd.DataFrame(attack_records).to_csv(RESULTS_DIR / "erm_per_attack.csv", index=False)

    summary = (
        res_df.groupby(["target", "model", "arm"])[["accuracy", "benign_recall", "attack_recall", "macro_f1", "mcc", "auroc"]]
        .agg(["mean", "std"])
    )
    print("\n=== LODO ERM Baseline Summary (mean across 5 seeds) ===")
    mean_only = res_df.groupby(["target", "model", "arm"])[
        ["accuracy", "benign_recall", "attack_recall", "macro_f1", "mcc", "auroc"]
    ].mean()
    print(mean_only.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    run_lodo()
