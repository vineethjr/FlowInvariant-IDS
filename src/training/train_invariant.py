"""Phase 3: Invariant Risk Learning (IRMv1, V-REx, GroupDRO) on real NF-*-v2 LODO folds.

- Uses strictly the 'clean' feature arm (no IPs, ports, IDs, or 8 artifact cols).
- Uses E = 2 source datasets as environments (never protocol strata).
- Tunes hyperparameters (penalty_weight / eta) strictly on source validation
  (worst-environment src_val MCC). Target dataset is touched ONLY once at test time.
- Runs EdgeMLP (IRMv1, V-REx, GroupDRO) + LightGBM (GroupDRO-style env reweighting)
  across all 3 LODO folds and 5 seeds.
"""

from pathlib import Path
import random
import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.features import get_feature_sets
from src.models.losses import GroupDROState, compute_irmv1_loss, compute_vrex_loss
from src.models.mlp import EdgeMLP
from src.training.metrics import compute_all_metrics
from src.training.train_erm import DATASETS, MAX_TRAIN_PER_SOURCE, PROCESSED_DIR, RESULTS_DIR, SEEDS, load_dataset, preprocess_arrays

IRM_GRID = [0.5, 5.0, 25.0]
VREX_GRID = [0.5, 5.0, 25.0]
GDRO_ETA_GRID = [0.01, 0.1]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def worst_env_mcc(y_true: np.ndarray, probs: np.ndarray, env_id: np.ndarray) -> float:
    mccs = []
    for e in np.unique(env_id):
        mask = env_id == e
        if len(np.unique(y_true[mask])) < 2:
            continue
        mccs.append(compute_all_metrics(y_true[mask], probs[mask])["mcc"])
    return float(min(mccs)) if mccs else -1.0


def fit_invariant_mlp(
    method: str,
    hp: float,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    e_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    e_va: np.ndarray,
    seed: int,
    epochs: int = 10,
    warmup_epochs: int = 3,
    batch_size: int = 4096,
) -> tuple[EdgeMLP, float]:
    set_seed(seed)
    model = EdgeMLP(in_features=x_tr.shape[1])

    n_b = max((y_tr == 0).sum(), 1)
    n_a = max((y_tr == 1).sum(), 1)
    total = n_b + n_a
    class_weights = torch.tensor([total / (2.0 * n_b), total / (2.0 * n_a)], dtype=torch.float32)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    gdro = GroupDROState(num_envs=2, eta=hp)

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_tr),
            torch.from_numpy(y_tr.astype(np.int64)),
            torch.from_numpy(e_tr.astype(np.int64)),
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    best_state = None
    best_val_score = -1.0
    x_va_t = torch.from_numpy(x_va)

    for epoch in range(epochs):
        model.train()
        cur_pen = 0.0 if epoch < warmup_epochs else hp
        for xb, yb, eb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            if method == "IRMv1":
                loss = compute_irmv1_loss(logits, yb, eb, class_weights, penalty_weight=cur_pen)
            elif method == "V-REx":
                loss = compute_vrex_loss(logits, yb, eb, class_weights, penalty_weight=cur_pen)
            elif method == "GroupDRO":
                loss = gdro.loss(logits, yb, eb, class_weights)
            else:
                raise ValueError(method)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_probs = torch.softmax(model(x_va_t), dim=1)[:, 1].numpy()
        score = worst_env_mcc(y_va, va_probs, e_va)
        if score > best_val_score:
            best_val_score = score
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val_score


def fit_lgbm_groupdro(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    e_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    e_va: np.ndarray,
    seed: int,
) -> tuple[lgb.LGBMClassifier, float, float]:
    """GroupDRO-style environment reweighting for LightGBM tuned on src_val worst-env MCC."""
    best_model = None
    best_score = -1.0
    best_w = 0.5

    # Test source-env weightings (e0 vs e1) strictly on src_val
    for w0 in [0.2, 0.35, 0.5, 0.65, 0.8]:
        w1 = 1.0 - w0
        sample_w = np.where(e_tr == 0, w0, w1)
        clf = lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(x_tr, y_tr, sample_weight=sample_w)
        va_probs = clf.predict_proba(x_va)[:, 1]
        score = worst_env_mcc(y_va, va_probs, e_va)
        if score > best_score:
            best_score = score
            best_model = clf
            best_w = w0
    return best_model, best_score, best_w


def run_invariant_lodo() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    data = {name: load_dataset(con, name) for name in DATASETS}

    raw_cols = [c for c in data[DATASETS[0]].columns if c not in {"split", "SRC_PORT_BUCKET", "DST_PORT_BUCKET"}]
    clean_cols = get_feature_sets(raw_cols)["clean"]

    records = []

    for target_name in DATASETS:
        sources = [d for d in DATASETS if d != target_name]
        target_df = data[target_name]
        y_tg = target_df["Label"].to_numpy(dtype=np.int64)

        tr_parts, va_parts = [], []
        e_tr_parts, e_va_parts = [], []
        for idx, s in enumerate(sources):
            s_df = data[s]
            s_tr = s_df[s_df["split"] == "train"]
            if len(s_tr) > 50_000:
                s_tr = s_tr.sample(n=50_000, random_state=42)
            s_va = s_df[s_df["split"] == "val"]
            if len(s_va) > 30_000:
                s_va = s_va.sample(n=30_000, random_state=42)
            tr_parts.append(s_tr)
            va_parts.append(s_va)
            e_tr_parts.append(np.full(len(s_tr), idx, dtype=np.int64))
            e_va_parts.append(np.full(len(s_va), idx, dtype=np.int64))

        src_tr = pd.concat(tr_parts, ignore_index=True)
        src_va = pd.concat(va_parts, ignore_index=True)
        y_tr = src_tr["Label"].to_numpy(dtype=np.int64)
        y_va = src_va["Label"].to_numpy(dtype=np.int64)
        e_tr = np.concatenate(e_tr_parts)
        e_va = np.concatenate(e_va_parts)

        x_tr, x_va, x_tg = preprocess_arrays(src_tr, src_va, target_df, clean_cols)
        x_tg_t = torch.from_numpy(x_tg)

        # Tune hyperparameters on seed 42 using ONLY src_val worst-env MCC
        tuned_hps = {}
        for method, grid in [("IRMv1", IRM_GRID), ("V-REx", VREX_GRID), ("GroupDRO", GDRO_ETA_GRID)]:
            best_hp, best_s = grid[0], -1.0
            for hp in grid:
                _, s_val = fit_invariant_mlp(method, hp, x_tr, y_tr, e_tr, x_va, y_va, e_va, seed=42)
                if s_val > best_s:
                    best_s = s_val
                    best_hp = hp
            tuned_hps[method] = best_hp
            print(f"[Fold Target={target_name}] Tuned {method} hp={best_hp} (src_val worst-env MCC={best_s:.4f})", flush=True)

        # Tune LightGBM GroupDRO weight w0 once on seed 42 using ONLY src_val
        _, gbm_tune_s, best_w = fit_lgbm_groupdro(x_tr, y_tr, e_tr, x_va, y_va, e_va, seed=42)
        print(f"[Fold Target={target_name}] Tuned LightGBM GroupDRO w0={best_w} (src_val worst-env MCC={gbm_tune_s:.4f})", flush=True)

        # Run all 5 seeds with the source-tuned hyperparameters
        for seed in SEEDS:
            for method in ["IRMv1", "V-REx", "GroupDRO"]:
                model, val_s = fit_invariant_mlp(
                    method, tuned_hps[method], x_tr, y_tr, e_tr, x_va, y_va, e_va, seed=seed
                )
                model.eval()
                with torch.no_grad():
                    tg_probs = torch.softmax(model(x_tg_t), dim=1)[:, 1].numpy()
                m = compute_all_metrics(y_tg, tg_probs)
                records.append({
                    "target": target_name,
                    "model": "EdgeMLP",
                    "method": method,
                    "hp": tuned_hps[method],
                    "src_val_worst_mcc": val_s,
                    "seed": seed,
                    **m,
                })

            # LightGBM GroupDRO-style reweighting with tuned w0
            sample_w = np.where(e_tr == 0, best_w, 1.0 - best_w)
            gbm_gdro = lgb.LGBMClassifier(
                n_estimators=200,
                max_depth=6,
                num_leaves=31,
                learning_rate=0.05,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
            gbm_gdro.fit(x_tr, y_tr, sample_weight=sample_w)
            gbm_val_s = worst_env_mcc(y_va, gbm_gdro.predict_proba(x_va)[:, 1], e_va)
            gbm_probs = gbm_gdro.predict_proba(x_tg)[:, 1]
            gbm_m = compute_all_metrics(y_tg, gbm_probs)
            records.append({
                "target": target_name,
                "model": "LightGBM",
                "method": "GroupDRO-Reweight",
                "hp": best_w,
                "src_val_worst_mcc": gbm_val_s,
                "seed": seed,
                **gbm_m,
            })
        print(f"Completed all 5 seeds for Fold Target={target_name}", flush=True)
        pd.DataFrame(records).to_csv(RESULTS_DIR / "invariant_results.csv", index=False)

    res_df = pd.DataFrame(records)
    res_df.to_csv(RESULTS_DIR / "invariant_results.csv", index=False)

    print("\n=== LODO Invariant Results Summary (clean arm, mean across 5 seeds) ===")
    summary = res_df.groupby(["target", "model", "method"])[
        ["accuracy", "benign_recall", "attack_recall", "macro_f1", "mcc", "auroc"]
    ].mean()
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    run_invariant_lodo()
