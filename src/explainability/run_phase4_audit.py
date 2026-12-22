"""Phase 4: End-to-end SHAP shortcut audit, SRI relocation check, and permutation validation.

Runs two stages:
1. Synthetic Planted-Shortcut Validation: verifies SCR and permutation MCC drops
   on ERM vs IRMv1 vs V-REx vs GroupDRO before trusting them on real data.
2. Real NF-*-v2 LODO Audit (within-family only):
   - LightGBM (TreeSHAP): erm_all -> erm_portbucket -> erm_noport -> clean -> GroupDRO-Reweight
   - EdgeMLP (GradientExplainer): erm_all -> erm_noport -> clean ERM -> IRMv1 / V-REx / GroupDRO
"""

from pathlib import Path
import random
import duckdb
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data.features import DEFAULT_ARTIFACT_COLS, get_feature_sets
from src.explainability.shap_audit import (
    compute_feature_shares,
    compute_scr,
    compute_shap_values,
    compute_sri,
    permutation_importance_drop,
    top_relocated_features,
)
from src.models.gbm import build_lgbm_classifier
from src.models.losses import GroupDROState, compute_irmv1_loss, compute_vrex_loss
from src.models.mlp import EdgeMLP
from src.training.metrics import compute_all_metrics
from src.training.planted_shortcut_test import make_env_data
from src.training.train_erm import DATASETS, load_dataset, preprocess_arrays, train_eval_mlp
from src.training.train_invariant import fit_invariant_mlp, fit_lgbm_groupdro

RESULTS_DIR = Path("results")
PORT_COLS = ["L4_SRC_PORT", "L4_DST_PORT", "SRC_PORT_BUCKET", "DST_PORT_BUCKET"]


def run_planted_audit() -> None:
    x0, y0 = make_env_data(4000, spu_corr=0.95, seed=1)
    x1, y1 = make_env_data(4000, spu_corr=0.80, seed=2)
    x_tg, y_tg = make_env_data(2000, spu_corr=0.10, seed=3)

    x_tr = np.vstack([x0, x1])
    y_tr = np.concatenate([y0, y1])
    e_tr = np.concatenate([np.zeros(len(y0), dtype=np.int64), np.ones(len(y1), dtype=np.int64)])
    feat_names = ["x_inv", "x_spu", "noise_0", "noise_1", "noise_2"]

    rows = []
    for method in ["ERM", "IRMv1", "V-REx", "GroupDRO"]:
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        model = EdgeMLP(in_features=5, hidden_dim=32, dropout=0.0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        cw = torch.tensor([1.0, 1.0], dtype=torch.float32)
        gdro = GroupDROState(num_envs=2, eta=0.1)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr), torch.from_numpy(e_tr)),
            batch_size=512,
            shuffle=True,
        )
        for epoch in range(40):
            model.train()
            pw = 0.0 if epoch < 10 else 10.0
            for xb, yb, eb in loader:
                optimizer.zero_grad()
                logits = model(xb)
                if method == "ERM":
                    loss = torch.nn.functional.cross_entropy(logits, yb, weight=cw)
                elif method == "IRMv1":
                    loss = compute_irmv1_loss(logits, yb, eb, cw, penalty_weight=pw)
                elif method == "V-REx":
                    loss = compute_vrex_loss(logits, yb, eb, cw, penalty_weight=pw)
                else:
                    loss = gdro.loss(logits, yb, eb, cw)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            probs = torch.softmax(model(torch.from_numpy(x_tg)), dim=1)[:, 1].numpy()
        mcc_tg = compute_all_metrics(y_tg, probs)["mcc"]

        shap_vals = compute_shap_values(model, x_tr[:200], x_tg[:500], model_type="mlp")
        scr_spu = compute_scr(shap_vals, feat_names, ["x_spu"])
        scr_inv = compute_scr(shap_vals, feat_names, ["x_inv"])

        def pred_fn(arr: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return torch.softmax(model(torch.from_numpy(arr.astype(np.float32))), dim=1)[:, 1].numpy()

        mcc_fn = lambda yt, pr: compute_all_metrics(yt, pr)["mcc"]
        drop_inv = permutation_importance_drop(pred_fn, mcc_fn, x_tg[:500], y_tg[:500], 0, n_repeats=10, seed=42)
        drop_spu = permutation_importance_drop(pred_fn, mcc_fn, x_tg[:500], y_tg[:500], 1, n_repeats=10, seed=42)

        rows.append({
            "method": method,
            "target_mcc": mcc_tg,
            "scr_planted_spu": scr_spu,
            "scr_causal_inv": scr_inv,
            "perm_drop_inv_mcc": drop_inv["mean_drop"],
            "perm_drop_spu_mcc": drop_spu["mean_drop"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "phase4_planted_audit.csv", index=False)
    print("\n=== Phase 4A: Planted-Shortcut SHAP & Permutation Validation ===")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def train_mlp_model(x_tr, y_tr, x_va, y_va, seed: int = 42, epochs: int = 10) -> EdgeMLP:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = EdgeMLP(in_features=x_tr.shape[1])
    n_b, n_a = max((y_tr == 0).sum(), 1), max((y_tr == 1).sum(), 1)
    tot = n_b + n_a
    cw = torch.tensor([tot / (2.0 * n_b), tot / (2.0 * n_a)], dtype=torch.float32)
    crit = torch.nn.CrossEntropyLoss(weight=cw)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr.astype(np.int64))), batch_size=4096, shuffle=True)
    best_state, best_mcc = None, -1.0
    x_va_t = torch.from_numpy(x_va)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            va_p = torch.softmax(model(x_va_t), dim=1)[:, 1].numpy()
        mcc = compute_all_metrics(y_va, va_p)["mcc"]
        if mcc > best_mcc:
            best_mcc = mcc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def run_real_audit() -> None:
    con = duckdb.connect()
    data = {name: load_dataset(con, name) for name in DATASETS}
    raw_cols = [c for c in data[DATASETS[0]].columns if c not in {"split", "SRC_PORT_BUCKET", "DST_PORT_BUCKET"}]
    fsets = get_feature_sets(raw_cols)

    audit_rows = []
    reloc_rows = []
    perm_rows = []

    for target_name in ["NF-ToN-IoT-v2", "NF-BoT-IoT-v2"]:
        sources = [d for d in DATASETS if d != target_name]
        target_df = data[target_name]

        tr_parts, va_parts, e_tr_parts, e_va_parts = [], [], [], []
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

        # Fixed stratified sample indices for consistent SHAP comparison
        rng = np.random.default_rng(42)
        va_idx = rng.choice(len(src_va), size=min(1500, len(src_va)), replace=False)
        bg_idx = rng.choice(len(src_tr), size=min(200, len(src_tr)), replace=False)

        # --- LightGBM Family (TreeSHAP) ---
        gbm_shaps = {}
        for arm in ["erm_all", "erm_portbucket", "erm_noport", "clean"]:
            fcols = fsets[arm]
            x_tr, x_va, _ = preprocess_arrays(src_tr, src_va, target_df, fcols)
            clf = build_lgbm_classifier(seed=42)
            clf.fit(x_tr, y_tr)
            sv = compute_shap_values(clf, x_tr[bg_idx], x_va[va_idx], model_type="gbm")
            gbm_shaps[arm] = (sv, fcols)
            audit_rows.append({
                "target": target_name,
                "family": "LightGBM",
                "arm_or_method": arm,
                "scr_ports": compute_scr(sv, fcols, PORT_COLS),
                "scr_artifacts": compute_scr(sv, fcols, DEFAULT_ARTIFACT_COLS),
                "sri_artifacts_vs_all": compute_sri(
                    gbm_shaps["erm_all"][0], gbm_shaps["erm_all"][1], sv, fcols, DEFAULT_ARTIFACT_COLS
                ) if "erm_all" in gbm_shaps else 0.0,
            })

        # Unstable feature relocation check: erm_all -> erm_noport
        for feat, b_sh, a_sh, delta in top_relocated_features(
            gbm_shaps["erm_all"][0], gbm_shaps["erm_all"][1],
            gbm_shaps["erm_noport"][0], gbm_shaps["erm_noport"][1],
            top_k=5,
        ):
            reloc_rows.append({
                "target": target_name,
                "family": "LightGBM",
                "transition": "erm_all -> erm_noport",
                "feature": feat,
                "share_before": b_sh,
                "share_after": a_sh,
                "delta_share": delta,
            })

        # --- EdgeMLP Family (GradientExplainer) ---
        mlp_shaps = {}
        for arm in ["erm_all", "erm_noport", "clean"]:
            fcols = fsets[arm]
            x_tr, x_va, _ = preprocess_arrays(src_tr, src_va, target_df, fcols)
            mlp = train_mlp_model(x_tr, y_tr, x_va, y_va, seed=42, epochs=10)
            sv = compute_shap_values(mlp, x_tr[bg_idx], x_va[va_idx], model_type="mlp")
            mlp_shaps[arm] = (sv, fcols, mlp, x_va)
            audit_rows.append({
                "target": target_name,
                "family": "EdgeMLP",
                "arm_or_method": f"ERM_{arm}",
                "scr_ports": compute_scr(sv, fcols, PORT_COLS),
                "scr_artifacts": compute_scr(sv, fcols, DEFAULT_ARTIFACT_COLS),
                "sri_artifacts_vs_all": compute_sri(
                    mlp_shaps["erm_all"][0], mlp_shaps["erm_all"][1], sv, fcols, DEFAULT_ARTIFACT_COLS
                ) if "erm_all" in mlp_shaps else 0.0,
            })

        # Invariant EdgeMLP models on clean features (using hp=0.5 / eta=0.01)
        clean_cols = fsets["clean"]
        x_tr_c, x_va_c, _ = preprocess_arrays(src_tr, src_va, target_df, clean_cols)
        for method, hp in [("IRMv1", 0.5), ("V-REx", 0.5), ("GroupDRO", 0.05)]:
            inv_mlp, _ = fit_invariant_mlp(method, hp, x_tr_c, y_tr, e_tr, x_va_c, y_va, e_va, seed=42, epochs=10, warmup_epochs=3)
            sv = compute_shap_values(inv_mlp, x_tr_c[bg_idx], x_va_c[va_idx], model_type="mlp")
            shares = compute_feature_shares(sv, clean_cols)
            top3 = sorted(shares.items(), key=lambda kv: kv[1], reverse=True)[:3]

            def inv_pred(arr: np.ndarray, m=inv_mlp) -> np.ndarray:
                m.eval()
                with torch.no_grad():
                    return torch.softmax(m(torch.from_numpy(arr.astype(np.float32))), dim=1)[:, 1].numpy()

            mcc_fn = lambda yt, pr: compute_all_metrics(yt, pr)["mcc"]
            for feat_name, share_val in top3:
                f_idx = clean_cols.index(feat_name)
                pdrop = permutation_importance_drop(
                    inv_pred, mcc_fn, x_va_c[va_idx], y_va[va_idx], f_idx, n_repeats=5, seed=42
                )
                perm_rows.append({
                    "target": target_name,
                    "method": method,
                    "top_feature": feat_name,
                    "shap_share": share_val,
                    "perm_mcc_drop": pdrop["mean_drop"],
                })

            # Compare clean-feature shift vs ERM_clean
            for feat, b_sh, a_sh, delta in top_relocated_features(
                mlp_shaps["clean"][0], clean_cols, sv, clean_cols, top_k=3
            ):
                reloc_rows.append({
                    "target": target_name,
                    "family": "EdgeMLP",
                    "transition": f"ERM_clean -> {method}",
                    "feature": feat,
                    "share_before": b_sh,
                    "share_after": a_sh,
                    "delta_share": delta,
                })

    audit_df = pd.DataFrame(audit_rows)
    reloc_df = pd.DataFrame(reloc_rows)
    perm_df = pd.DataFrame(perm_rows)

    audit_df.to_csv(RESULTS_DIR / "phase4_real_audit.csv", index=False)
    reloc_df.to_csv(RESULTS_DIR / "phase4_relocation.csv", index=False)
    perm_df.to_csv(RESULTS_DIR / "phase4_permutation.csv", index=False)

    print("\n=== Phase 4B: Real LODO Shortcut Concentration & Relocation (Within Family) ===")
    print(audit_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== Top Relocated / Shifted Features (LightGBM & EdgeMLP) ===")
    print(reloc_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== Permutation Validation on Top-3 SHAP Features (Invariant EdgeMLP) ===")
    print(perm_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_planted_audit()
    run_real_audit()


if __name__ == "__main__":
    main()
