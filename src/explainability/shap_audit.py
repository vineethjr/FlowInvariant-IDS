"""Phase 4: SHAP-based shortcut auditing (SCR, SRI, and permutation check)."""

from __future__ import annotations

from typing import Callable, Iterable
import numpy as np


def mean_abs_shap(shap_values: np.ndarray) -> np.ndarray:
    """Compute per-feature mean |SHAP| importance from shape (n_samples, n_features)."""
    arr = np.asarray(shap_values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D shap_values (n_samples, n_features), got shape {arr.shape}")
    return np.mean(np.abs(arr), axis=0)


def compute_scr(
    shap_values: np.ndarray,
    feature_names: list[str],
    shortcut_features: Iterable[str],
) -> float:
    """Compute Shortcut Concentration Ratio (SCR) in [0, 1]."""
    importances = mean_abs_shap(shap_values)
    total = float(np.sum(importances))
    if total <= 0.0:
        return 0.0

    shortcut_set = set(shortcut_features)
    shortcut_sum = float(
        sum(imp for name, imp in zip(feature_names, importances) if name in shortcut_set)
    )
    return shortcut_sum / total


def compute_sri(
    shap_before: np.ndarray,
    features_before: list[str],
    shap_after: np.ndarray,
    features_after: list[str],
    secondary_shortcuts: Iterable[str],
) -> float:
    """Compute Shortcut Relocation Index (SRI) = SCR_after(S_sec) - SCR_before(S_sec)."""
    scr_before = compute_scr(shap_before, features_before, secondary_shortcuts)
    scr_after = compute_scr(shap_after, features_after, secondary_shortcuts)
    return scr_after - scr_before


def permutation_importance_drop(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    X: np.ndarray,
    y: np.ndarray,
    feature_idx: int,
    n_repeats: int = 10,
    seed: int = 42,
) -> dict[str, float]:
    """Measure metric drop when permuting a single feature column."""
    rng = np.random.default_rng(seed)
    base_preds = predict_fn(X)
    base_score = float(metric_fn(y, base_preds))

    drops = []
    X_perm = np.array(X, copy=True)
    orig_col = X[:, feature_idx].copy()
    for _ in range(n_repeats):
        X_perm[:, feature_idx] = rng.permutation(orig_col)
        perm_score = float(metric_fn(y, predict_fn(X_perm)))
        drops.append(base_score - perm_score)

    drops_arr = np.asarray(drops, dtype=np.float64)
    return {
        "base_score": base_score,
        "mean_drop": float(np.mean(drops_arr)),
        "std_drop": float(np.std(drops_arr)),
    }


def compute_feature_shares(shap_values: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    """Return normalized mean |SHAP| share per feature (sums to 1.0)."""
    importances = mean_abs_shap(shap_values)
    total = float(np.sum(importances))
    if total <= 0.0:
        return {name: 0.0 for name in feature_names}
    return {name: float(imp) / total for name, imp in zip(feature_names, importances)}


def top_relocated_features(
    shap_before: np.ndarray,
    features_before: list[str],
    shap_after: np.ndarray,
    features_after: list[str],
    top_k: int = 5,
) -> list[tuple[str, float, float, float]]:
    """Identify any shared features with largest positive SHAP share jump (Correction C6)."""
    share_before = compute_feature_shares(shap_before, features_before)
    share_after = compute_feature_shares(shap_after, features_after)
    shared = [f for f in features_after if f in share_before]
    deltas = []
    for f in shared:
        b, a = share_before[f], share_after[f]
        deltas.append((f, b, a, a - b))
    deltas.sort(key=lambda x: x[3], reverse=True)
    return deltas[:top_k]


def compute_shap_values(model, X_background: np.ndarray, X_eval: np.ndarray, model_type: str = "gbm") -> np.ndarray:
    """Compute 2D SHAP values (n_samples, n_features) for attack class (1)."""
    try:
        import shap
    except ImportError as exc:
        raise ImportError("Install 'shap' in .venv before running compute_shap_values().") from exc

    if model_type == "gbm":
        explainer = shap.TreeExplainer(model)
        vals = explainer.shap_values(X_eval)
        if isinstance(vals, list):
            vals = vals[1] if len(vals) > 1 else vals[0]
        arr = np.asarray(vals, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
        return arr

    if model_type == "mlp":
        import torch

        model.eval()
        bg_tensor = torch.tensor(X_background, dtype=torch.float32)
        eval_tensor = torch.tensor(X_eval, dtype=torch.float32)
        explainer = shap.GradientExplainer(model, bg_tensor)
        vals = explainer.shap_values(eval_tensor)
        if isinstance(vals, list):
            vals = vals[1] if len(vals) > 1 else vals[0]
        arr = np.asarray(vals, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
        return arr

    raise ValueError(f"Unsupported model_type {model_type!r}; expected 'gbm' or 'mlp'.")