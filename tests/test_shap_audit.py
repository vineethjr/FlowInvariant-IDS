"""Unit tests for Phase 4 SHAP shortcut audit metrics (SCR, SRI, permutation drop)."""

import numpy as np
import pytest

from src.explainability.shap_audit import (
    compute_scr,
    compute_sri,
    permutation_importance_drop,
)


def test_compute_scr_concentrated_vs_suppressed() -> None:
    features = ["shortcut_port", "MIN_TTL", "IN_BYTES", "FLOW_DURATION"]
    # Model A relies heavily on shortcut_port
    shap_erm = np.array([
        [0.8, 0.1, 0.05, 0.05],
        [-0.8, 0.1, 0.05, 0.05],
    ])
    # Model B suppresses shortcut_port and uses behavioral features
    shap_irm = np.array([
        [0.05, 0.05, 0.5, 0.4],
        [-0.05, 0.05, 0.5, 0.4],
    ])

    scr_erm = compute_scr(shap_erm, features, ["shortcut_port"])
    scr_irm = compute_scr(shap_irm, features, ["shortcut_port"])

    assert scr_erm == pytest.approx(0.80)
    assert scr_irm == pytest.approx(0.05)
    assert scr_irm < scr_erm


def test_compute_scr_zero_total_returns_zero() -> None:
    shap_zero = np.zeros((3, 2))
    assert compute_scr(shap_zero, ["a", "b"], ["a"]) == 0.0


def test_compute_sri_detects_relocation() -> None:
    feats_before = ["L4_DST_PORT", "MIN_TTL", "IN_BYTES"]
    shap_before = np.array([[0.7, 0.1, 0.2]])  # MIN_TTL share = 0.1

    feats_after = ["MIN_TTL", "IN_BYTES"]
    shap_after = np.array([[0.6, 0.4]])  # MIN_TTL share jumped to 0.6

    sri = compute_sri(
        shap_before, feats_before,
        shap_after, feats_after,
        secondary_shortcuts=["MIN_TTL"],
    )
    assert sri == pytest.approx(0.5)


def test_permutation_importance_drop_detects_planted_shortcut() -> None:
    rng = np.random.default_rng(0)
    n = 100
    shortcut_col = rng.integers(0, 2, size=n).astype(np.float32)
    noise_col = rng.normal(size=n).astype(np.float32)
    X = np.column_stack([shortcut_col, noise_col])
    y = shortcut_col.astype(np.int64)

    predict_fn = lambda arr: (arr[:, 0] > 0.5).astype(np.int64)
    acc_fn = lambda yt, yp: float(np.mean(yt == yp))

    res_shortcut = permutation_importance_drop(predict_fn, acc_fn, X, y, feature_idx=0, n_repeats=10, seed=42)
    res_noise = permutation_importance_drop(predict_fn, acc_fn, X, y, feature_idx=1, n_repeats=10, seed=42)

    assert res_shortcut["base_score"] == pytest.approx(1.0)
    assert res_shortcut["mean_drop"] > 0.35
    assert res_noise["mean_drop"] == pytest.approx(0.0)