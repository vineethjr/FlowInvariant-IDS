"""Phase 2: Honest evaluation metrics for imbalanced cross-domain IDS."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)


def compute_all_metrics(y_true: np.ndarray, y_prob_attack: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute full suite of imbalanced IDS metrics (never relying on accuracy alone)."""
    y_pred = (y_prob_attack >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    benign_recall = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    attack_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0

    # Handle edge cases if single class appears
    has_both = len(np.unique(y_true)) == 2
    auroc = roc_auc_score(y_true, y_prob_attack) if has_both else float("nan")
    auprc_attack = average_precision_score(y_true, y_prob_attack) if has_both else float("nan")
    auprc_benign = average_precision_score(1 - y_true, 1.0 - y_prob_attack) if has_both else float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "benign_recall": float(benign_recall),
        "attack_recall": float(attack_recall),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "auroc": float(auroc),
        "auprc_attack": float(auprc_attack),
        "auprc_benign": float(auprc_benign),
    }


def compute_dummy_baselines(y_true: np.ndarray) -> dict[str, dict]:
    """Compute Always-Attack and Always-Benign dummy floor baselines."""
    n = len(y_true)
    return {
        "dummy_always_attack": compute_all_metrics(y_true, np.ones(n, dtype=float), threshold=0.5),
        "dummy_always_benign": compute_all_metrics(y_true, np.zeros(n, dtype=float), threshold=0.5),
    }
