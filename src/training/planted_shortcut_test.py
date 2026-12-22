"""Phase 3: Planted-Shortcut Sanity Test (before touching real data).

Creates a synthetic 2-source, 1-target dataset where:
- x_inv is the true causal signal (85% accurate across ALL environments).
- x_spu is a planted shortcut (95% accurate in env 0, 85% in env 1, FLIPS to 10% in unseen env 2).
- Plus 3 noise features.

Tests whether ERM fails on env 2 (because it memorizes x_spu) and whether
IRMv1, V-REx, and GroupDRO recover better generalization on env 2.
"""

from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.losses import GroupDROState, compute_irmv1_loss, compute_vrex_loss
from src.models.mlp import EdgeMLP
from src.training.metrics import compute_all_metrics

RESULTS_DIR = Path("results")


def make_env_data(n: int, spu_corr: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_inv = rng.normal(0.0, 1.0, size=n)
    # True label follows x_inv > 0 with 15% label noise
    y = (x_inv > 0).astype(np.int64)
    flip_y = rng.random(n) < 0.15
    y[flip_y] = 1 - y[flip_y]

    # Planted shortcut correlates with y at rate spu_corr
    spu_match = rng.random(n) < spu_corr
    spu_sign = np.where(spu_match, 2 * y - 1, -(2 * y - 1))
    x_spu = spu_sign * 1.5 + rng.normal(0.0, 0.3, size=n)

    noise = rng.normal(0.0, 1.0, size=(n, 3))
    X = np.column_stack([x_inv, x_spu, noise]).astype(np.float32)
    return X, y


def train_synthetic(method: str, x_tr, y_tr, e_tr, x_tg, y_tg, seed: int) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = EdgeMLP(in_features=x_tr.shape[1], hidden_dim=32, dropout=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    class_weights = torch.tensor([1.0, 1.0], dtype=torch.float32)
    gdro = GroupDROState(num_envs=2, eta=0.1)

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_tr),
            torch.from_numpy(y_tr),
            torch.from_numpy(e_tr),
        ),
        batch_size=512,
        shuffle=True,
    )

    for epoch in range(40):
        model.train()
        penalty_w = 0.0 if epoch < 10 else 10.0
        for xb, yb, eb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            if method == "ERM":
                loss = torch.nn.functional.cross_entropy(logits, yb, weight=class_weights)
            elif method == "IRMv1":
                loss = compute_irmv1_loss(logits, yb, eb, class_weights, penalty_weight=penalty_w)
            elif method == "V-REx":
                loss = compute_vrex_loss(logits, yb, eb, class_weights, penalty_weight=penalty_w)
            elif method == "GroupDRO":
                loss = gdro.loss(logits, yb, eb, class_weights)
            else:
                raise ValueError(method)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(x_tg)), dim=1)[:, 1].numpy()
    return compute_all_metrics(y_tg, probs)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    x0, y0 = make_env_data(4000, spu_corr=0.95, seed=1)
    x1, y1 = make_env_data(4000, spu_corr=0.80, seed=2)
    x_tg, y_tg = make_env_data(4000, spu_corr=0.10, seed=3)

    x_tr = np.vstack([x0, x1])
    y_tr = np.concatenate([y0, y1])
    e_tr = np.concatenate([np.zeros(len(y0), dtype=np.int64), np.ones(len(y1), dtype=np.int64)])

    rows = []
    for method in ["ERM", "IRMv1", "V-REx", "GroupDRO"]:
        for seed in [42, 101, 202, 303, 404]:
            m = train_synthetic(method, x_tr, y_tr, e_tr, x_tg, y_tg, seed=seed)
            rows.append({"method": method, "seed": seed, **m})

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "planted_shortcut.csv", index=False)
    summary = df.groupby("method")[["accuracy", "macro_f1", "mcc", "auroc"]].agg(["mean", "std"])
    print("\n=== Planted-Shortcut Sanity Test (Target Env 2: shortcut flipped to 10%) ===")
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
