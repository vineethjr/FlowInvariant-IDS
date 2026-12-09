"""Phase 2: Lightweight EdgeMLP architecture (<100K parameters) using LayerNorm."""

import torch
import torch.nn as nn


class EdgeMLP(nn.Module):
    """Compact tabular MLP with LayerNorm (avoids BatchNorm domain-shift drift)."""

    def __init__(self, in_features: int, hidden_dim: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(hidden_dim // 2, 2)

        n_params = sum(p.numel() for p in self.parameters())
        assert n_params < 100_000, f"EdgeMLP exceeded 100K param budget: {n_params}"

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))
