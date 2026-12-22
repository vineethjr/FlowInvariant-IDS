"""Phase 3: Environment-invariant training losses (IRMv1, V-REx, GroupDRO)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_env_losses(
    logits: torch.Tensor,
    y: torch.Tensor,
    env_id: torch.Tensor,
    class_weights: torch.Tensor,
) -> list[torch.Tensor]:
    """Compute weighted cross-entropy loss separately for each source environment."""
    losses = []
    for e in torch.unique(env_id):
        mask = env_id == e
        if mask.sum() == 0:
            continue
        loss_e = F.cross_entropy(logits[mask], y[mask], weight=class_weights)
        losses.append(loss_e)
    return losses


def irmv1_penalty(
    logits: torch.Tensor,
    y: torch.Tensor,
    class_weights: torch.Tensor,
) -> torch.Tensor:
    """Arjovsky et al. (2019) IRMv1 gradient penalty at dummy scalar w=1.0."""
    scale = torch.tensor(1.0, device=logits.device, requires_grad=True)
    loss = F.cross_entropy(logits * scale, y, weight=class_weights)
    grad = torch.autograd.grad(loss, [scale], create_graph=True)[0]
    return torch.sum(grad ** 2)


def compute_irmv1_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    env_id: torch.Tensor,
    class_weights: torch.Tensor,
    penalty_weight: float,
) -> torch.Tensor:
    env_losses = []
    penalties = []
    for e in torch.unique(env_id):
        mask = env_id == e
        if mask.sum() == 0:
            continue
        env_losses.append(F.cross_entropy(logits[mask], y[mask], weight=class_weights))
        if penalty_weight > 0.0:
            penalties.append(irmv1_penalty(logits[mask], y[mask], class_weights))

    mean_loss = torch.stack(env_losses).mean()
    if penalty_weight <= 0.0 or not penalties:
        return mean_loss
    mean_penalty = torch.stack(penalties).mean()
    total = mean_loss + penalty_weight * mean_penalty
    if penalty_weight > 1.0:
        total = total / penalty_weight
    return total


def compute_vrex_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    env_id: torch.Tensor,
    class_weights: torch.Tensor,
    penalty_weight: float,
) -> torch.Tensor:
    """V-REx: mean environment loss + beta * variance of environment losses."""
    env_losses = compute_env_losses(logits, y, env_id, class_weights)
    stacked = torch.stack(env_losses)
    mean_loss = stacked.mean()
    if penalty_weight <= 0.0 or len(env_losses) < 2:
        return mean_loss
    var_loss = torch.var(stacked, unbiased=False)
    total = mean_loss + penalty_weight * var_loss
    if penalty_weight > 1.0:
        total = total / penalty_weight
    return total


class GroupDROState:
    """Maintains exponential-gradient environment weights q_e for GroupDRO."""

    def __init__(self, num_envs: int, eta: float = 0.05) -> None:
        self.q = torch.ones(num_envs, dtype=torch.float32) / num_envs
        self.eta = eta

    def loss(
        self,
        logits: torch.Tensor,
        y: torch.Tensor,
        env_id: torch.Tensor,
        class_weights: torch.Tensor,
    ) -> torch.Tensor:
        env_losses = torch.zeros_like(self.q)
        present = torch.zeros_like(self.q, dtype=torch.bool)
        for e in range(len(self.q)):
            mask = env_id == e
            if mask.sum() > 0:
                env_losses[e] = F.cross_entropy(logits[mask], y[mask], weight=class_weights)
                present[e] = True

        with torch.no_grad():
            self.q = self.q * torch.exp(self.eta * env_losses.detach() * present.float())
            self.q = self.q / self.q.sum().clamp(min=1e-12)

        return torch.sum(self.q * env_losses)
