"""Reference gates over [batch, compatible experts] confidence scores in registry order."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def rule_router(scores: torch.Tensor) -> torch.Tensor:
    """Choose the most confident compatible specialist, breaking ties in registry order."""
    if scores.ndim != 2 or scores.shape[1] < 1:
        raise ValueError(f"scores must be [B, E] with E>=1, got {tuple(scores.shape)}")
    if scores.shape[0] == 0:
        return scores.new_empty(0, scores.shape[1])
    return F.one_hot(scores.argmax(1), scores.shape[1]).to(dtype=torch.float32)


def uniform_soft(scores: torch.Tensor) -> torch.Tensor:
    """Average within a compatible cluster, including singleton hard routes."""
    if scores.ndim != 2 or scores.shape[1] < 1:
        raise ValueError(f"scores must be [B, E] with E>=1, got {tuple(scores.shape)}")
    return torch.full_like(scores, 1.0 / scores.shape[1], dtype=torch.float32)


def always_primary(scores: torch.Tensor, primary_idx: int = 0) -> torch.Tensor:
    """Use the cluster's first specialist unless another primary was specified."""
    if scores.ndim != 2 or scores.shape[1] < 1:
        raise ValueError(f"scores must be [B, E] with E>=1, got {tuple(scores.shape)}")
    if not 0 <= primary_idx < scores.shape[1]:
        raise ValueError(f"primary_idx {primary_idx} out of range for E={scores.shape[1]}")
    weights = torch.zeros_like(scores, dtype=torch.float32)
    weights[:, primary_idx] = 1
    return weights


BASELINES = {"rule": rule_router, "uniform": uniform_soft, "always_primary": always_primary}
