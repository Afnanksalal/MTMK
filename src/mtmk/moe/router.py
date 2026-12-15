"""Tiny gates over mask features. Groups are picked by hard argmax. Inside a group the argmax
expert wins; when it sits in a soft set, the gate's softmax renormalised over that set blends
the set's predictions."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from . import features
from .groups import GroupSpec

NEG = -1e9


class TinyRouter(nn.Module):
    """Linear gate when ``hidden == 0``, else one hidden ReLU layer."""

    def __init__(self, in_dim: int, n_out: int, hidden: int = 0):
        super().__init__()
        self.net = (
            nn.Linear(in_dim, n_out)
            if hidden == 0
            else nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_out))
        )

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.net(f)


def masked(logits: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    return torch.where(allowed, logits, torch.full_like(logits, NEG))


def _availability(available, names: tuple[str, ...], owner: str) -> torch.Tensor:
    """``[E]`` bool mask over ``names`` with at least one option on (a shorter mask would broadcast)."""
    available = torch.as_tensor(available)
    if available.shape != (len(names),):
        raise ValueError(f"{owner}: availability must have shape ({len(names)},), got {tuple(available.shape)}")
    available = available.to(torch.bool)
    if not bool(available.any()):
        raise ValueError(f"{owner}: no option is available")
    return available


@dataclass
class Gate:
    logits: torch.Tensor  # [B, E] raw gate logits, unavailable options set to NEG
    weights: torch.Tensor  # [B, E] mixing weights actually applied (rows sum to 1)
    choice: torch.Tensor  # [B] argmax option index


class GroupRouter(nn.Module):
    def __init__(self, names: tuple[str, ...], hidden: int = 0):
        super().__init__()
        self.names = tuple(names)
        self.gate = TinyRouter(features.group_feature_dim(), len(self.names), hidden)

    def forward(self, inputs: dict, available: torch.Tensor) -> Gate:
        available = _availability(available, self.names, "group router")
        logits = masked(self.gate(features.group_features(inputs)), available)
        choice = logits.argmax(dim=1)
        return Gate(logits, nn.functional.one_hot(choice, len(self.names)).to(logits.dtype), choice)


class ExpertRouter(nn.Module):
    def __init__(self, spec: GroupSpec, hidden: int = 0):
        super().__init__()
        self.spec = spec
        self.gate = TinyRouter(features.expert_feature_dim(spec), len(spec.tasks), hidden)
        cluster = [spec.clusters.index(spec.cluster(t)) for t in spec.tasks]
        self.register_buffer("cluster_id", torch.tensor(cluster), persistent=False)

    def forward(self, inputs: dict, available: torch.Tensor, task: str | None = None) -> Gate:
        """``available`` is a ``[E]`` bool mask over ``spec.tasks``. A requested ``task`` pins the
        choice and limits blending to its soft set."""
        tasks = self.spec.tasks
        available = _availability(available, tasks, f"{self.spec.name}: expert router")
        if task is not None:
            if not bool(available[tasks.index(task)]):
                raise ValueError(f"{self.spec.name}: requested expert {task!r} has no input present")
            available = available & torch.tensor([t in self.spec.cluster(task) for t in tasks])
        logits = masked(self.gate(features.expert_features(self.spec, inputs, task)), available)
        if task is not None:
            choice = torch.full((len(logits),), tasks.index(task), dtype=torch.long)
        else:
            choice = logits.argmax(dim=1)
        same = self.cluster_id[None, :] == self.cluster_id[choice][:, None]
        weights = torch.softmax(masked(logits, same & available), dim=1)
        return Gate(logits, weights, choice)
