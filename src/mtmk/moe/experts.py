"""Frozen V2-Distill experts loaded from ``artifacts/models_v2/{task}/f{fold}_s{seed}/``."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .. import config, runner_v2
from ..config import TaskConfig
from ..models import split_reg
from ..models_v2 import NetV2


@dataclass
class ExpertOutput:
    task: str
    out: torch.Tensor  # [B, W] raw network output
    pred: torch.Tensor  # [B, K] calibrated probabilities (cls) or [B, C] mean (reg)
    logstd: torch.Tensor | None  # [B, C] for reg, None for cls
    coverage: torch.Tensor  # [B] in-graph observed fraction


@dataclass(eq=False)
class Expert:
    """A frozen expert. Not an ``nn.Module`` on purpose: its weights never enter the gate state."""

    task: TaskConfig
    fold: int
    seed: int
    method: str
    net: NetV2
    meta: dict

    @property
    def name(self) -> str:
        return self.task.name

    def calibrated(self, logits: torch.Tensor) -> torch.Tensor:
        cal = self.meta.get("calibration")
        if cal is None:
            return torch.softmax(logits, dim=1)
        z = logits / cal["temperature"]
        if cal["tau"] != 0.0 and len(cal["log_prior"]):
            z = z - cal["tau"] * torch.tensor(cal["log_prior"], dtype=z.dtype)[None, :]
        return torch.softmax(z, dim=1)

    @torch.no_grad()
    def __call__(self, X: torch.Tensor, M: torch.Tensor) -> ExpertOutput:
        out, _, coverage = self.net(X, M)
        if self.task.kind == "cls":
            return ExpertOutput(self.name, out, self.calibrated(out), None, coverage)
        mean, logvar = split_reg(out, self.task.n_out)
        return ExpertOutput(self.name, out, mean, 0.5 * logvar, coverage)


def expert_fold(task: TaskConfig, fold: int) -> int:
    """Holdout tasks (ECG12) have a single split stored as fold 0."""
    return fold if task.protocol.kind == "cv" else 0


def load_expert(task: str, fold: int, seed: int, method: str = "V2-Distill") -> Expert:
    cfg = config.load(task)
    fold = expert_fold(cfg, fold)
    net, meta = runner_v2.load_model(cfg, fold, seed, method)
    net.requires_grad_(False)
    return Expert(cfg, fold, seed, method, net.eval(), meta)


def load_experts(tasks, fold: int, seed: int, method: str = "V2-Distill") -> dict[str, Expert]:
    return {t: load_expert(t, fold, seed, method) for t in tasks}
