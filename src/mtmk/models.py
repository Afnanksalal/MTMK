"""Masked causal TCN and the compared variants.

Architecture (re-implemented from the multi-scale causal TCN of earlier work, without
its synthetic data, product formula or scalers): optional strided causal stem for long
signals, residual blocks of two dilated causal convolutions (dilation 2^i), dropout,
then the last time step concatenated with the temporal mean.

Variants (C = number of channels):
  A    input = values with NaN replaced by raw zero; no mask
  B    input = values with NaN replaced by the training median; no mask
  C    input = values with NaN -> 0 in scaled units, plus C mask channels
  CCD  C plus a selection head g(features, per-channel observed fraction), trained with a
       SelectiveNet objective (Geifman and El-Yaniv 2019)

Classification heads emit logits. Regression heads emit a mean and a log-variance per
target (heteroscedastic Gaussian), so every variant has its own uncertainty score.
Every model must stay under MAX_PARAMS (asserted in training and tests).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelCfg

MAX_PARAMS = 100_000
VARIANTS = ("A", "B", "C", "CCD")
MASKED = ("C", "CCD")


class CausalConv(nn.Module):
    def __init__(self, cin: int, cout: int, k: int, dilation: int = 1, stride: int = 1):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(cin, cout, k, dilation=dilation, stride=stride)

    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, k: int, dilation: int, p: float):
        super().__init__()
        self.c1 = CausalConv(cin, cout, k, dilation)
        self.c2 = CausalConv(cout, cout, k, dilation)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
        self.drop = nn.Dropout(p)

    def forward(self, x):
        h = self.drop(F.relu(self.c1(x)))
        h = F.relu(self.c2(h))
        return F.relu(h + self.skip(x))


class Backbone(nn.Module):
    def __init__(self, cin: int, cfg: ModelCfg):
        super().__init__()
        layers: list[nn.Module] = []
        c = cin
        if cfg.stem_stride > 1:
            layers += [CausalConv(cin, cfg.hidden, 2 * cfg.stem_stride, stride=cfg.stem_stride), nn.ReLU()]
            c = cfg.hidden
        for i in range(cfg.levels):
            layers.append(Block(c, cfg.hidden, cfg.kernel, 2**i, cfg.dropout))
            c = cfg.hidden
        self.net = nn.Sequential(*layers)
        self.out_dim = 2 * cfg.hidden

    def forward(self, x):  # x [B, T, Cin]
        h = self.net(x.transpose(1, 2))
        return torch.cat([h[:, :, -1], h.mean(-1)], dim=1)


class Net(nn.Module):
    """``crop``: number of trailing steps the network reads. Fixed-context tasks (D14) hold
    NaN in every earlier step, so reading only the context gives the same predictions at a
    fraction of the cost; the input contract keeps its full length."""

    def __init__(
        self, variant: str, n_channels: int, n_out: int, cfg: ModelCfg, kind: str = "cls", crop: int | None = None
    ):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.variant, self.kind, self.n_out, self.crop = variant, kind, n_out, crop
        cin = n_channels * (2 if variant in MASKED else 1)
        self.backbone = Backbone(cin, cfg)
        d = self.backbone.out_dim
        width = 2 * n_out if kind == "reg" else n_out
        self.head = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, width))
        self.sel = (
            nn.Sequential(nn.Linear(d + n_channels, 32), nn.ReLU(), nn.Linear(32, 1)) if variant == "CCD" else None
        )

    def forward(self, x, m):
        if self.crop is not None:
            x, m = x[:, -self.crop :], m[:, -self.crop :]
        inp = torch.cat([x, m], dim=-1) if self.variant in MASKED else x
        f = self.backbone(inp)
        out = self.head(f)
        sel = None
        if self.sel is not None:
            sel = self.sel(torch.cat([f, m.mean(dim=1)], dim=1)).squeeze(-1)
        return out, sel


def for_task(variant: str, task) -> Net:
    """Build the network for a task, cropping to the fixed context when the task has one."""
    spec = task.spec
    ctx = task.window.get("context_bins")
    crop = int(ctx) if ctx is not None and int(ctx) < spec.steps else None
    return Net(variant, spec.n_channels, task.n_out, task.model, task.kind, crop=crop)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def split_reg(out: torch.Tensor, n_out: int) -> tuple[torch.Tensor, torch.Tensor]:
    mean, logvar = out[:, :n_out], out[:, n_out:]
    return mean, logvar.clamp(-8.0, 8.0)


def per_sample_loss(kind: str, out: torch.Tensor, y: torch.Tensor, n_out: int) -> torch.Tensor:
    if kind == "cls":
        return F.cross_entropy(out, y, reduction="none")
    mean, logvar = split_reg(out, n_out)
    ok = torch.isfinite(y)
    yy = torch.where(ok, y, torch.zeros_like(y))
    nll = 0.5 * (logvar + (yy - mean) ** 2 / logvar.exp())
    nll = torch.where(ok, nll, torch.zeros_like(nll))
    return nll.sum(1) / ok.sum(1).clamp(min=1)


def selective_loss(
    loss: torch.Tensor, sel_logit: torch.Tensor, target_coverage: float, lam: float = 32.0, aux: float = 0.5
) -> torch.Tensor:
    """Selective risk + two-sided coverage constraint + auxiliary loss on all samples."""
    s = torch.sigmoid(sel_logit)
    cov = s.mean()
    risk = (loss * s).sum() / (s.sum() + 1e-8)
    return risk + lam * (target_coverage - cov) ** 2 + aux * loss.mean()
