"""Masked causal TCN backbone and the variants compared in the paper.

Ported in structure from the multi-scale causal TCN used in earlier work (residual
blocks, dilated causal convolutions, dropout, global pooling) and rewritten:
inputs carry an explicit mask, there is no scaler-side imputation, no synthetic data,
and every model must stay under 100k parameters.

Variants (input channels = C for A and B, 2C for C and CCD):
  A    zero-fill, no mask input (NaN -> 0 after scaling, where 0 is the train median)
  B    train-median fill, no mask input
  C    zero-fill plus mask channels, no abstention
  CCD  C plus a coverage-conditioned selection head (selective risk loss)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_PARAMS = 100_000


class Block(nn.Module):
    def __init__(self, cin, cout, k, dil, p):
        super().__init__()
        self.pad = (k - 1) * dil
        self.c1 = nn.Conv1d(cin, cout, k, dilation=dil)
        self.c2 = nn.Conv1d(cout, cout, k, dilation=dil)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
        self.drop = nn.Dropout(p)

    def forward(self, x):
        h = F.relu(self.c1(F.pad(x, (self.pad, 0))))
        h = self.drop(h)
        h = F.relu(self.c2(F.pad(h, (self.pad, 0))))
        return F.relu(h + self.skip(x))


class Backbone(nn.Module):
    def __init__(self, cin, hidden=32, levels=4, k=3, p=0.1):
        super().__init__()
        blocks, c = [], cin
        for i in range(levels):
            blocks.append(Block(c, hidden, k, 2 ** i, p))
            c = hidden
        self.net = nn.Sequential(*blocks)
        self.out_dim = hidden * 2

    def forward(self, x):                        # x [B, T, C]
        h = self.net(x.transpose(1, 2))          # [B, H, T]
        return torch.cat([h[:, :, -1], h.mean(-1)], dim=1)   # last step + mean


class Net(nn.Module):
    """variant in {A, B, C, CCD}. n_out = classes (or regression targets)."""

    def __init__(self, variant, n_channels, n_out, hidden=32, levels=4):
        super().__init__()
        self.variant = variant
        cin = n_channels * (2 if variant in ("C", "CCD") else 1)
        self.backbone = Backbone(cin, hidden, levels)
        d = self.backbone.out_dim
        self.head = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, n_out))
        if variant == "CCD":
            # selection score g(features, per-channel presence rate over the window)
            self.sel = nn.Sequential(nn.Linear(d + n_channels, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, m):
        if self.variant in ("C", "CCD"):
            inp = torch.cat([x, m], dim=-1)
        else:
            inp = x
        f = self.backbone(inp)
        logits = self.head(f)
        if self.variant == "CCD":
            pres = m.mean(dim=1)                 # [B, C] fraction of steps observed
            s = self.sel(torch.cat([f, pres], dim=1)).squeeze(-1)   # selection logit
            return logits, s
        return logits, None


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def selective_loss(logits, slogit, y, target_cov=0.8, lam=32.0, aux=0.5):
    """SelectiveNet: selective risk + two-sided coverage constraint + auxiliary CE.

    The two-sided penalty (cov - target)^2 keeps the selection score from saturating at 1,
    which a one-sided hinge allows. Ranking at test time uses the logit.
    """
    s = torch.sigmoid(slogit)
    ce = F.cross_entropy(logits, y, reduction="none")
    cov = s.mean()
    risk = (ce * s).sum() / (s.sum() + 1e-8)
    pen = lam * (target_cov - cov) ** 2
    return risk + pen + aux * ce.mean()
