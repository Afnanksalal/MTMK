"""Confidence scores for selective prediction and the coverage-conditioned deferral model.

CCD (ours, D17): a logistic model, fit on validation subjects, that predicts whether the
mask-aware model C is correct from C's output (max probability, margin, normalised
entropy; for regression the predicted log-std) and the coverage of the current input
(per-channel observed fraction over the window, fraction of channels with any data). The
validation inputs are drawn several times from the training missingness scenarios so the
model sees the coverage range it will face. Everything it needs is available on the
device, so it is exported with the network.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

EPS = 1e-12


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    lg = torch.from_numpy(logits.astype(np.float64))
    yt = torch.from_numpy(y.astype(np.int64))
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lg / log_t.exp(), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp().clamp(0.05, 20.0))


def output_features_cls(prob: np.ndarray) -> np.ndarray:
    srt = np.sort(prob, axis=1)
    msp = srt[:, -1]
    margin = srt[:, -1] - srt[:, -2]
    ent = -(prob * np.log(prob + EPS)).sum(1) / np.log(prob.shape[1])
    return np.column_stack([msp, margin, ent])


def coverage_features(M: np.ndarray) -> np.ndarray:
    frac = M.mean(axis=1)
    return np.column_stack([frac, M.any(axis=1).mean(1, keepdims=True)])


@dataclass
class DeferralModel:
    """Standardise -> linear model. ``kind`` 'cls' predicts P(correct); 'reg' predicts
    log absolute error (score = minus that)."""

    kind: str
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    fallback: bool = False

    def score(self, feats: np.ndarray) -> np.ndarray:
        z = (feats - self.mean) / self.scale
        lin = z @ self.coef + self.intercept
        if self.kind == "cls":
            return 1.0 / (1.0 + np.exp(-lin))
        return -lin

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": self.intercept,
            "fallback": self.fallback,
        }


def fit_deferral(kind: str, feats: np.ndarray, target: np.ndarray) -> DeferralModel:
    sc = StandardScaler().fit(feats)
    scale = np.where(sc.scale_ > 1e-12, sc.scale_, 1.0)
    z = (feats - sc.mean_) / scale
    if kind == "cls":
        if len(np.unique(target)) < 2:
            # validation predictions all right (or all wrong): rank by max probability
            coef = np.zeros(feats.shape[1])
            coef[0] = 1.0
            return DeferralModel(kind, sc.mean_, scale, coef, 0.0, fallback=True)
        m = LogisticRegression(max_iter=2000).fit(z, target.astype(int))
        return DeferralModel(kind, sc.mean_, scale, m.coef_[0], float(m.intercept_[0]))
    m = Ridge(alpha=1.0).fit(z, target)
    return DeferralModel(kind, sc.mean_, scale, m.coef_, float(m.intercept_))
