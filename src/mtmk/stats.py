"""Cluster (subject-level) bootstrap and multiple-comparison correction."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


class ClusterBootstrap:
    """Resample whole subjects with replacement; every resample keeps all of a subject's units."""

    def __init__(self, groups: np.ndarray, resamples: int, seed: int):
        uniq, inv = np.unique(groups, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
        self.members = [order[bounds[i] : bounds[i + 1]] for i in range(len(uniq))]
        rng = np.random.RandomState(seed)
        self.draws = [rng.randint(0, len(uniq), size=len(uniq)) for _ in range(resamples)]

    def indices(self):
        for d in self.draws:
            yield np.concatenate([self.members[g] for g in d])

    def run(self, fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        return np.array([fn(idx) for idx in self.indices()])


def ci(samples: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    s = np.asarray(samples, float)
    s = s[np.isfinite(s)]
    if not len(s):
        return float("nan"), float("nan")
    return float(np.quantile(s, alpha / 2)), float(np.quantile(s, 1 - alpha / 2))


def p_two_sided(diff_samples: np.ndarray) -> float:
    """Bootstrap p-value for H0: difference = 0 (percentile method, +1 correction)."""
    d = np.asarray(diff_samples, float)
    d = d[np.isfinite(d)]
    if not len(d):
        return float("nan")
    lo = (np.sum(d <= 0) + 1) / (len(d) + 1)
    hi = (np.sum(d >= 0) + 1) / (len(d) + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    items = sorted(((p, k) for k, p in pvalues.items() if np.isfinite(p)))
    m = len(items)
    out: dict[str, float] = {k: float("nan") for k in pvalues}
    running = 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out
