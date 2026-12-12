"""Named, seeded missingness scenarios (DESIGN section 7).

A scenario maps (X, M) -> (X', M') for a batch [N, T, C]. Masks only ever lose
observations, except ``stale``, which models a device that keeps reporting the last
value as if it were fresh: inside a span the last observed value is repeated and marked
observed. ``quant`` coarsens values to the registry quantisation step and keeps the
mask. Channel scenarios act on the channels a window actually has; a dataset that never
measures a channel cannot lose it. Block and stale spans cover ``block_frac`` of each
available channel's observed extent.
"""

from __future__ import annotations

import zlib

import numpy as np

from .config import TaskConfig


def rng_for(*parts) -> np.random.RandomState:
    return np.random.RandomState(zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF)


def _available(M: np.ndarray) -> np.ndarray:
    return M.any(axis=1)


def keep_channels(M: np.ndarray, level: float, rng: np.random.RandomState) -> np.ndarray:
    av = _available(M)
    n_av = av.sum(1)
    k = np.ceil(level * n_av).astype(int)
    score = np.where(av, rng.rand(*av.shape), -1.0)
    order = np.argsort(-score, axis=1)
    rank = np.empty_like(order)
    rank[np.arange(len(M))[:, None], order] = np.arange(M.shape[2])[None, :]
    keep = av & (rank < k[:, None])
    return M & keep[:, None, :]


def _spans(M: np.ndarray, frac: float, rng: np.random.RandomState) -> tuple[np.ndarray, np.ndarray]:
    N, T, C = M.shape
    av = _available(M)
    t = np.arange(T)[None, :, None]
    first = np.where(av, np.argmax(M, axis=1), 0)
    last = np.where(av, T - 1 - np.argmax(M[:, ::-1, :], axis=1), -1)
    extent = np.maximum(last - first + 1, 1)
    L = np.maximum(1, np.round(frac * extent)).astype(int)
    start = first + (rng.rand(N, C) * (extent - L + 1)).astype(int)
    span = (t >= start[:, None, :]) & (t < (start + L)[:, None, :]) & av[:, None, :]
    return span, start


def block(M: np.ndarray, frac: float, rng: np.random.RandomState) -> np.ndarray:
    span, _ = _spans(M, frac, rng)
    return M & ~span


def stale(X: np.ndarray, M: np.ndarray, frac: float, rng: np.random.RandomState) -> tuple[np.ndarray, np.ndarray]:
    span, start = _spans(M, frac, rng)
    T = M.shape[1]
    idx = np.where(M, np.arange(T)[None, :, None], -1)
    last_obs = np.maximum.accumulate(idx, axis=1)
    prev = np.take_along_axis(last_obs, np.clip(start - 1, 0, T - 1)[:, None, :], axis=1)[:, 0, :]
    prev = np.where(start >= 1, prev, -1)
    has = prev >= 0
    val = np.take_along_axis(X, np.clip(prev, 0, T - 1)[:, None, :], axis=1)[:, 0, :]
    X2 = X.copy()
    M2 = M.copy()
    fill = span & has[:, None, :]
    X2 = np.where(fill, val[:, None, :], X2)
    M2 = np.where(fill, True, M2)
    M2 = np.where(span & ~has[:, None, :], False, M2)
    return X2.astype(X.dtype), M2


def quantise(X: np.ndarray, quanta: np.ndarray) -> np.ndarray:
    q = np.where(np.isfinite(quanta) & (quanta > 0), quanta, np.nan)
    out = np.where(np.isfinite(q), np.round(X / q) * q, X)
    return out.astype(X.dtype)


def apply(
    task: TaskConfig, name: str, X: np.ndarray, M: np.ndarray, quanta: np.ndarray, rng: np.random.RandomState
) -> tuple[np.ndarray, np.ndarray]:
    if name == "full":
        return X, M
    if name in ("chan75", "chan50", "chan25"):
        return X, keep_channels(M, int(name[4:]) / 100.0, rng)
    if name == "block":
        return X, block(M, task.block_frac, rng)
    if name == "stale":
        return stale(X, M, task.block_frac, rng)
    if name == "quant":
        return quantise(X, quanta), M
    if name in task.named_keep:
        keep = np.isin(np.array(task.spec.slots), task.named_keep[name])
        return X, M & keep[None, None, :]
    raise ValueError(f"unknown scenario {name!r}")


def mixed(task: TaskConfig, M: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Training augmentation: each sample draws one of the task's train scenarios (mask-only)."""
    names = task.train_scenarios
    pick = rng.randint(0, len(names), size=len(M))
    out = M.copy()
    for j, name in enumerate(names):
        sel = np.flatnonzero(pick == j)
        if len(sel):
            _, out[sel] = apply(
                task, name, np.zeros(M[sel].shape, np.float32), M[sel], np.full(M.shape[2], np.nan), rng
            )
    return out
