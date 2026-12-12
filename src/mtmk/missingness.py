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


# --- Held-out fault families (CCD v2 pre-registration). Never used to design or fit anything.

HELDOUT_FAULTS = ("flatline0", "clip", "stale_noise", "swap", "polarity")
ECG_ONLY = ("polarity",)
STALE_NOISE_FRAC = 0.02


def _per_unit_stats(X: np.ndarray, M: np.ndarray):
    Xo = np.where(M, X, np.nan)
    with np.errstate(all="ignore"):
        lo = np.nanpercentile(Xo, 10, axis=1)
        hi = np.nanpercentile(Xo, 90, axis=1)
        sd = np.nanstd(Xo, axis=1)
    return lo, hi, sd


def flatline0(X, M, frac, rng):
    """A span reads exactly zero and is reported as observed (sensor off, no flag)."""
    span, _ = _spans(M, frac, rng)
    return np.where(span, 0.0, X).astype(X.dtype), M | span


def clip(X, M):
    """Saturation: every observed value is clipped to its window's 10th-90th percentile range."""
    lo, hi, _ = _per_unit_stats(X, M)
    Xc = np.clip(X, lo[:, None, :], hi[:, None, :])
    return np.where(M, Xc, X).astype(X.dtype), M


def stale_noise(X, M, frac, rng):
    """Stale values with small noise (2 percent of the window SD), defeating exact-repeat checks."""
    X2, M2 = stale(X, M, frac, rng)
    _, _, sd = _per_unit_stats(X, M)
    changed = (X2 != X) & M2
    noise = rng.randn(*X.shape) * (STALE_NOISE_FRAC * np.nan_to_num(sd))[:, None, :]
    return np.where(changed, X2 + noise, X2).astype(X.dtype), M2


def swap(X, M, rng):
    """Two available channels exchange values and masks (mislabelled leads or slots)."""
    X2, M2 = X.copy(), M.copy()
    av = _available(M)
    for i in range(len(X)):
        idx = np.flatnonzero(av[i])
        if len(idx) < 2:
            continue
        a, b = rng.choice(idx, 2, replace=False)
        X2[i, :, [a, b]] = X[i, :, [b, a]]
        M2[i, :, [a, b]] = M[i, :, [b, a]]
    return X2, M2


def polarity(X, M):
    """ECG electrodes reversed: every value negated."""
    return (-X).astype(X.dtype), M


def apply_fault(task: TaskConfig, name: str, X, M, rng):
    if name == "flatline0":
        return flatline0(X, M, task.block_frac, rng)
    if name == "clip":
        return clip(X, M)
    if name == "stale_noise":
        return stale_noise(X, M, task.block_frac, rng)
    if name == "swap":
        return swap(X, M, rng)
    if name == "polarity":
        return polarity(X, M)
    raise ValueError(f"unknown fault {name!r}")


def faults_for(task: TaskConfig) -> tuple[str, ...]:
    ecg = task.input.startswith("ECG")
    return tuple(f for f in HELDOUT_FAULTS if ecg or f not in ECG_ONLY)


def mixture_weights(task: TaskConfig, name: str) -> dict[str, float]:
    """Frozen deployment mixtures (docs/PREREGISTRATION_CCD2.md).

    mix: 50 percent clean, 25 percent block gap, 25 percent quality faults split evenly
    between stale values and an unsupported layout (lead I for 12-lead ECG, the
    25 percent channel scenario elsewhere; stale only for single-channel inputs).
    heldout_mix: 50 percent clean, 50 percent split evenly over the held-out faults.
    """
    if name == "mix":
        if "leadI" in task.named_keep:
            return {"full": 0.5, "block": 0.25, "stale": 0.125, "leadI": 0.125}
        if task.spec.n_channels > 1:
            return {"full": 0.5, "block": 0.25, "stale": 0.125, "chan25": 0.125}
        return {"full": 0.5, "block": 0.25, "stale": 0.25}
    if name == "heldout_mix":
        fs = faults_for(task)
        return {"full": 0.5, **{f: 0.5 / len(fs) for f in fs}}
    raise ValueError(name)


def apply_any(task: TaskConfig, name: str, X, M, quanta, rng, units: np.ndarray | None = None):
    """Any named scenario: standard, held-out fault, or a mixture assigned per evaluation unit.
    Returns (X', M', assigned scenario per sample)."""
    n = len(X)
    if name in ("mix", "heldout_mix"):
        w = mixture_weights(task, name)
        names = list(w)
        units = np.arange(n) if units is None else units
        uniq, inv = np.unique(units, return_inverse=True)
        pick_u = rng.choice(len(names), size=len(uniq), p=np.array(list(w.values())))
        pick = pick_u[inv]
        X2, M2 = X.copy(), M.copy()
        for j, sc in enumerate(names):
            sel = np.flatnonzero(pick == j)
            if len(sel):
                X2[sel], M2[sel], _ = apply_any(task, sc, X[sel], M[sel], quanta, rng)
        return X2, M2, np.array(names, dtype=object)[pick]
    if name in HELDOUT_FAULTS:
        X2, M2 = apply_fault(task, name, X, M, rng)
    else:
        X2, M2 = apply(task, name, X, M, quanta, rng)
    return X2, M2, np.full(n, name, dtype=object)
