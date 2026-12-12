"""Fixed-width time binning. Bins without enough data are NaN; nothing is filled."""

from __future__ import annotations

import numpy as np


def _index(t: np.ndarray, t0: float, width: float, nbins: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.floor((np.asarray(t, dtype=np.float64) - t0) / width).astype(np.int64)
    return idx, (idx >= 0) & (idx < nbins)


def mean(t, v, t0: float, width: float, nbins: int, min_count: int = 1) -> np.ndarray:
    idx, ok = _index(t, t0, width, nbins)
    v = np.asarray(v, dtype=np.float64)
    ok &= np.isfinite(v)
    cnt = np.bincount(idx[ok], minlength=nbins)
    s = np.bincount(idx[ok], weights=v[ok], minlength=nbins)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s / cnt
    out[cnt < min_count] = np.nan
    return out


def var(t, v, t0: float, width: float, nbins: int, min_count: int = 2) -> np.ndarray:
    idx, ok = _index(t, t0, width, nbins)
    v = np.asarray(v, dtype=np.float64)
    ok &= np.isfinite(v)
    cnt = np.bincount(idx[ok], minlength=nbins)
    s = np.bincount(idx[ok], weights=v[ok], minlength=nbins)
    s2 = np.bincount(idx[ok], weights=v[ok] ** 2, minlength=nbins)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = s / cnt
        out = np.maximum(s2 / cnt - m**2, 0.0)
    out[cnt < min_count] = np.nan
    return out


def regular_mean(x: np.ndarray, fs: float, width_s: float, nbins: int, min_frac: float = 0.5) -> np.ndarray:
    """Mean per bin for a regularly sampled 1-D signal starting at t=0 (NaN-aware)."""
    n = int(round(width_s * fs))
    x = np.asarray(x, dtype=np.float64)
    out = np.full(nbins, np.nan)
    if n <= 0:
        return out
    usable = min(nbins, len(x) // n)
    if usable:
        seg = x[: usable * n].reshape(usable, n)
        good = np.isfinite(seg)
        frac = good.mean(1)
        with np.errstate(invalid="ignore"):
            m = np.nansum(np.where(good, seg, 0.0), axis=1) / np.maximum(good.sum(1), 1)
        m[frac < min_frac] = np.nan
        out[:usable] = m
    return out


def majority_labels(
    t: np.ndarray, labels: np.ndarray, width: float, nbins: int, min_agree: int, t0: float = 0.0
) -> np.ndarray:
    """Per-bin label = class with at least ``min_agree`` members among the bin's labels, else -1.
    Labels < 0 are ignored."""
    idx, ok = _index(t, t0, width, nbins)
    labels = np.asarray(labels, dtype=np.int64)
    ok &= labels >= 0
    out = np.full(nbins, -1, dtype=np.int64)
    if not ok.any():
        return out
    k = int(labels[ok].max()) + 1
    counts = np.zeros((nbins, k), dtype=np.int64)
    np.add.at(counts, (idx[ok], labels[ok]), 1)
    best = counts.argmax(1)
    out[counts.max(1) >= min_agree] = best[counts.max(1) >= min_agree]
    return out


def enmo(acc_g: np.ndarray) -> np.ndarray:
    """Euclidean norm minus one, floored at zero (van Hees et al. 2013), in g."""
    return np.maximum(np.linalg.norm(acc_g, axis=1) - 1.0, 0.0)


def check_g(acc_g: np.ndarray, bounds: tuple[float, float], name: str) -> None:
    med = float(np.nanmedian(np.linalg.norm(acc_g, axis=1)))
    if not bounds[0] <= med <= bounds[1]:
        raise ValueError(f"{name}: median acceleration magnitude {med:.3f} g outside {bounds} g; wrong unit?")


def clock_features(clock_hours: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(tod_sin, circadian in 0..1) from clock hour of day (float)."""
    s = np.sin(2 * np.pi * np.asarray(clock_hours, dtype=np.float64) / 24.0)
    return s, (1.0 + s) / 2.0
