"""Respiratory rate from ECG-derived respiration (R-peak amplitude) or a respiration channel.

The rate is the Welch spectral peak in 0.1-0.6 Hz (6-36 breaths/min). A bin is NaN when
the peak holds less than ``MIN_PEAK_FRAC`` of the in-band power, i.e. no clear rhythm.
Validated against BIDMC manual breath annotations in ``mtmk.reliability``.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import welch

RESAMPLE_HZ = 4.0
BAND_HZ = (0.1, 0.6)
MIN_PEAK_FRAC = 0.15
MIN_BEATS_PER_MIN = 30


def _rate(sig: np.ndarray, fs: float) -> float:
    sig = sig - np.mean(sig)
    if len(sig) < int(30 * fs) or not np.any(sig):
        return float("nan")
    nper = min(len(sig), int(64 * fs))
    f, p = welch(sig, fs=fs, nperseg=nper, noverlap=nper // 2, nfft=max(nper, int(256 * fs)), detrend="linear")
    band = (f >= BAND_HZ[0]) & (f <= min(BAND_HZ[1], 0.95 * fs / 2))
    if band.sum() < 3:
        return float("nan")
    pb, fb = p[band], f[band]
    k = int(np.argmax(pb))
    lo, hi = max(0, k - 2), min(len(pb), k + 3)
    if pb[lo:hi].sum() < MIN_PEAK_FRAC * pb.sum():
        return float("nan")
    return float(fb[k] * 60.0)


def rate_from_rpeaks(ecg_filtered: np.ndarray, peaks: np.ndarray, fs: float, edges_s: np.ndarray) -> np.ndarray:
    """ECG-derived respiration: R-amplitude modulation, resampled to 4 Hz, per bin."""
    out = np.full(len(edges_s) - 1, np.nan)
    if len(peaks) < 10:
        return out
    t = peaks / fs
    amp = ecg_filtered[peaks]
    for b in range(len(edges_s) - 1):
        lo, hi = edges_s[b], edges_s[b + 1]
        sel = (t >= lo) & (t < hi)
        if sel.sum() < MIN_BEATS_PER_MIN * (hi - lo) / 60.0:
            continue
        ts, a = t[sel], amp[sel]
        grid = np.arange(ts[0], ts[-1], 1.0 / RESAMPLE_HZ)
        if len(grid) < 30 * RESAMPLE_HZ:
            continue
        out[b] = _rate(np.interp(grid, ts, a), RESAMPLE_HZ)
    return out


def rate_from_signal(x: np.ndarray, fs: float, edges_s: np.ndarray, t0: float = 0.0) -> np.ndarray:
    """Respiration channel (impedance, oro-nasal flow) -> breaths/min per bin."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full(len(edges_s) - 1, np.nan)
    for b in range(len(edges_s) - 1):
        i0 = int(round((edges_s[b] - t0) * fs))
        i1 = int(round((edges_s[b + 1] - t0) * fs))
        if i0 < 0 or i1 > len(x):
            continue
        seg = x[i0:i1]
        if np.isfinite(seg).mean() < 0.9:
            continue
        seg = np.where(np.isfinite(seg), seg, np.nanmean(seg))
        out[b] = _rate(seg, fs)
    return out
