"""Relative EEG band power per 30 s epoch (Welch, 4 s segments)."""

from __future__ import annotations

import numpy as np
from scipy.signal import welch

BANDS = {
    "eeg_delta": (0.5, 4.0),
    "eeg_theta": (4.0, 8.0),
    "eeg_alpha": (8.0, 12.0),
    "eeg_sigma": (12.0, 15.0),
    "eeg_beta": (15.0, 30.0),
}
TOTAL = (0.5, 30.0)
MAX_ABS_UV = 500.0
MIN_STD_UV = 1.0


def epoch_band_powers(x: np.ndarray, fs: float, epoch_s: float = 30.0) -> np.ndarray:
    """[n_epochs, 5] relative powers in BANDS order. Artefact or flat epochs are NaN."""
    n = int(epoch_s * fs)
    ne = len(x) // n
    out = np.full((ne, len(BANDS)), np.nan)
    if ne == 0:
        return out
    ep = np.asarray(x[: ne * n], dtype=np.float64).reshape(ne, n)
    good = np.isfinite(ep).all(1) & (np.abs(ep).max(1) <= MAX_ABS_UV) & (ep.std(1) >= MIN_STD_UV)
    if not good.any():
        return out
    f, p = welch(ep[good], fs=fs, nperseg=int(4 * fs), axis=1)
    tot = (f >= TOTAL[0]) & (f < TOTAL[1])
    total = p[:, tot].sum(1)
    vals = np.stack([p[:, (f >= lo) & (f < hi)].sum(1) / total for lo, hi in BANDS.values()], axis=1)
    out[good] = vals
    return out


def epoch_emg_log(x: np.ndarray, fs: float, epoch_s: float = 30.0, envelope: bool = False) -> np.ndarray:
    """log10 EMG level per epoch: mean of an envelope channel, or RMS of a raw channel."""
    n = max(1, int(epoch_s * fs))
    ne = len(x) // n
    if ne == 0:
        return np.zeros(0)
    ep = np.asarray(x[: ne * n], dtype=np.float64).reshape(ne, n)
    lvl = np.abs(ep).mean(1) if envelope else np.sqrt(np.mean((ep - ep.mean(1, keepdims=True)) ** 2, axis=1))
    with np.errstate(divide="ignore"):
        out = np.log10(lvl)
    out[~np.isfinite(out)] = np.nan
    return out
