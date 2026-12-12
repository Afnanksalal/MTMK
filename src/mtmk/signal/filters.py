"""Zero-phase filters with input checks."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt


def bandpass(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 3) -> np.ndarray:
    nyq = fs / 2.0
    hi = min(hi, 0.95 * nyq)
    if not 0 < lo < hi:
        raise ValueError(f"bad band {lo}-{hi} Hz for fs={fs}")
    sos = butter(order, [lo / nyq, hi / nyq], btype="band", output="sos")
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= 3 * (2 * order + 1):
        return np.zeros_like(x)
    return sosfiltfilt(sos, x)


def fill_nan(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Zero NaNs for filtering and return the NaN mask so callers can blank results there."""
    x = np.asarray(x, dtype=np.float64)
    bad = ~np.isfinite(x)
    if bad.any():
        x = x.copy()
        x[bad] = 0.0
    return x, bad
