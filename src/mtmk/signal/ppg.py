"""PPG systolic-peak detection (0.5-8 Hz band-pass, adaptive local threshold)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.signal import find_peaks

from .filters import bandpass, fill_nan


def detect_peaks(x: np.ndarray, fs: float) -> np.ndarray:
    raw, bad = fill_nan(x)
    if len(raw) < int(3 * fs):
        return np.zeros(0, dtype=np.int64)
    f = bandpass(raw, fs, 0.5, 8.0)
    f[bad] = 0.0
    w = max(3, int(1.5 * fs))
    span = maximum_filter1d(f, w) - minimum_filter1d(f, w)
    peaks, _ = find_peaks(f, distance=max(1, int(0.33 * fs)), prominence=0.3 * np.median(span))
    return peaks[~bad[peaks]].astype(np.int64)
