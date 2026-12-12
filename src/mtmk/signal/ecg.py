"""QRS (R-peak) detection.

Pan-Tompkins (1985): 5-15 Hz band-pass, derivative, squaring, 150 ms moving-window
integration, adaptive signal and noise peak levels, a 200 ms refractory period,
T-wave rejection inside 360 ms, and search-back at half threshold over long gaps.
Validated against the MIT-BIH Arrhythmia annotations in ``mtmk.reliability``.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import find_peaks

from .filters import bandpass, fill_nan

REFRACTORY_S = 0.2
TWAVE_S = 0.36
SEARCHBACK_FACTOR = 1.66
SIGNAL_WEIGHT = 0.125
THRESHOLD_FRAC = 0.15  # chosen on MIT-BIH by F1 (see docs/METHODS.md); in-sample there


def _pan_tompkins_decisions(mwi: np.ndarray, slope_env: np.ndarray, fs: float) -> np.ndarray:
    """Adaptive signal/noise peak levels (SPKI, NPKI), T-wave rejection and search-back."""
    cand, _ = find_peaks(mwi, distance=max(1, int(REFRACTORY_S * fs)))
    if len(cand) == 0:
        return cand.astype(np.int64)
    init = mwi[: int(2 * fs)]
    spki = 0.25 * float(init.max())
    npki = 0.5 * float(init.mean())
    thr1 = npki + THRESHOLD_FRAC * (spki - npki)
    peaks: list[int] = []
    pending: list[int] = []
    rr: list[int] = []
    searched = -1
    for c in cand:
        c = int(c)
        if len(peaks) >= 2 and rr and pending and peaks[-1] != searched:
            rr_avg = float(np.mean(rr[-8:]))
            if c - peaks[-1] > SEARCHBACK_FACTOR * rr_avg:
                # At most one search-back per beat: keeps the loop linear through long
                # artefact stretches where no beat is accepted for minutes.
                thr2 = 0.5 * thr1
                searched = peaks[-1]
                options = [p for p in pending if mwi[p] > thr2 and p - peaks[-1] > REFRACTORY_S * fs]
                if options:
                    best = max(options, key=lambda p: mwi[p])
                    rr.append(best - peaks[-1])
                    peaks.append(best)
                    spki = 0.25 * float(mwi[best]) + 0.75 * spki
                    pending = [p for p in pending if p > best]
        v = float(mwi[c])
        if v > thr1:
            if peaks and (c - peaks[-1]) < TWAVE_S * fs and slope_env[c] < 0.5 * slope_env[peaks[-1]]:
                npki = SIGNAL_WEIGHT * v + (1 - SIGNAL_WEIGHT) * npki
            else:
                if peaks:
                    rr.append(c - peaks[-1])
                peaks.append(c)
                spki = SIGNAL_WEIGHT * v + (1 - SIGNAL_WEIGHT) * spki
                pending = []
        else:
            npki = SIGNAL_WEIGHT * v + (1 - SIGNAL_WEIGHT) * npki
            pending.append(c)
        thr1 = npki + THRESHOLD_FRAC * (spki - npki)
    return np.array(sorted(peaks), dtype=np.int64)


def detect_r_peaks(x: np.ndarray, fs: float) -> np.ndarray:
    """Sample indices of R peaks. NaN stretches yield no beats."""
    if fs < 50:
        raise ValueError("ECG sampling rate must be >= 50 Hz")
    raw, bad = fill_nan(x)
    if len(raw) < int(2 * fs):
        return np.zeros(0, dtype=np.int64)
    f = bandpass(raw, fs, 5.0, 15.0)
    f[bad] = 0.0
    slope = np.gradient(f) * fs
    w = max(1, int(round(0.15 * fs)))
    mwi = np.convolve(slope**2, np.ones(w) / w, mode="same")
    slope_env = maximum_filter1d(np.abs(slope), size=max(1, int(0.075 * fs)))
    peaks = _pan_tompkins_decisions(mwi, slope_env, fs)
    if len(peaks) == 0:
        return peaks

    # Refine to the band-passed extremum; pick polarity from the median beat.
    half = int(0.1 * fs)
    idx = np.clip(peaks[:, None] + np.arange(-half, half + 1)[None, :], 0, len(f) - 1)
    seg = f[idx]
    polarity = 1.0 if np.median(seg.max(1)) >= np.median(-seg.min(1)) else -1.0
    r = idx[np.arange(len(peaks)), np.argmax(polarity * seg, axis=1)]
    r = np.unique(r)
    # Merge beats closer than the refractory period, keeping the larger one.
    if len(r) > 1:
        keep = np.ones(len(r), bool)
        for i in range(1, len(r)):
            if r[i] - r[i - 1] < REFRACTORY_S * fs:
                if polarity * f[r[i]] > polarity * f[r[i - 1]]:
                    keep[i - 1] = False
                else:
                    keep[i] = False
        r = r[keep]
    return r[~bad[r]].astype(np.int64)
