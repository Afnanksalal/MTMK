"""Inter-beat interval cleaning and windowed HRV (DESIGN section 4).

Rules: IBI kept in 300-2000 ms; an IBI deviating more than 20 percent from the median
of its 11-beat neighbourhood is ectopic or an artefact and dropped; successive
differences only between adjacent valid beats (no missing beat in between); a window
needs at least ``min_beats`` valid IBIs. RMSSD and SDNN additionally need at least
``MIN_VALID_FRAC`` of the window's in-range IBIs to pass the ectopic filter, otherwise
the rhythm is too irregular (arrhythmia, artefact) for HRV and both are NaN. HR is
60 / median of the in-range IBIs, which follows irregular rhythms and resists sporadic
false or missed beats.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

IBI_MIN_S = 0.3
IBI_MAX_S = 2.0
ECTOPIC_FRAC = 0.2
NEIGHBOURHOOD = 11
ADJ_TOL_S = 0.1
MIN_VALID_FRAC = 0.8


@dataclass(frozen=True)
class IBISeries:
    t: np.ndarray  # time of the beat that closes the interval, s
    ibi: np.ndarray  # s
    valid: np.ndarray  # bool
    adjacent: np.ndarray  # bool, beat i directly follows beat i-1


def from_peaks(peaks: np.ndarray, fs: float) -> IBISeries:
    t = np.asarray(peaks, dtype=np.float64) / fs
    return from_ibi(t[1:], np.diff(t))


def from_ibi(t: np.ndarray, ibi: np.ndarray) -> IBISeries:
    t = np.asarray(t, dtype=np.float64)
    ibi = np.asarray(ibi, dtype=np.float64)
    order = np.argsort(t, kind="stable")
    t, ibi = t[order], ibi[order]
    valid = np.isfinite(ibi) & (ibi >= IBI_MIN_S) & (ibi <= IBI_MAX_S)
    med = pd.Series(np.where(valid, ibi, np.nan)).rolling(NEIGHBOURHOOD, center=True, min_periods=3).median().to_numpy()
    with np.errstate(invalid="ignore"):
        valid &= ~(np.abs(ibi - med) > ECTOPIC_FRAC * med)
    adjacent = np.zeros(len(t), dtype=bool)
    if len(t) > 1:
        adjacent[1:] = (t[1:] - t[:-1]) <= ibi[1:] + ADJ_TOL_S
    return IBISeries(t, ibi, valid, adjacent)


def window_stats(s: IBISeries, edges: np.ndarray, min_beats: int = 10) -> np.ndarray:
    """[n_bins, 3] = HR (bpm), RMSSD (ms), SDNN (ms) per [edges[i], edges[i+1])."""
    edges = np.asarray(edges, dtype=np.float64)
    out = np.full((len(edges) - 1, 3), np.nan)
    lo_idx = np.searchsorted(s.t, edges[:-1], side="left")
    hi_idx = np.searchsorted(s.t, edges[1:], side="left")
    pair_ok = np.zeros(len(s.t), dtype=bool)
    if len(s.t) > 1:
        pair_ok[1:] = s.valid[1:] & s.valid[:-1] & s.adjacent[1:]
    diffs = np.zeros(len(s.t))
    if len(s.t) > 1:
        diffs[1:] = np.diff(s.ibi)
    in_range = np.isfinite(s.ibi) & (s.ibi >= IBI_MIN_S) & (s.ibi <= IBI_MAX_S)
    for b, (i0, i1) in enumerate(zip(lo_idx, hi_idx)):
        if i1 - i0 < min_beats:
            continue
        r = in_range[i0:i1]
        if r.sum() < min_beats:
            continue
        out[b, 0] = 60.0 / np.median(s.ibi[i0:i1][r])
        v = s.valid[i0:i1]
        if v.sum() < min_beats or v.sum() < MIN_VALID_FRAC * r.sum():
            continue
        x = s.ibi[i0:i1][v]
        p = pair_ok[i0 + 1 : i1]
        d = diffs[i0 + 1 : i1][p]
        out[b, 2] = x.std() * 1000.0
        if len(d) >= min_beats - 1:
            out[b, 1] = np.sqrt(np.mean(d**2)) * 1000.0
    return out
