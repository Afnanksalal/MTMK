"""Shared Empatica E4 processing for the E2 contract (5-min bins, 2 h nominal window).

Channels: rmssd and rhr from E4 inter-beat intervals (cleaned, adjacency-aware),
skin_temp from TEMP, activity as mean ENMO (g). spo2, circadian and sleep_duration are
not measured or not recoverable (E4 timestamps are UTC with no stated time zone, and
the wearable-stress dataset shifts dates for de-identification) and stay NaN.

Window label: one class must hold at least 4 of the 5 minutes of the last bin.
"""

from __future__ import annotations

import numpy as np

from .. import binning, schema
from ..config import TaskConfig
from ..signal import hrv
from ..windows import Sample, minute_windows

BIN_MIN = 5
LABEL_MIN_AGREE = 4
TEMP_SPIKE_C_PER_MIN = 0.5
MIN_MINUTES_PER_BIN = 3


def align_offset(segment: np.ndarray, full: np.ndarray, probe: int = 256) -> int:
    """Sample offset at which ``segment`` starts inside ``full`` (exact match of a probe)."""
    seg = np.asarray(segment, dtype=np.float64).ravel()
    ful = np.asarray(full, dtype=np.float64).ravel()
    p = seg[:probe]
    cand = np.flatnonzero(np.isclose(ful, p[0], atol=1e-9, rtol=0))
    for c in cand:
        if c + len(p) <= len(ful) and np.allclose(ful[c : c + len(p)], p, atol=1e-6, rtol=0):
            return int(c)
    raise ValueError("segment not found inside the full recording")


def _per_minute(x: np.ndarray, fs: float, n_min: int, fn) -> np.ndarray:
    n = int(round(fs * 60))
    out = np.full(n_min, np.nan)
    for m in range(n_min):
        seg = x[m * n : (m + 1) * n]
        if len(seg) >= 0.5 * n and np.isfinite(seg).all():
            out[m] = fn(seg)
    return out


def minute_series(acc_g: np.ndarray, acc_fs: float, temp: np.ndarray | None, temp_fs: float, n_min: int):
    act = _per_minute(acc_g, acc_fs, n_min, lambda s: float(binning.enmo(s).mean()))
    if temp is None:
        tmp = np.full(n_min, np.nan)
    else:
        tmp = _per_minute(temp.reshape(-1, 1), temp_fs, n_min, lambda s: float(s.mean()))
        tmp = schema.clip_to_range("skin_temp", tmp)
        jump = np.zeros(n_min, dtype=bool)
        jump[1:] = np.abs(np.diff(tmp)) > TEMP_SPIKE_C_PER_MIN
        tmp[jump] = np.nan
    return act, tmp


def windows(task: TaskConfig, acc_g, acc_fs, temp, temp_fs, ibi_t, ibi, minute_labels, record: str) -> list[Sample]:
    """minute_labels: int per minute from the series start, -1 = unlabelled."""
    spec = task.spec
    sl = spec.slots
    n_min = len(minute_labels)
    act, tmp = minute_series(acc_g, acc_fs, temp, temp_fs, n_min)
    act = schema.clip_to_range("activity", act)
    hr = np.full(n_min + 1, np.nan)
    rm = np.full(n_min + 1, np.nan)
    if len(ibi_t):
        ibis = hrv.from_ibi(ibi_t, ibi)
        ends = np.arange(BIN_MIN, n_min + 1)
        for e in ends:
            st = hrv.window_stats(ibis, np.array([(e - BIN_MIN) * 60.0, e * 60.0]))[0]
            hr[e], rm[e] = st[0], st[1]
    return minute_windows(
        spec.steps,
        spec.n_channels,
        minute_channels={sl.index("skin_temp"): tmp, sl.index("activity"): act},
        bin_end_channels={
            sl.index("rhr"): schema.clip_to_range("rhr", hr),
            sl.index("rmssd"): schema.clip_to_range("rmssd", rm),
        },
        minute_labels=minute_labels,
        context_bins=int(task.window["context_bins"]),
        stride_min=int(task.window.get("stride_min", 1)),
        record=record,
        bin_min=BIN_MIN,
        label_agree=LABEL_MIN_AGREE,
        min_minutes=MIN_MINUTES_PER_BIN,
    )
