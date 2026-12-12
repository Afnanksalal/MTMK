"""Sample container and fixed-context windowing.

Every window carries exactly ``context_bins`` observed-or-NaN bins at its right end and
NaN padding before them, so the NaN layout is identical for all windows of a task and
cannot encode position in a recording (decision D14).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np


@dataclass
class Sample:
    x: np.ndarray  # [T, C] float32, NaN = missing
    y: np.ndarray  # int class or float targets [C] (NaN = no target)
    start: float  # seconds (or bin index) of the window end, for the manifest
    record: str = ""  # sub-unit (night, session, ECG record) inside a subject


def fixed_context(
    series: np.ndarray,
    labels: np.ndarray,
    steps: int,
    context_bins: int,
    stride: int,
    record: str = "",
    bin_s: float = 1.0,
) -> Iterator[Sample]:
    if not 1 <= context_bins <= steps:
        raise ValueError(f"context_bins {context_bins} must be in 1..{steps}")
    if stride < 1:
        raise ValueError("stride must be >= 1")
    nb, c = series.shape
    for end in range(context_bins - 1, nb, stride):
        y = int(labels[end])
        if y < 0:
            continue
        ctx = series[end - context_bins + 1 : end + 1]
        if not np.isfinite(ctx).any():
            continue
        x = np.full((steps, c), np.nan, dtype=np.float32)
        x[steps - context_bins :] = ctx
        yield Sample(x, np.int64(y), float(end * bin_s), record)


def minute_windows(
    steps: int,
    n_slots: int,
    minute_channels: dict[int, np.ndarray],
    bin_end_channels: dict[int, np.ndarray],
    minute_labels: np.ndarray,
    context_bins: int,
    stride_min: int,
    record: str = "",
    bin_min: int = 5,
    label_agree: int = 4,
    min_minutes: int = 3,
) -> list[Sample]:
    """Windows of ``bin_min``-minute bins built from per-minute data.

    minute_channels: slot index -> value per minute (bin value = mean of >= min_minutes
    finite minutes). bin_end_channels: slot index -> value for the bin ending at minute e
    (array of length n_min + 1, e.g. HRV computed directly over that bin). A window ends
    at minute ``end``; its label is the class holding >= label_agree of the last bin's
    minutes (labels < 0 ignored).
    """
    n_min = len(minute_labels)
    out: list[Sample] = []
    for end in range(context_bins * bin_min, n_min + 1, stride_min):
        last = minute_labels[end - bin_min : end]
        vals, counts = np.unique(last[last >= 0], return_counts=True)
        if len(vals) == 0 or counts.max() < label_agree:
            continue
        x = np.full((steps, n_slots), np.nan, dtype=np.float32)
        for k in range(context_bins):
            e = end - (context_bins - 1 - k) * bin_min
            s = e - bin_min
            row = steps - context_bins + k
            for j, arr in minute_channels.items():
                seg = arr[s:e]
                if np.isfinite(seg).sum() >= min_minutes:
                    x[row, j] = np.nanmean(seg)
            for j, arr in bin_end_channels.items():
                x[row, j] = arr[e]
        if not np.isfinite(x).any():
            continue
        out.append(Sample(x, np.int64(vals[counts.argmax()]), float(end * 60), record))
    return out
