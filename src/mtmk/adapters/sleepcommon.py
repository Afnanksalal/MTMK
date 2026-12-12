"""Shared sleep-staging helpers: 30 s epochs -> 5-min bins, AASM 4-class mapping."""

from __future__ import annotations

import numpy as np

from .. import binning
from ..config import TaskConfig
from ..windows import Sample, fixed_context

EPOCH_S = 30.0
EPOCHS_PER_BIN_AGREE = 6  # of 10 epochs in a 5-min bin
MIN_NIGHT_H = 4.0
STAGE_TEXT = {"W": 0, "N1": 1, "N2": 1, "N3": 2, "N4": 2, "1": 1, "2": 1, "3": 2, "4": 2, "R": 3, "REM": 3}


def stage_code(text: str) -> int:
    """'Sleep stage N2' -> 1 (light). Unknown, movement and '?' -> -1."""
    t = text.strip()
    for prefix in ("Sleep stage ", "Sleep_stage_"):
        if t.startswith(prefix):
            t = t[len(prefix) :]
    return STAGE_TEXT.get(t.strip(), -1)


def bin_labels(epoch_t: np.ndarray, epoch_lab: np.ndarray, step_s: float, nbins: int) -> np.ndarray:
    return binning.majority_labels(epoch_t, epoch_lab, step_s, nbins, EPOCHS_PER_BIN_AGREE)


def long_enough(epoch_lab: np.ndarray) -> bool:
    return np.sum(np.asarray(epoch_lab) >= 0) * EPOCH_S / 3600.0 >= MIN_NIGHT_H


def night_windows(task: TaskConfig, series: np.ndarray, labels: np.ndarray, record: str) -> list[Sample]:
    spec = task.spec
    return list(
        fixed_context(
            series,
            labels,
            spec.steps,
            int(task.window["context_bins"]),
            int(task.window["stride_bins"]),
            record=record,
            bin_s=spec.step_s,
        )
    )
