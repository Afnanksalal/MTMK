"""PhysioNet wearable-device dataset (Hongn et al. 2025), STRESS sessions -> E2.

Segments come from tags.csv with the session start prepended (index 0), as in the
dataset's notebook. Protocol V1 (S01-S18): baseline [1,2]; stress Stroop [3,4],
TMCT [5,6], opinions [7,8] and [9,10], subtraction [11,12]; rests [4,5], [6,7].
Protocol V2 (f01-f18): baseline [1,2]; stress TMCT [2,3], opinions [4,5] and [6,7],
subtraction [8,9]; rests [3,4], [7,8]. Baseline and rests -> non-stress (0), tasks ->
stress (1). Known defects from data_constraints.txt are handled: S02 is truncated where
its duplicated data starts, f07's PPG and temperature are invalid (dock left on) and
set to NaN, f14 is split without usable tags and is excluded.
"""

from __future__ import annotations

import logging

import numpy as np

from .. import binning, schema
from ..config import TaskConfig
from ..io import e4
from ..paths import DATA
from ..windows import Sample
from .e4common import windows

log = logging.getLogger(__name__)
NAME = "wearable-stress"
V1 = {"non_stress": [(1, 2), (4, 5), (6, 7)], "stress": [(3, 4), (5, 6), (7, 8), (9, 10), (11, 12)], "min_tags": 12}
V2 = {"non_stress": [(1, 2), (3, 4), (7, 8)], "stress": [(2, 3), (4, 5), (6, 7), (8, 9)], "min_tags": 9}
# data_constraints.txt: 1-based file rows where duplicated data starts (2 header rows)
TRUNCATE_ROWS = {"S02": {"ACC": 49545, "BVP": 99091, "TEMP": 6195}}
INVALID_PPG_TEMP = {"f07"}
EXCLUDED = {"f14_a", "f14_b"}


def root():
    return DATA / "wearable-stress" / "Wearable_Dataset" / "STRESS"


def subjects() -> list[str]:
    return sorted(p.name for p in root().iterdir() if p.is_dir() and p.name not in EXCLUDED)


def _read(path):
    return path.read_text(encoding="utf-8", errors="replace")


def minute_labels(tags_rel_s: np.ndarray, duration_s: float, protocol: dict) -> np.ndarray:
    """Second-resolution segment labels collapsed to minutes (>= 30 s of one class)."""
    sec = np.full(int(duration_s), -1, dtype=np.int64)
    for cls, spans in ((0, protocol["non_stress"]), (1, protocol["stress"])):
        for a, b in spans:
            lo, hi = int(max(0, tags_rel_s[a])), int(min(len(sec), tags_rel_s[b]))
            if hi > lo:
                sec[lo:hi] = cls
    n_min = len(sec) // 60
    out = np.full(n_min, -1, dtype=np.int64)
    for m in range(n_min):
        seg = sec[m * 60 : (m + 1) * 60]
        for cls in (0, 1):
            if np.sum(seg == cls) >= 30:
                out[m] = cls
    return out


def samples(task: TaskConfig, subject: str) -> list[Sample]:
    base = root() / subject
    protocol = V1 if subject.startswith("S") else V2
    acc = e4.read_signal(_read(base / "ACC.csv"))
    temp = e4.read_signal(_read(base / "TEMP.csv"))
    _, ibi_t, ibi = e4.read_ibi(_read(base / "IBI.csv"))
    tags = e4.read_tags(_read(base / "tags.csv"))
    acc_data, temp_data = acc.data, temp.data[:, 0]
    if subject in TRUNCATE_ROWS:
        cut = TRUNCATE_ROWS[subject]
        acc_data = acc_data[: cut["ACC"] - 3]
        temp_data = temp_data[: cut["TEMP"] - 3]
    duration_s = len(acc_data) / acc.fs
    if subject in INVALID_PPG_TEMP:
        temp_data = None
        ibi_t, ibi = np.zeros(0), np.zeros(0)
    keep = (ibi_t >= 0) & (ibi_t < duration_s)
    ibi_t, ibi = ibi_t[keep], ibi[keep]
    if len(tags) < protocol["min_tags"]:
        log.warning("wearable-stress %s: %d tags, protocol needs %d; skipped", subject, len(tags), protocol["min_tags"])
        return []
    rel = np.concatenate([[0.0], tags - acc.start])
    g = acc_data / schema.acc_divisor("wearable_stress_wrist")
    binning.check_g(g, schema.acc_g_bounds(), f"wearable-stress {subject}")
    labels = minute_labels(rel, duration_s, protocol)
    return windows(task, g, acc.fs, temp_data, temp.fs, ibi_t, ibi, labels, record=subject)
