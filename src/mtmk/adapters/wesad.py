"""WESAD (Schmidt et al. 2018) -> E2, stress vs non-stress.

Labels (700 Hz, synchronised with the wrist streams in the pickle): 1 baseline and
3 amusement -> non-stress (0), 2 TSST stress -> 1, everything else ignored. This is the
binary task of the WESAD paper. Wrist ACC in the pickle is raw E4 counts (1/64 g).
The pickle's wrist streams are a crop of the E4 session; inter-beat intervals from the
E4 export are shifted onto the crop by locating the cropped BVP inside BVP.csv.
"""

from __future__ import annotations

import pickle
import zipfile

import numpy as np

from .. import binning, schema
from ..config import TaskConfig
from ..io import e4
from ..paths import DATA
from ..windows import Sample
from .e4common import align_offset, windows

NAME = "wesad"
LABEL_FS = 700
LABEL_MAP = {1: 0, 3: 0, 2: 1}


def root():
    return DATA / "wesad"


def subjects() -> list[str]:
    return sorted((p.name for p in root().iterdir() if p.is_dir() and p.name.startswith("S")), key=lambda s: int(s[1:]))


def minute_labels(raw: np.ndarray, fs: int) -> np.ndarray:
    n = fs * 60
    n_min = len(raw) // n
    out = np.full(n_min, -1, dtype=np.int64)
    for m in range(n_min):
        seg = raw[m * n : (m + 1) * n]
        vals, cnt = np.unique(seg, return_counts=True)
        v = int(vals[cnt.argmax()])
        if cnt.max() >= 0.5 * n and v in LABEL_MAP:
            out[m] = LABEL_MAP[v]
    return out


def samples(task: TaskConfig, subject: str) -> list[Sample]:
    base = root() / subject
    with open(base / f"{subject}.pkl", "rb") as fh:
        d = pickle.load(fh, encoding="latin1")
    w = d["signal"]["wrist"]
    acc = w["ACC"].astype(np.float64) / schema.acc_divisor("wesad_wrist")
    binning.check_g(acc, schema.acc_g_bounds(), f"wesad {subject}")
    with zipfile.ZipFile(base / f"{subject}_E4_Data.zip") as z:
        bvp = e4.read_signal(z.read("BVP.csv").decode())
        _, ibi_t, ibi = e4.read_ibi(z.read("IBI.csv").decode())
    offset_s = align_offset(w["BVP"][:, 0], bvp.data[:, 0]) / bvp.fs
    ibi_t = ibi_t - offset_s
    keep = ibi_t >= 0
    labels = minute_labels(d["label"].astype(np.int64), LABEL_FS)
    return windows(task, acc, 32.0, w["TEMP"][:, 0], 4.0, ibi_t[keep], ibi[keep], labels, record=subject)
