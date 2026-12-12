"""PPG-DaLiA (Reiss et al. 2019) -> E2, dynamic vs static activity.

Activity ids (4 Hz, aligned with the wrist streams): sitting 1, driving 5, lunch 6 and
working 8 -> static (0); stairs 2, cycling 4 and walking 7 -> dynamic (1); transient 0
and table soccer 3 are ignored. Wrist ACC in the pickle is already in g.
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

NAME = "ppg-dalia"
ACTIVITY_FS = 4
LABEL_MAP = {1: 0, 5: 0, 6: 0, 8: 0, 2: 1, 4: 1, 7: 1}


def root():
    return DATA / "ppg-dalia"


def subjects() -> list[str]:
    return sorted((p.name for p in root().iterdir() if p.is_dir() and p.name.startswith("S")), key=lambda s: int(s[1:]))


def minute_labels(act: np.ndarray) -> np.ndarray:
    n = ACTIVITY_FS * 60
    n_min = len(act) // n
    out = np.full(n_min, -1, dtype=np.int64)
    for m in range(n_min):
        vals, cnt = np.unique(act[m * n : (m + 1) * n], return_counts=True)
        v = int(vals[cnt.argmax()])
        if cnt.max() >= 0.5 * n and v in LABEL_MAP:
            out[m] = LABEL_MAP[v]
    return out


def samples(task: TaskConfig, subject: str) -> list[Sample]:
    base = root() / subject
    with open(base / f"{subject}.pkl", "rb") as fh:
        d = pickle.load(fh, encoding="latin1")
    w = d["signal"]["wrist"]
    acc = w["ACC"].astype(np.float64) / schema.acc_divisor("ppg_dalia_pkl_wrist")
    binning.check_g(acc, schema.acc_g_bounds(), f"ppg-dalia {subject}")
    with zipfile.ZipFile(base / f"{subject}_E4.zip") as z:
        bvp = e4.read_signal(z.read("BVP.csv").decode())
        _, ibi_t, ibi = e4.read_ibi(z.read("IBI.csv").decode())
    offset_s = align_offset(w["BVP"][:, 0], bvp.data[:, 0]) / bvp.fs
    ibi_t = ibi_t - offset_s
    keep = ibi_t >= 0
    labels = minute_labels(d["activity"].reshape(-1).astype(np.int64))
    return windows(task, acc, 32.0, w["TEMP"][:, 0], 4.0, ibi_t[keep], ibi[keep], labels, record=subject)
