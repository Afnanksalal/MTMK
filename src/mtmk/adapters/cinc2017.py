"""PhysioNet/CinC Challenge 2017 -> ECG1, single-lead rhythm (normal, AF, other, noisy).

Labels from REFERENCE-v3.csv. Signals (300 Hz, AliveCor, 9-61 s) are resampled to 100 Hz
and converted to mV. Each record is cut into non-overlapping 9 s segments plus one
right-aligned segment covering the end, so no segment is padded and record length cannot
leak through the mask (noisy records are much shorter: 49 percent under 30 s). Predictions
are averaged per record before scoring. Subject = record (the challenge holds one
recording per person for this purpose; patient ids are not released).
"""

from __future__ import annotations

import io
import zipfile
from functools import lru_cache

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import resample_poly

from .. import schema
from ..config import TaskConfig
from ..paths import DATA
from ..windows import Sample

NAME = "cinc2017"
FS_IN = 300
CODES = {"N": 0, "A": 1, "O": 2, "~": 3}
ADC_PER_MV = 1000.0


def root():
    return DATA / "cinc2017"


@lru_cache(maxsize=1)
def reference() -> dict[str, int]:
    ref = pd.read_csv(root() / "REFERENCE-v3.csv", header=None, names=["record", "label"])
    return {r: CODES[v] for r, v in zip(ref.record, ref.label, strict=True)}


def subjects() -> list[str]:
    return sorted(reference())


def subject_label(task: TaskConfig, subject: str) -> int:
    return reference()[subject]


def segment(x: np.ndarray, n: int) -> list[tuple[int, np.ndarray]]:
    if len(x) < n:
        return []
    starts = list(range(0, len(x) - n + 1, n))
    if starts[-1] + n < len(x):
        starts.append(len(x) - n)
    return [(s, x[s : s + n]) for s in starts]


def samples(task: TaskConfig, subject: str) -> list[Sample]:
    spec = task.spec
    with zipfile.ZipFile(root() / "training2017.zip") as z:
        raw = sio.loadmat(io.BytesIO(z.read(f"training2017/{subject}.mat")))["val"][0].astype(np.float64)
    x = resample_poly(raw / ADC_PER_MV, up=int(spec.fs), down=FS_IN)
    x = schema.clip_to_range("ecg", x)
    y = np.int64(reference()[subject])
    return [
        Sample(seg.reshape(-1, 1).astype(np.float32), y, s / spec.fs, record=subject)
        for s, seg in segment(x, spec.steps)
    ]
