"""12-lead ECG recordings in the PhysioNet/CinC Challenge 2020-2021 WFDB format (SNOMED-CT
diagnoses in a '# Dx:' header comment) -> ECG12 confirmation samples.

Used only as untouched confirmation sets for CCD v2 (docs/PREREGISTRATION_CCD2.md):
Georgia (Challenge 2021 public training slice) and Chapman-Shaoxing plus Ningbo
(PhysioNet 'ecg-arrhythmia' 1.0.0). PTB and PTB-XL recordings are never read.

Label (frozen before any confirmation data were summarised): normal (0) when every
diagnosis is a sinus rhythm statement {426783006 sinus rhythm, 426177001 sinus
bradycardia, 427084000 sinus tachycardia, 427393009 sinus arrhythmia}; abnormal (1)
otherwise. Signals: 500 Hz resampled to 100 Hz (polyphase), first 10 s, leads in the
schema order, mV. Recordings shorter than 10 s or without a diagnosis are excluded;
recordings whose WFDB header cannot be parsed are excluded and logged (deviation 1).
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import resample_poly

from .. import schema
from ..config import TaskConfig
from ..windows import Sample

log = logging.getLogger(__name__)
SINUS = frozenset({426783006, 426177001, 427084000, 427393009})
SECONDS = 10


def read_dx(header: Path) -> list[int]:
    for line in header.read_text(errors="replace").splitlines():
        if line.startswith("#") and "Dx" in line:
            body = line.split(":", 1)[1]
            return [int(t) for t in body.replace(" ", "").split(",") if t.strip().isdigit()]
    return []


def label_of(dx: list[int]) -> int | None:
    if not dx:
        return None
    return 0 if set(dx) <= SINUS else 1


def load_record(path_no_ext: Path, spec) -> np.ndarray | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sig, meta = wfdb.rdsamp(str(path_no_ext))
    fs = int(meta["fs"])
    if sig.shape[0] < SECONDS * fs:
        return None
    names = [n.upper() for n in meta["sig_name"]]
    x = sig[: SECONDS * fs, [names.index(s) for s in spec.slots]].astype(np.float64)
    target = int(spec.fs)
    from math import gcd

    g = gcd(target, fs)
    x = resample_poly(x, target // g, fs // g, axis=0)[: spec.steps]
    return schema.clip_to_range("ecg", x).astype(np.float32)


def make(root_fn, pattern: str):
    def subjects() -> list[str]:
        root = root_fn()
        return sorted(str(p.relative_to(root).with_suffix("")) for p in root.glob(pattern))

    def samples(task: TaskConfig, subject: str) -> list[Sample]:
        base = root_fn() / subject
        y = label_of(read_dx(base.with_suffix(".hea")))
        if y is None:
            return []
        try:
            x = load_record(base, task.spec)
        except (IndexError, ValueError) as exc:  # malformed WFDB header: excluded and logged
            log.warning("%s: unreadable header (%s); excluded", subject, exc)
            return []
        if x is None:
            return []
        return [Sample(x, np.int64(y), 0.0, record=subject)]

    return subjects, samples
