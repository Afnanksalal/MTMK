"""PhysioNet/CinC Challenge 2011 set A -> ECG12 confirmation samples, label = ECG quality.

Set A holds 12-lead, 10 s, 500 Hz, 16-bit ECGs recorded by volunteers and novice users with
a mobile-phone based acquisition set-up, and graded for quality by human annotators. The
organisers published the grades of set A only, as ``RECORDS-acceptable`` and
``RECORDS-unacceptable``. Set B has no public grades; this adapter never reads it
(``subjects`` lists set A only), even if ``set-b`` is present on disk.

Label ``y`` (int64 scalar): 0 = acceptable, 1 = unacceptable (the real acquisition fault:
lead misplacement or reversal, flat or disconnected leads, baseline wander, muscle and
mains noise). A record in neither list, or in both, is an error: the grade is never guessed.

Signals follow the ECG12 contract: 500 Hz resampled to 100 Hz (polyphase), 10 s, leads in
the schema order, mV, values outside the schema range set to NaN. Flat or disconnected
leads are real recorded samples and are kept as recorded (never replaced by NaN); that is
the fault the confirmation study measures. Subject = record: the challenge does not release
a person id.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..config import TaskConfig
from ..paths import DATA
from ..windows import Sample
from .challenge12 import SECONDS, load_record

log = logging.getLogger(__name__)

NAME = "cinc2011"
SET_A = "set-a"
ACCEPTABLE, UNACCEPTABLE = 0, 1
# Grade lists published with the challenge. They sit inside set-a/ in the PhysioNet
# distribution; the dataset root is accepted too so a relocated copy still resolves.
LISTS = {"RECORDS-acceptable": ACCEPTABLE, "RECORDS-unacceptable": UNACCEPTABLE}


def root() -> Path:
    return DATA / "cinc2011"


def read_list(path: Path) -> list[str]:
    return [ln.strip().split("/")[-1] for ln in path.read_text().splitlines() if ln.strip()]


def grades(base: Path | None = None) -> dict[str, int]:
    """record id -> ACCEPTABLE / UNACCEPTABLE for set A."""
    return _grades(base or root())


@lru_cache(maxsize=4)
def _grades(base: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for name, grade in LISTS.items():
        path = next((p for p in (base / SET_A / name, base / name) if p.exists()), None)
        if path is None:
            raise FileNotFoundError(f"cinc2011: {name} not found under {base}")
        for rec in read_list(path):
            if rec in out:
                raise ValueError(f"cinc2011: record {rec} is graded twice")
            out[rec] = grade
    return out


def subjects() -> list[str]:
    graded = grades()
    on_disk = {p.stem for p in (root() / SET_A).glob("*.hea")}
    missing = sorted(set(graded) - on_disk)
    if missing:
        raise FileNotFoundError(f"cinc2011: {len(missing)} graded records without files, first {missing[0]}")
    return sorted(graded)


def samples(task: TaskConfig, subject: str) -> list[Sample]:
    y = grades()[subject]
    x = load_record(root() / SET_A / subject, task.spec)
    if x is None:
        raise ValueError(f"cinc2011 {subject}: shorter than {SECONDS} s")
    return [Sample(x, np.int64(y), 0.0, record=subject)]
