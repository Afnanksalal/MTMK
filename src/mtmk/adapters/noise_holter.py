"""Noise Holter Database 1.0.0 (PhysioNet) -> ECG1 confirmation samples with REAL noise labels.

Source: ambulatory Holter ECG, 200 Hz, one or two leads (channels 'A' and 'B', lead
identity not documented), cut by the authors into segments of 4 s to about 6 min. Each
segment carries one expert quality class and one noise type for every lead it contains,
written in the header comment as ``CLASS:<Clean|N1|N2> | NOISE:<type> | EVENTS:<events>``.
A segment holds two leads only when both leads share the same class and events; otherwise
the annotated lead is stored alone.

ECG1 contract (900 steps at 100 Hz, one channel, mV). Each lead of each segment is a
separate recording unit (``record`` = ``<segment>:<lead>``); the subject is the patient.
Segments are resampled to 100 Hz (polyphase), cut into non-overlapping 9 s windows (the
remainder is dropped, nothing is padded, so segment length cannot leak through the mask)
and every window inherits the segment's label. Segments shorter than 9 s yield nothing.

Label ``y`` (int64 vector, see ``LABEL_COLUMNS``): quality class, noise type, lead, number of
leads in the segment, atrial fibrillation flag, any-event flag. The label is a real
annotated fault; it is NOT a rhythm class in the ECG1 (normal / AF / other / noisy) sense.
Values are stored in the separate ``.labels.npz`` file by ``build.build_confirmation``.
"""

from __future__ import annotations

import logging
import warnings
from functools import lru_cache
from math import gcd
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import resample_poly

from .. import schema
from ..config import TaskConfig
from ..paths import DATA
from ..windows import Sample

log = logging.getLogger(__name__)

NAME = "noise-holter"
WINDOW_S = 9  # ECG1 context: 900 steps at 100 Hz
# Header comment format documented in the dataset README ("Content", .hea files).
QUALITY = {"Clean": 0, "N1": 1, "N2": 2}
NOISE = {
    "None": 0,
    "Baseline Wander": 1,
    "Mid Frequency": 2,
    "High Frequency": 3,
    "Electromagnetic Noise": 4,
    "Motion Artifact": 5,
    "50 Hz Power Line Interference": 6,
}
LEADS = ("A", "B")  # channel names in every header
AF_EVENT = "A. Fib."
NO_EVENT = "None"
LABEL_COLUMNS = ("quality", "noise_type", "lead", "n_leads", "af", "any_event")


def root() -> Path:
    return DATA / "noise-holter" / "wfdb_files"


def parse_comment(comment: str) -> tuple[int, int, tuple[str, ...]]:
    """``CLASS:N1 | NOISE:Mid Frequency | EVENTS:SVPB | VPB`` -> (quality, noise, events).

    The events field is itself ' | '-separated (up to five events), so only the first two
    separators delimit fields."""
    parts = [p.strip() for p in comment.lstrip("# ").split("|", 2)]
    fields = dict(p.split(":", 1) for p in parts)
    events = tuple(e.strip() for e in fields["EVENTS"].split("|"))
    return QUALITY[fields["CLASS"].strip()], NOISE[fields["NOISE"].strip()], events


def label_row(quality: int, noise: int, lead: str, n_leads: int, events: tuple[str, ...]) -> np.ndarray:
    return np.array(
        [quality, noise, LEADS.index(lead), n_leads, int(AF_EVENT in events), int(events != (NO_EVENT,))],
        dtype=np.int64,
    )


def windows(x: np.ndarray, n: int) -> list[tuple[int, np.ndarray]]:
    """Non-overlapping windows of n steps; the remainder shorter than n is dropped."""
    return [(s, x[s : s + n]) for s in range(0, len(x) - n + 1, n)]


@lru_cache(maxsize=1)
def _segments() -> dict[str, list[str]]:
    """patient -> sorted segment names present on disk."""
    out: dict[str, list[str]] = {}
    for h in sorted(root().glob("*.hea")):
        out.setdefault(h.stem.split("-")[0], []).append(h.stem)
    return out


def subjects() -> list[str]:
    return sorted(_segments())


def load_segment(name: str, spec) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """-> [(lead, signal [T] at spec.fs in mV, label row)] for each lead of one segment."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sig, meta = wfdb.rdsamp(str(root() / name))
        comment = wfdb.rdheader(str(root() / name)).comments[0]
    quality, noise, events = parse_comment(comment)
    fs, target = int(meta["fs"]), int(spec.fs)
    g = gcd(target, fs)
    out = []
    for i, lead in enumerate(meta["sig_name"]):
        x = resample_poly(sig[:, i].astype(np.float64), target // g, fs // g)
        x = schema.clip_to_range("ecg", x).astype(np.float32)
        out.append((lead, x, label_row(quality, noise, lead, len(meta["sig_name"]), events)))
    return out


def samples(task: TaskConfig, subject: str) -> list[Sample]:
    spec = task.spec
    out: list[Sample] = []
    for name in _segments()[subject]:
        for lead, x, y in load_segment(name, spec):
            for start, w in windows(x, spec.steps):
                out.append(Sample(w.reshape(-1, 1), y, start / spec.fs, record=f"{name}:{lead}"))
    return out
