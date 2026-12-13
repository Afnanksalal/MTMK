"""BIDSleep (Song et al. 2025, PhysioNet 1.0.1) -> E1. Apple Watch Series 6 with a Dreem 2 EEG headband.

Layout: ``BidslabXX/<night>/{motion.csv, hr.csv, labels.mat}``. The subject is the person
(``BidslabXX``); the record of a window is ``"<subject>/<night>"``.

Channels: rhr (mean instantaneous HR per 5-min bin), activity (mean ENMO, g), movement_var
(variance of the acceleration norm, g^2), tod_sin (from the absolute clock). rmssd and sdnn
need beat-to-beat intervals that the watch export does not hold; skin_temp and resp_proxy are
not recorded. All five stay NaN.

Labels: ``expert_label`` holds one code per 30 s epoch, starting at ``recStart`` (a naive
America/New_York wall-clock string). The dataset README describes it as the Dreem headband's
automated scoring "manually reviewed and corrected by a sleep expert"; ``dreem_label`` is the
uncorrected automated scoring and is not used. The reference is EEG-headband scoring, not
polysomnography. Codes per the README: 0 wake, 1 N1, 2 N2, 3 N3, 4 REM, 5 unknown; 1 and 2 map
to light, 3 to deep, 4 to REM, and 5 is masked out.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.io import loadmat

from .. import binning, schema
from ..config import TaskConfig
from ..paths import DATA
from ..windows import Sample
from .sleepcommon import EPOCH_S, bin_labels, long_enough, night_windows

NAME = "bidsleep"
TZ = ZoneInfo("America/New_York")  # recStart is local time of the study site (UMass Amherst)
SUBJECT_PREFIX = "Bidslab"
FILES = ("motion.csv", "hr.csv", "labels.mat")
LABEL_KEY = "expert_label"  # README: expert-corrected; "dreem_label" is the raw automated scoring
START_KEY = "recStart"
START_FORMAT = "%Y-%m-%d %H:%M:%S"
# README codes -> 0 wake, 1 light (N1, N2), 2 deep (N3), 3 REM. Code 5 (unscored) and anything else -> -1.
STAGE_MAP = {0: 0, 1: 1, 2: 1, 3: 2, 4: 3}
HR_MIN_PER_BIN = 10  # Watch HR arrives about every 5 s (~60 per 5 min); 10 is a sixth of that, as in sleepaccel
ACC_FS = 50.0  # Hz, Apple Watch CMMotionManager rate used by the BIDSleep app
ACC_MIN_PER_BIN = int(ACC_FS * 150)  # half of a full 5-min bin, as in sleepaccel
HR_VALID = (30.0, 220.0)  # bpm; implausible watch readings are dropped before binning


def root():
    return DATA / "bidsleep"


def _night_key(name: str) -> tuple[int, str]:
    return (int(name), name) if name.isdigit() else (10**9, name)


def nights(subject: str) -> list[str]:
    """Night folders of a subject that hold all three files, in recording order."""
    d = root() / subject
    return sorted((p.name for p in d.iterdir() if all((p / f).exists() for f in FILES)), key=_night_key)


def subjects() -> list[str]:
    return sorted(p.name for p in root().glob(f"{SUBJECT_PREFIX}*") if p.is_dir() and nights(p.name))


def read_labels(path) -> tuple[float, np.ndarray]:
    """(unix time of epoch 0, stage codes per 30 s epoch with -1 for unscored)."""
    m = loadmat(str(path))
    start = datetime.strptime(str(np.squeeze(m[START_KEY])), START_FORMAT).replace(tzinfo=TZ)
    raw = np.atleast_1d(np.squeeze(m[LABEL_KEY])).astype(np.int64)
    codes = np.array([STAGE_MAP.get(int(v), -1) for v in raw], dtype=np.int64)
    return start.timestamp(), codes


def clock_hours(unix_s: np.ndarray) -> np.ndarray:
    """Local (America/New_York) hour of day, daylight saving time included."""
    out = np.empty(len(unix_s))
    for i, t in enumerate(unix_s):
        d = datetime.fromtimestamp(float(t), TZ)
        out[i] = d.hour + d.minute / 60 + d.second / 3600
    return out


def _night_series(task: TaskConfig, night_dir, t0: float, nb: int) -> np.ndarray:
    spec = task.spec
    step = spec.step_s
    hr = pd.read_csv(night_dir / "hr.csv", header=None, names=["t", "hr"], dtype=np.float64)
    hr = hr[(hr.hr >= HR_VALID[0]) & (hr.hr <= HR_VALID[1])]
    acc = pd.read_csv(night_dir / "motion.csv", dtype=np.float64)
    a = acc[["x", "y", "z"]].to_numpy()
    binning.check_g(a, schema.acc_g_bounds(), f"bidsleep {night_dir}")
    norm = np.linalg.norm(a, axis=1)
    series = schema.blank(spec, nb)
    sl = spec.slots
    series[:, sl.index("rhr")] = schema.clip_to_range(
        "rhr", binning.mean(hr.t, hr.hr, t0, step, nb, min_count=HR_MIN_PER_BIN)
    )
    series[:, sl.index("activity")] = schema.clip_to_range(
        "activity", binning.mean(acc.Timestamp, np.maximum(norm - 1.0, 0.0), t0, step, nb, min_count=ACC_MIN_PER_BIN)
    )
    series[:, sl.index("movement_var")] = schema.clip_to_range(
        "movement_var", binning.var(acc.Timestamp, norm, t0, step, nb, min_count=ACC_MIN_PER_BIN)
    )
    tod, _ = binning.clock_features(clock_hours(t0 + (np.arange(nb) + 0.5) * step))
    series[:, sl.index("tod_sin")] = tod
    return series


def night_samples(task: TaskConfig, subject: str, night: str) -> list[Sample]:
    d = root() / subject / night
    t0, codes = read_labels(d / "labels.mat")
    if not long_enough(codes):
        return []
    step = task.spec.step_s
    nb = int(np.ceil(len(codes) * EPOCH_S / step))
    series = _night_series(task, d, t0, nb)
    labels = bin_labels(np.arange(len(codes)) * EPOCH_S, codes, step, nb)
    return night_windows(task, series, labels, record=f"{subject}/{night}")


def samples(task: TaskConfig, subject: str) -> list[Sample]:
    out: list[Sample] = []
    for n in nights(subject):
        out.extend(night_samples(task, subject, n))
    return out


def night_report(task: TaskConfig, subject: str, night: str) -> dict:
    """Coverage numbers for one night (used by the data card and the tests)."""
    d = root() / subject / night
    t0, codes = read_labels(d / "labels.mat")
    step = task.spec.step_s
    nb = int(np.ceil(len(codes) * EPOCH_S / step))
    series = _night_series(task, d, t0, nb)
    labels = bin_labels(np.arange(len(codes)) * EPOCH_S, codes, step, nb)
    sl = task.spec.slots
    lab = labels >= 0
    cover = {s: float(np.isfinite(series[:, sl.index(s)]).mean()) for s in ("rhr", "activity", "movement_var")}
    cover_labeled = {
        s: float(np.isfinite(series[lab, sl.index(s)]).mean()) if lab.any() else float("nan")
        for s in ("rhr", "activity", "movement_var")
    }
    gap = ~np.isfinite(series[:, sl.index("rhr")]) & ~np.isfinite(series[:, sl.index("activity")])
    return {
        "epochs": len(codes),
        "scored_epochs": int((codes >= 0).sum()),
        "scored_hours": float((codes >= 0).sum() * EPOCH_S / 3600.0),
        "bins": nb,
        "labeled_bins": int(lab.sum()),
        "class_bins": np.bincount(labels[lab], minlength=4).tolist(),
        "coverage": cover,
        "coverage_labeled_bins": cover_labeled,
        "both_missing_bins": int(gap.sum()),
        "long_enough": bool(long_enough(codes)),
        "windows": len(night_windows(task, series, labels, record="")) if long_enough(codes) else 0,
    }
