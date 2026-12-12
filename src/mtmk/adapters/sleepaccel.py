"""SleepAccel (Walch et al. 2019) -> E1. Apple Watch heart rate and acceleration with PSG.

Channels: rhr (mean HR per 5-min bin, >= 10 samples), activity (mean ENMO, g),
movement_var (variance of the acceleration norm, g^2). rmssd and sdnn need beat-to-beat
intervals the watch export does not hold; skin_temp and resp_proxy are not recorded;
tod_sin stays NaN because timestamps are seconds from PSG start with no clock time.
PSG codes: 0 wake, 1-2 light, 3-4 deep, 5 REM, -1 unscored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import binning, schema
from ..config import TaskConfig
from ..paths import DATA
from ..windows import Sample
from .sleepcommon import bin_labels, long_enough, night_windows

NAME = "sleepaccel"
PSG_MAP = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3}
ACC_MIN_PER_BIN = 7500  # 50 Hz x 150 s


def root():
    return DATA / "sleepaccel"


def subjects() -> list[str]:
    return sorted(p.name.split("_")[0] for p in (root() / "labels").glob("*_labeled_sleep.txt"))


def samples(task: TaskConfig, subject: str) -> list[Sample]:
    b = root()
    lab = pd.read_csv(b / "labels" / f"{subject}_labeled_sleep.txt", sep=" ", header=None, names=["t", "l"])
    hr = pd.read_csv(b / "heart_rate" / f"{subject}_heartrate.txt", header=None, names=["t", "hr"])
    acc = pd.read_csv(b / "motion" / f"{subject}_acceleration.txt", sep=" ", header=None, names=["t", "x", "y", "z"])
    codes = np.array([PSG_MAP.get(int(v), -1) for v in lab.l], dtype=np.int64)
    if not long_enough(codes):
        return []
    spec = task.spec
    step = spec.step_s
    nb = int(np.ceil((float(lab.t.max()) + 30.0) / step))
    hr = hr[(hr.t >= 0) & (hr.hr >= 30) & (hr.hr <= 220)]
    acc = acc[acc.t >= 0]
    a = acc[["x", "y", "z"]].to_numpy(dtype=np.float64)
    binning.check_g(a, schema.acc_g_bounds(), f"sleepaccel {subject}")
    norm = np.linalg.norm(a, axis=1)
    series = schema.blank(spec, nb)
    sl = spec.slots
    series[:, sl.index("rhr")] = schema.clip_to_range("rhr", binning.mean(hr.t, hr.hr, 0.0, step, nb, min_count=10))
    series[:, sl.index("activity")] = schema.clip_to_range(
        "activity", binning.mean(acc.t, np.maximum(norm - 1.0, 0.0), 0.0, step, nb, min_count=ACC_MIN_PER_BIN)
    )
    series[:, sl.index("movement_var")] = schema.clip_to_range(
        "movement_var", binning.var(acc.t, norm, 0.0, step, nb, min_count=ACC_MIN_PER_BIN)
    )
    labels = bin_labels(lab.t.to_numpy(float), codes, step, nb)
    return night_windows(task, series, labels, record=subject)
