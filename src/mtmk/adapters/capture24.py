"""CAPTURE-24 (Chan et al. 2024) -> E2cap, free-living behaviour from a wrist Axivity AX3.

Labels: each free-text annotation maps to the Walmsley 2020 scheme through the shipped
annotation-label-dictionary.csv (sleep, sedentary, light, moderate-vigorous). Diary
sleep, not PSG. Channels: activity (mean ENMO per minute, g) and circadian (from the
local clock time). rmssd, rhr, skin_temp, spo2 are not recorded; sleep_duration is
left NaN because the sleep diary is the label.
"""

from __future__ import annotations

import csv
from functools import lru_cache

import numpy as np
import pandas as pd

from .. import binning, schema
from ..config import TaskConfig
from ..paths import DATA
from ..windows import Sample, minute_windows

NAME = "capture24"
FS = 100
SCHEME = "label:Walmsley2020"


def root():
    return DATA / "capture24"


def subjects() -> list[str]:
    return sorted(p.name.split(".")[0] for p in root().glob("P*.csv.gz"))


@lru_cache(maxsize=1)
def label_map() -> dict[str, str]:
    with open(root() / "annotation-label-dictionary.csv", newline="") as fh:
        return {r["annotation"]: r[SCHEME] for r in csv.DictReader(fh)}


def samples(task: TaskConfig, subject: str) -> list[Sample]:
    classes = list(task.classes)
    df = pd.read_csv(
        root() / f"{subject}.csv.gz",
        usecols=["time", "x", "y", "z", "annotation"],
        dtype={"x": np.float32, "y": np.float32, "z": np.float32, "annotation": "string"},
    )
    t = pd.to_datetime(df["time"], format="%Y-%m-%d %H:%M:%S.%f")
    t0 = t.iloc[0].floor("min")
    sec = (t - t0).dt.total_seconds().to_numpy()
    acc = df[["x", "y", "z"]].to_numpy(dtype=np.float64)
    binning.check_g(acc, schema.acc_g_bounds(), f"capture24 {subject}")
    n_min = int(sec[-1] // 60)
    enmo = binning.enmo(acc)
    act = schema.clip_to_range("activity", binning.mean(sec, enmo, 0.0, 60.0, n_min, min_count=FS * 30))
    lm = label_map()
    codes = (
        df["annotation"]
        .map(lambda a: classes.index(lm[a]) if isinstance(a, str) and lm.get(a) in classes else -1)
        .to_numpy(dtype=np.int64)
    )
    minute_lab = binning.majority_labels(sec, codes, 60.0, n_min, min_agree=FS * 30)
    clock_h = (t0.hour + t0.minute / 60.0) + (np.arange(n_min) + 0.5) / 60.0
    _, circ = binning.clock_features(clock_h)
    sl = task.spec.slots
    return minute_windows(
        task.spec.steps,
        task.spec.n_channels,
        minute_channels={sl.index("activity"): act, sl.index("circadian"): circ},
        bin_end_channels={},
        minute_labels=minute_lab,
        context_bins=int(task.window["context_bins"]),
        stride_min=int(task.window["stride_bins"]) * 5,
        record=subject,
    )
