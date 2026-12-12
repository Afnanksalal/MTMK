"""NHANES 2011-12 (G) and 2013-14 (H) wrist accelerometry -> E3 and E4.

PAXHR hourly summaries (CDC codebook in docs/codebooks): activity = PAXMTSH / PAXVMH
(MIMS per valid minute; hours with no valid minute are NaN); sleep_duration =
PAXSWMH / 60 (CDC algorithm sleep-wear hours in the hour, unit 'algo_hours', not PSG);
circadian from the clock time PAXFTIME + PAXSSNHP / (80 Hz * 3600). rmssd, rhr and
skin_temp are not measured.

E3: daily score = sum(PAXMTSH) / sum(PAXVMH) over a day with >= 600 valid minutes; up to
30 days right-aligned, the rest NaN; >= 3 valid days. Label: HbA1c (GHB, LBXGH) >= 5.7
percent, adults (>= 18 y). A population-level label, not a diagnosis.
E4: the first 168 hourly rows are the input; the target is the mean of the next 24 rows
per measured channel (activity, sleep_duration); circadian is an input only.
Subject id = cycle letter + SEQN.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from .. import binning, schema
from ..config import TaskConfig
from ..paths import DATA
from ..windows import Sample

NAME = "nhanes"
CYCLES = ("G", "H")
MIN_DAY_MIN = 600
MIN_DAYS = 3
HBA1C_CUT = 5.7
SAMPLE_HZ = 80
SAS_ZERO = 1e-30


def _xpt(path):
    return pd.read_sas(path, format="xport", encoding="latin1")


@lru_cache(maxsize=2)
def _hourly(cycle: str) -> pd.DataFrame:
    px = _xpt(DATA / "nhanes" / f"PAXHR_{cycle}.XPT")
    hd = _xpt(DATA / "nhanes" / f"PAXHD_{cycle}.XPT")[["SEQN", "PAXFTIME"]]
    px = px.merge(hd, on="SEQN", how="left")
    for c in ("PAXMTSH", "PAXVMH", "PAXSWMH", "PAXSSNHP"):
        px[c] = px[c].astype(float)
        px.loc[px[c].abs() < SAS_ZERO, c] = 0.0
    start = pd.to_timedelta(px["PAXFTIME"].astype(str)).dt.total_seconds() / 3600.0
    px["clock_h"] = (start + px["PAXSSNHP"] / (SAMPLE_HZ * 3600.0)) % 24.0
    px["SEQN"] = px["SEQN"].astype(int)
    return px.sort_values(["SEQN", "PAXSSNHP"]).reset_index(drop=True)


@lru_cache(maxsize=2)
def _labels(cycle: str) -> dict[int, float]:
    demo = _xpt(DATA / "nhanes" / f"DEMO_{cycle}.XPT")[["SEQN", "RIDAGEYR"]]
    ghb = _xpt(DATA / "nhanes-labs" / f"GHB_{cycle}.XPT")[["SEQN", "LBXGH"]]
    d = demo.merge(ghb, on="SEQN")
    d = d[(d.RIDAGEYR >= 18) & d.LBXGH.notna()]
    return {int(s): float(v) for s, v in zip(d.SEQN, d.LBXGH, strict=True)}


@lru_cache(maxsize=2)
def _groups(cycle: str) -> dict[int, pd.DataFrame]:
    px = _hourly(cycle)
    keep = set(_labels(cycle))
    return {int(k): g for k, g in px[px.SEQN.isin(keep)].groupby("SEQN", sort=True)}


def subjects() -> list[str]:
    out = []
    for c in CYCLES:
        out.extend(f"{c}{s}" for s in sorted(_groups(c)))
    return out


def _activity(g: pd.DataFrame) -> np.ndarray:
    vm = g.PAXVMH.to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.where(vm > 0, g.PAXMTSH.to_numpy() / vm, np.nan)
    return schema.clip_to_range("activity", a, unit="mims_per_min")


def _e3(task: TaskConfig, g: pd.DataFrame, hba1c: float) -> list[Sample]:
    spec = task.spec
    days = []
    for _, gd in g.groupby("PAXDAYH", sort=True):
        vm = gd.PAXVMH.sum()
        days.append(gd.PAXMTSH.sum() / vm if vm >= MIN_DAY_MIN else np.nan)
    days = days[-spec.steps :]
    x = schema.blank(spec)
    x[spec.steps - len(days) :, 0] = schema.clip_to_range("daily_trend_score", days)
    if np.isfinite(x).sum() < MIN_DAYS:
        return []
    return [Sample(x, np.int64(hba1c >= HBA1C_CUT), 0.0)]


def _e4(task: TaskConfig, g: pd.DataFrame) -> list[Sample]:
    spec = task.spec
    T = spec.steps
    if len(g) < T + 24:
        return []
    sl = spec.slots
    full = schema.blank(spec, T + 24)
    act = _activity(g)[: T + 24]
    vm = g.PAXVMH.to_numpy()[: T + 24]
    slp = np.where(vm > 0, g.PAXSWMH.to_numpy()[: T + 24] / 60.0, np.nan)
    _, circ = binning.clock_features(g.clock_h.to_numpy()[: T + 24])
    full[:, sl.index("activity")] = act
    full[:, sl.index("sleep_duration")] = schema.clip_to_range("sleep_duration", slp, unit="algo_hours")
    full[:, sl.index("circadian")] = circ
    x, nxt = full[:T], full[T:]
    y = np.full(spec.n_channels, np.nan, dtype=np.float32)
    for name in ("activity", "sleep_duration"):
        j = sl.index(name)
        if np.isfinite(nxt[:, j]).sum() >= 12:
            y[j] = np.nanmean(nxt[:, j])
    ja = sl.index("activity")
    if np.isfinite(x[:, ja]).mean() < 0.5 or not np.isfinite(y[ja]):
        return []
    return [Sample(x, y, 0.0)]


def samples(task: TaskConfig, subject: str) -> list[Sample]:
    cycle, seqn = subject[0], int(subject[1:])
    g = _groups(cycle)[seqn]
    if task.input == "E3":
        return _e3(task, g, _labels(cycle)[seqn])
    if task.input == "E4":
        return _e4(task, g)
    raise ValueError(f"nhanes has no adapter for input {task.input}")


def subject_label(task: TaskConfig, subject: str) -> int | None:
    """Subject-level label for stratified folds (E3 only)."""
    if task.input != "E3":
        return None
    cycle, seqn = subject[0], int(subject[1:])
    return int(_labels(cycle)[seqn] >= HBA1C_CUT)
