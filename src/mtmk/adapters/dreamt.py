"""DREAMT 2.2.0 (Wang et al., PhysioNet) -> E1. Empatica E4 wrist signals with PSG stages.

Only ``data_64Hz/S0xx_whole_df.csv`` is used: every E4 stream on one 64 Hz grid
(TIMESTAMP is seconds from the start of the recording, shifted to 0, so there is no
clock time and ``tod_sin`` stays NaN). Per the dataset's Metadata.txt, ACC is in 1/64 g
(32 Hz, held on the 64 Hz grid), TEMP is in degC (4 Hz, held), and IBI and HR are held
values. The PPG-derived IBI is held until the next beat arrives, so beats are recovered
from the value changes (see ``beats_from_held_ibi``). The file stores IBI in seconds
although Metadata.txt says ms; ``ibi_to_seconds`` checks the unit instead of trusting it.

Channels: rhr, rmssd, sdnn from the recovered IBIs (hrv.from_ibi, >= 10 beats per bin),
activity (mean ENMO, g, over 1-min means as in e4common), movement_var (variance of the
acceleration norm, g^2), skin_temp (1-min means with the e4common spike rule).
resp_proxy stays NaN: the repository has no validated PPG-derived respiration estimator
and the wrist signal here is motion-contaminated.

Labels: Sleep_Stage is on 30 s PSG epochs whose grid starts where the leading 'P'
(preparation, before PSG recording) ends. 'P' and 'Missing' map to -1 (unscored); N1, N2
-> light, N3 -> deep, R -> REM. The cohort was referred for sleep studies and is
enriched for obstructive sleep apnoea, a distribution shift against SleepAccel and HMC.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import binning, schema
from ..config import TaskConfig
from ..paths import DATA
from ..signal import hrv
from ..windows import Sample
from .e4common import BIN_MIN, MIN_MINUTES_PER_BIN, minute_series
from .sleepcommon import EPOCH_S, bin_labels, long_enough, night_windows, stage_code

NAME = "dreamt"
FS = 64  # Hz, uniform grid of data_64Hz (Metadata.txt)
ACC_DIVISOR = 64.0  # E4 ACC counts per g (Metadata.txt: unit 1/64 g)
GRID_TOL_S = 1e-3  # allowed deviation of a TIMESTAMP step from 1/FS
PREP_LABEL = "P"  # preparation stage, before the PSG starts
MAX_EQUAL_RUN = 3  # beats with the same 1/64 s quantised IBI that one held run may hold
RUN_TOL = 0.2  # of one IBI: tolerance when counting beats in a held run
MIN_BEATS = 10  # valid IBIs per 5-min bin for HRV
ACC_MIN_FRAC = 0.5  # of the bin's accelerometer samples for movement_var
COLUMNS = ["TIMESTAMP", "IBI", "TEMP", "ACC_X", "ACC_Y", "ACC_Z", "Sleep_Stage"]
DTYPES = {
    "TIMESTAMP": "float64",
    "IBI": "float32",
    "TEMP": "float32",
    "ACC_X": "float32",
    "ACC_Y": "float32",
    "ACC_Z": "float32",
    "Sleep_Stage": "category",
}


def root():
    return DATA / "dreamt" / "data_64Hz"


def subjects() -> list[str]:
    return sorted(p.name.split("_")[0] for p in root().glob("S[0-9][0-9][0-9]_whole_df.csv"))


def read_frame(subject: str) -> pd.DataFrame:
    return pd.read_csv(root() / f"{subject}_whole_df.csv", usecols=COLUMNS, dtype=DTYPES)


def ibi_to_seconds(ibi: np.ndarray) -> np.ndarray:
    """Held IBI values in seconds. Accepts seconds or ms and rejects anything else."""
    x = np.asarray(ibi, dtype=np.float64)
    if not np.isfinite(x).any():
        return x
    med = float(np.nanmedian(x))
    if hrv.IBI_MIN_S <= med <= hrv.IBI_MAX_S:
        return x
    if hrv.IBI_MIN_S * 1000 <= med <= hrv.IBI_MAX_S * 1000:
        return x / 1000.0
    raise ValueError(f"dreamt: median IBI {med:g} is neither seconds nor milliseconds")


def beats_from_held_ibi(t: np.ndarray, held: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(beat time, IBI) in s from an IBI series held on a regular grid.

    A new value marks a beat that closes an interval of that length. A held run [a, b)
    of value v followed by a run of value w holds k beats when b - a = (k - 1) v + w,
    i.e. when successive intervals quantised to 1/64 s came out equal; k <= MAX_EQUAL_RUN
    and the fit must be within RUN_TOL of an interval. Any other run is a recording gap
    (the E4 withholds IBIs during motion): only its first beat is kept, so the cleaning
    rules in ``hrv`` see a non-adjacent next beat. Nothing is interpolated.
    """
    t = np.asarray(t, dtype=np.float64)
    x = np.asarray(held, dtype=np.float64)
    if len(x) == 0:
        return np.zeros(0), np.zeros(0)
    change = np.r_[True, x[1:] != x[:-1]]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], len(x)]
    val = x[starts]
    keep = np.isfinite(val)
    t0 = t[starts]
    # run length in s; the last run ends one sample after the last timestamp
    t_end = np.r_[t[ends[:-1]], t[-1] + (t[-1] - t[-2] if len(t) > 1 else 0.0)]
    length = t_end - t0
    nxt = np.r_[val[1:], np.nan]
    with np.errstate(invalid="ignore", divide="ignore"):
        m = (length - nxt) / val
    n_extra = np.rint(np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0))
    fits = np.isfinite(m) & (n_extra >= 1) & (n_extra <= MAX_EQUAL_RUN - 1) & (np.abs(m - n_extra) <= RUN_TOL)
    reps = np.where(fits & keep, n_extra.astype(np.int64) + 1, 1)
    reps = np.where(keep, reps, 0)
    idx = np.repeat(np.arange(len(starts)), reps)
    within = np.arange(len(idx)) - np.repeat(np.cumsum(reps) - reps, reps)
    return t0[idx] + within * val[idx], val[idx]


def epoch_labels(stage: pd.Series | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(epoch centre time s, 4-class code) on the PSG's 30 s grid.

    The grid starts where the leading preparation ('P') rows end; the label is read at
    the epoch centre. 'P', 'Missing' and unknown text give -1.
    """
    s = np.asarray(pd.Series(stage).astype(str).to_numpy())
    non_prep = np.flatnonzero(s != PREP_LABEL)
    if len(non_prep) == 0:
        return np.zeros(0), np.zeros(0, dtype=np.int64)
    first = int(non_prep[0])
    n_ep = int((len(s) - first) // (EPOCH_S * FS))
    centre = first + (np.arange(n_ep) * EPOCH_S + EPOCH_S / 2) * FS
    codes = np.array([stage_code(v) for v in s[np.rint(centre).astype(np.int64)]], dtype=np.int64)
    return first / FS + np.arange(n_ep) * EPOCH_S + EPOCH_S / 2, codes


def _five_min(minute: np.ndarray, nb: int) -> np.ndarray:
    """Mean of the finite 1-min values per 5-min bin, NaN below MIN_MINUTES_PER_BIN."""
    pad = np.full(nb * BIN_MIN, np.nan)
    n = min(len(minute), len(pad))
    pad[:n] = minute[:n]
    g = pad.reshape(nb, BIN_MIN)
    cnt = np.isfinite(g).sum(1)
    with np.errstate(invalid="ignore"):
        out = np.where(
            cnt >= MIN_MINUTES_PER_BIN, np.nansum(np.where(np.isfinite(g), g, 0.0), 1) / np.maximum(cnt, 1), np.nan
        )
    return out


def night(task: TaskConfig, df: pd.DataFrame, subject: str = "") -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(series [nb, C], bin labels [nb], 30 s epoch codes), or None without any epoch."""
    t = df["TIMESTAMP"].to_numpy(dtype=np.float64)
    if len(t) < 2 or np.abs(np.diff(t) - 1.0 / FS).max() > GRID_TOL_S:
        raise ValueError(f"dreamt {subject}: TIMESTAMP is not a regular {FS} Hz grid")
    ep_t, ep_l = epoch_labels(df["Sleep_Stage"])
    if len(ep_l) == 0:
        return None
    spec = task.spec
    step = spec.step_s
    sl = spec.slots
    nb = int(np.ceil(len(t) / FS / step))
    series = schema.blank(spec, nb)

    ibis_s = ibi_to_seconds(df["IBI"].to_numpy())
    bt, bi = beats_from_held_ibi(t, ibis_s)
    if len(bt):
        edges = np.arange(nb + 1) * step
        st = hrv.window_stats(hrv.from_ibi(bt, bi), edges, min_beats=MIN_BEATS)
        series[:, sl.index("rhr")] = schema.clip_to_range("rhr", st[:, 0])
        series[:, sl.index("rmssd")] = schema.clip_to_range("rmssd", st[:, 1])
        series[:, sl.index("sdnn")] = schema.clip_to_range("sdnn", st[:, 2])

    acc = df[["ACC_X", "ACC_Y", "ACC_Z"]].to_numpy(dtype=np.float64) / ACC_DIVISOR
    binning.check_g(acc, schema.acc_g_bounds(), f"dreamt {subject}")
    n_min = len(t) // (FS * 60)
    act_m, tmp_m = minute_series(acc, FS, df["TEMP"].to_numpy(dtype=np.float64), FS, n_min)
    series[:, sl.index("activity")] = schema.clip_to_range("activity", _five_min(act_m, nb))
    series[:, sl.index("skin_temp")] = schema.clip_to_range("skin_temp", _five_min(tmp_m, nb))
    norm = np.linalg.norm(acc, axis=1)
    series[:, sl.index("movement_var")] = schema.clip_to_range(
        "movement_var", binning.var(t, norm, 0.0, step, nb, min_count=int(ACC_MIN_FRAC * step * FS))
    )
    return series, bin_labels(ep_t, ep_l, step, nb), ep_l


def samples(task: TaskConfig, subject: str) -> list[Sample]:
    res = night(task, read_frame(subject), subject)
    if res is None or not long_enough(res[2]):
        return []
    series, labels, _ = res
    return night_windows(task, series, labels, record=subject)
