"""Wearanize+ OA PlugNPlay (Radboud; Sikder et al. 2025) -> E1. Empatica E4 wrist with PSG.

100 healthy young adults, one at-home night each, SOMNOscreen PSG scored by two experts.
Label: ManualScores1 (the release's stated ground truth), AASM 4 classes, 5-min bins.
Channels, all from the E4:
  rhr         median-IBI heart rate of BVP peaks (64 Hz, project PPG detector, hrv gating)
  activity    mean ENMO (g), movement_var variance of the acceleration norm (g^2)
  skin_temp   TEMP per minute with the e4common spike rule, then 5-min mean
  tod_sin     PSG start clock (SignalStartDateTime of the SOMNOscreen row, local time)
rmssd and sdnn stay NaN: BVP-derived values disagree with simultaneous PSG ECG (RMSSD
r = 0.46, bias +34 ms; SDNN bias +13 ms; docs/datasets/wearanize.md). resp_proxy is not
derived. E4 HR (its own algorithm) is not used for rhr: against PSG ECG its 5-min mean
has MAE 2.4 bpm (r = 0.57) versus 1.1 bpm (r = 0.90) for the BVP-peak HR.

Time base: PlugNPlay is synchronised and truncated, every array starts at the PSG
start. The per-channel SignalStartDateTime of the E4 is the untruncated device start and
is not used for alignment. Where the E4 had not started yet the Parquet is padded with
exact zeros; those zeros are missing values (all-zero accelerometer triplets, TEMP == 0,
HR == 0, BVP zero runs >= 1 s) and become NaN. Bins are placed by sample index from the
common start, so a shorter E4 array leaves the missing tail NaN instead of shifting.

Nights without an E4 yield no samples. PSG score tracks are read from ``score_*`` arrays
of the night file, else from the ``<night>.scores.npz`` sidecar written by
``wearanize_scores`` (extractor version 1 kept only the Zmax row's tracks, not ManualScores).
"""

from __future__ import annotations

import json
import re
from datetime import datetime

import numpy as np

from .. import binning, schema
from ..config import TaskConfig
from ..paths import DATA
from ..signal import hrv, ppg
from ..windows import Sample
from . import e4common
from .sleepcommon import EPOCH_S, bin_labels, long_enough, night_windows
from .wearanize_scores import PSG_TRACKS, sidecar

NAME = "wearanize"
LABEL_TRACK = "ManualScores1"
SECOND_TRACK = "ManualScores2"
# Channel docs (github.com/Niloy333/Wearanize_plus): AASM codes -1 artifact, 0 W, 1 N1, 2 N2, 3 N3, 4 REM.
SCORE_MAP = {0: 0, 1: 1, 2: 1, 3: 2, 4: 3}
E4_ACC_COUNTS_PER_G = 64.0  # Empatica E4 +-2 g in int8 counts (same divisor as wesad_wrist)
ACC_FS = 32.0
BVP_FS = 64.0
TEMP_FS = 4.0
BVP_ZERO_RUN_S = 1.0  # a flat-zero BVP run this long is padding or dropout, not signal
MIN_BEATS = 10  # per 5-min bin, as in hmc
ACC_MIN_FRAC = 0.5  # share of a bin's accelerometer samples needed (as sleepaccel's 150 of 300 s)
PSG_DEVICE = "SomnoScreen Plus"
E4_DEVICE = "Empatica E4"
NIGHT_RE = re.compile(r"^(Sub\d+)s(\d+)$")


def root():
    return DATA / "wearanize"


def _nights() -> list[str]:
    return sorted(p.stem for p in root().glob("Sub*.json") if NIGHT_RE.match(p.stem))


def subject_of(night: str) -> str:
    m = NIGHT_RE.match(night)
    if not m:
        raise ValueError(f"unexpected night id {night!r}")
    return m.group(1)


def _meta(night: str) -> dict:
    return json.loads((root() / f"{night}.json").read_text())


def has_e4(night: str) -> bool:
    return bool(_meta(night)["has_e4"])


def subjects() -> list[str]:
    """Participants with at least one night that has an E4 recording."""
    return sorted({subject_of(n) for n in _nights() if has_e4(n)})


def psg_start_hour(meta: dict) -> float:
    """Clock hour of the PSG start (local wall-clock time, assumed Europe/Amsterdam), or NaN."""
    stamps = (meta["devices"].get(PSG_DEVICE) or {}).get("SignalStartDateTime", {})
    for text in stamps.values():
        try:
            t = datetime.strptime(text, "%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError):
            continue
        return t.hour + t.minute / 60 + t.second / 3600
    return float("nan")


def read_scores(night: str, z, track: str = LABEL_TRACK) -> np.ndarray:
    key = f"score_{track}"
    if key in z.files:
        return np.asarray(z[key])
    side = sidecar(night)
    if side.exists():
        with np.load(side) as s:
            if track in s.files:
                return np.asarray(s[track])
    raise FileNotFoundError(f"{night}: no {track}; run python -m mtmk.adapters.wearanize_scores --only {night}")


def epoch_classes(scores: np.ndarray) -> np.ndarray:
    return np.array([SCORE_MAP.get(int(v), -1) for v in scores], dtype=np.int64)


def _zero_runs(x: np.ndarray, min_len: int) -> np.ndarray:
    """True inside runs of at least ``min_len`` consecutive exact zeros."""
    z = np.concatenate(([0], (x == 0).astype(np.int8), [0]))
    d = np.diff(z)
    out = np.zeros(len(x), dtype=bool)
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if e - s >= min_len:
            out[s:e] = True
    return out


def clean_acc(raw: np.ndarray) -> np.ndarray:
    """[n, 3] E4 counts -> g, all-zero triplets (padding or dropout) -> NaN."""
    a = np.asarray(raw, dtype=np.float64) / E4_ACC_COUNTS_PER_G
    a[~a.any(axis=1)] = np.nan
    return a


def clean_bvp(raw: np.ndarray) -> np.ndarray:
    x = np.asarray(raw, dtype=np.float64).copy()
    x[_zero_runs(x, int(BVP_ZERO_RUN_S * BVP_FS))] = np.nan
    return x


def clean_temp(raw: np.ndarray) -> np.ndarray:
    x = np.asarray(raw, dtype=np.float64).copy()
    x[x == 0] = np.nan
    return x


def temp_bins(temp: np.ndarray, step: float, nb: int) -> np.ndarray:
    """Per-minute mean, +-0.5 degC/min jumps dropped (e4common rule), then 5-min mean."""
    n_min = int(np.ceil(nb * step / 60.0))
    _, tmp = e4common.minute_series(np.full((1, 3), np.nan), ACC_FS, temp, TEMP_FS, n_min)
    minute_t = np.arange(n_min) * 60.0
    return binning.mean(minute_t, tmp, 0.0, step, nb, min_count=e4common.MIN_MINUTES_PER_BIN)


def night_series(task: TaskConfig, acc_g, bvp, temp, start_hour: float, nb: int) -> np.ndarray:
    spec = task.spec
    step = spec.step_s
    sl = spec.slots
    series = schema.blank(spec, nb)
    ok = np.isfinite(acc_g).all(axis=1)
    if ok.any():
        binning.check_g(acc_g[ok], schema.acc_g_bounds(), "wearanize e4 acc")
    t_acc = np.arange(len(acc_g)) / ACC_FS
    min_n = int(ACC_MIN_FRAC * step * ACC_FS)
    norm = np.linalg.norm(acc_g, axis=1)  # NaN where the triplet is missing
    enmo = np.maximum(norm - 1.0, 0.0)
    series[:, sl.index("activity")] = schema.clip_to_range(
        "activity", binning.mean(t_acc, enmo, 0.0, step, nb, min_count=min_n)
    )
    series[:, sl.index("movement_var")] = schema.clip_to_range(
        "movement_var", binning.var(t_acc, norm, 0.0, step, nb, min_count=min_n)
    )
    series[:, sl.index("skin_temp")] = temp_bins(temp, step, nb)
    stats = hrv.window_stats(hrv.from_peaks(ppg.detect_peaks(bvp, BVP_FS), BVP_FS), np.arange(nb + 1) * step, MIN_BEATS)
    series[:, sl.index("rhr")] = schema.clip_to_range("rhr", stats[:, 0])
    if np.isfinite(start_hour):
        series[:, sl.index("tod_sin")], _ = binning.clock_features(start_hour + (np.arange(nb) + 0.5) * step / 3600.0)
    return series


def night_samples(task: TaskConfig, night: str) -> list[Sample]:
    meta = _meta(night)
    if not meta["has_e4"]:
        return []
    with np.load(root() / f"{night}.npz") as z:
        scores = read_scores(night, z)
        codes = epoch_classes(scores)
        if not long_enough(codes):
            return []
        acc = clean_acc(np.stack([z["e4_ACCX"], z["e4_ACCY"], z["e4_ACCZ"]], axis=1))
        bvp = clean_bvp(z["e4_BVP"])
        temp = clean_temp(z["e4_TEMP"])
    step = task.spec.step_s
    nb = int(np.ceil(len(scores) * EPOCH_S / step))
    series = night_series(task, acc, bvp, temp, psg_start_hour(meta), nb)
    labels = bin_labels(np.arange(len(scores)) * EPOCH_S, codes, step, nb)
    return night_windows(task, series, labels, record=night)


def samples(task: TaskConfig, subject: str) -> list[Sample]:
    out: list[Sample] = []
    for night in _nights():
        if subject_of(night) == subject:
            out.extend(night_samples(task, night))
    return out


__all__ = ["NAME", "PSG_TRACKS", "samples", "subjects"]
