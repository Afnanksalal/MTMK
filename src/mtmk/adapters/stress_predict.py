"""Stress-Predict (Iqbal et al. 2022, Sensors 22(21):8135) -> E2, stress vs baseline.

35 volunteers wore an Empatica E4 for about 55 minutes while following one protocol
(Time_logs.xlsx, columns in order): consent, baseline/questionnaire, Stroop colour-word
test, relax, interview, relax, hyperventilation, relax, questionnaire, relax/baseline.
Labels (decisions D-SP1..D-SP4 in docs/datasets/stress-predict.md):

* stress (1): Stroop, interview and hyperventilation. These are the three stress-inducing
  tasks named in the dataset README, and the same kind of lab task that wesad (TSST) and
  wearable-stress (Stroop, TMCT, opinions, subtraction) label as stress.
* non-stress (0): the baseline and the three relax periods and the final relax/baseline,
  as wearable-stress counts baseline and rests as non-stress and WESAD counts baseline.
* ignored (-1): consent, the questionnaire between relax periods (a self-report task, not
  a rest) and any gap between a logged baseline end and the next task start.

Task boundaries come from the device button-press tags (tags_Sxx.csv, second resolution)
when a tag lies within ``TAG_TOLERANCE_S`` of the logged boundary and keeps the order;
otherwise from the minute-resolution Time_logs.xlsx. The authors' per-second labels in
Processed_data follow the same tags and are used only as a test cross-check, not as input.
The log is in Irish local time (UTC in the study period, 7 Feb to 9 Mar 2022) and uses a
12-hour clock for afternoon sessions without an AM/PM mark.
"""

from __future__ import annotations

import datetime as dt
import functools
import logging
from zoneinfo import ZoneInfo

import numpy as np

from .. import binning, schema
from ..config import TaskConfig
from ..io import e4
from ..paths import DATA
from ..windows import Sample
from .e4common import windows

log = logging.getLogger(__name__)
NAME = "stress-predict"
ACC_KEY = "wearable_stress_wrist"  # same E4, raw counts of 1/64 g (info.txt in every subject folder)
LOG_TZ = ZoneInfo("Europe/Dublin")  # Time_logs.xlsx: "Irish standard time"
PM_BELOW_HOUR = 8  # sessions ran 09:00 to 16:30; clock hours below 8 are afternoon (12 h clock)
TAG_TOLERANCE_S = 240.0  # logged minute marks drift up to ~100 s from the button press; tags further out are noise
MIN_LABEL_SECONDS = 30  # minute label: >= 30 s of one class, as in wearable_stress

# Time_logs.xlsx layout: col 0 participant, cols 4..23 ten (start, end) pairs, col 25 session date.
LOG_ID_COL, LOG_FIRST_PAIR_COL, LOG_DATE_COL = 0, 4, 25
SEGMENTS = (
    "consent",
    "baseline",
    "stroop",
    "relax1",
    "interview",
    "relax2",
    "hyperventilation",
    "relax3",
    "questionnaire",
    "relax4",
)
STRESS_TASKS = ("stroop", "interview", "hyperventilation")
REST_SEGMENTS = ("baseline", "relax1", "relax2", "relax3", "relax4")
# Boundaries that have a button-press tag, in protocol order: (segment, 0 = start / 1 = end).
TAGGED = (
    ("stroop", 0),
    ("stroop", 1),
    ("interview", 0),
    ("interview", 1),
    ("hyperventilation", 0),
    ("hyperventilation", 1),
    ("questionnaire", 0),
)
# A rest segment starts/ends where the neighbouring task does, so no gap opens between a
# refined task boundary and the rest period around it.
REST_FROM_TASKS = {
    "relax1": (("stroop", 1), ("interview", 0)),
    "relax2": (("interview", 1), ("hyperventilation", 0)),
    "relax3": (("hyperventilation", 1), ("questionnaire", 0)),
}


def root():
    return DATA / "stress-predict"


def subjects() -> list[str]:
    raw = root() / "Raw_data"
    return sorted((p.name for p in raw.iterdir() if p.is_dir() and p.name.startswith("S")), key=lambda s: int(s[1:]))


def to_epoch(day: dt.date, clock: dt.time) -> float:
    """Unix seconds of a logged wall-clock time (12 h clock, hours < 8 are afternoon)."""
    hour = clock.hour + 12 if clock.hour < PM_BELOW_HOUR else clock.hour
    local = dt.datetime(day.year, day.month, day.day, hour, clock.minute, clock.second, tzinfo=LOG_TZ)
    return local.timestamp()


def parse_log_row(row: tuple) -> tuple[str, dict[str, tuple[float, float]]]:
    """One Time_logs.xlsx row -> (participant, segment -> (start, end) unix seconds)."""
    day = row[LOG_DATE_COL]
    day = day.date() if isinstance(day, dt.datetime) else day
    seg = {}
    for i, name in enumerate(SEGMENTS):
        a, b = row[LOG_FIRST_PAIR_COL + 2 * i], row[LOG_FIRST_PAIR_COL + 2 * i + 1]
        if isinstance(a, dt.time) and isinstance(b, dt.time):
            seg[name] = (to_epoch(day, a), to_epoch(day, b))
    return str(row[LOG_ID_COL]), seg


@functools.lru_cache(maxsize=1)
def time_logs() -> dict[str, dict[str, tuple[float, float]]]:
    from openpyxl import load_workbook

    wb = load_workbook(root() / "Processed_data" / "Time_logs.xlsx", read_only=True, data_only=True)
    out = {}
    for row in wb.active.iter_rows(min_row=3, values_only=True):
        if row[LOG_ID_COL] and isinstance(row[LOG_DATE_COL], dt.datetime | dt.date):
            sid, seg = parse_log_row(row)
            out[sid] = seg
    return out


def refine_with_tags(logged: dict[str, tuple[float, float]], tags: np.ndarray) -> dict[str, tuple[float, float]]:
    """Replace logged task boundaries by the nearest unused, order-preserving button press."""
    seg = {k: list(v) for k, v in logged.items()}
    tags = np.sort(np.asarray(tags, dtype=np.float64))
    floor = -np.inf
    for name, side in TAGGED:
        if name not in seg:
            continue
        t0 = seg[name][side]
        ok = tags[(np.abs(tags - t0) <= TAG_TOLERANCE_S) & (tags > floor)]
        if len(ok):
            seg[name][side] = float(ok[np.abs(ok - t0).argmin()])
        floor = seg[name][side]
    for rest, ((a, ai), (b, bi)) in REST_FROM_TASKS.items():
        if rest in seg and a in seg and b in seg:
            seg[rest] = [seg[a][ai], seg[b][bi]]
    return {k: (v[0], v[1]) for k, v in seg.items()}


def second_labels(seg: dict[str, tuple[float, float]], start: float, duration_s: int) -> np.ndarray:
    """0 / 1 / -1 per second from the recording start; stress overrides rest on overlap."""
    sec = np.full(duration_s, -1, dtype=np.int64)
    for names, cls in ((REST_SEGMENTS, 0), (STRESS_TASKS, 1)):
        for name in names:
            if name not in seg:
                continue
            lo, hi = int(round(seg[name][0] - start)), int(round(seg[name][1] - start))
            lo, hi = max(lo, 0), min(hi, duration_s)
            if hi > lo:
                sec[lo:hi] = cls
    return sec


def minute_labels(sec: np.ndarray) -> np.ndarray:
    n_min = len(sec) // 60
    out = np.full(n_min, -1, dtype=np.int64)
    for m in range(n_min):
        s = sec[m * 60 : (m + 1) * 60]
        for cls in (0, 1):
            if np.sum(s == cls) >= MIN_LABEL_SECONDS:
                out[m] = cls
    return out


def labels_for(subject: str, start: float, duration_s: int) -> np.ndarray:
    """Per-second labels of one subject (used by samples() and the tests)."""
    logged = time_logs().get(subject)
    if logged is None:
        raise KeyError(f"{subject} is not in Time_logs.xlsx")
    tags = e4.read_tags((root() / "Raw_data" / subject / f"tags_{subject}.csv").read_text())
    return second_labels(refine_with_tags(logged, tags), start, duration_s)


def samples(task: TaskConfig, subject: str) -> list[Sample]:
    base = root() / "Raw_data" / subject
    acc = e4.read_signal((base / "ACC.csv").read_text())
    temp = e4.read_signal((base / "TEMP.csv").read_text())
    ibi_start, ibi_t, ibi = e4.read_ibi((base / "IBI.csv").read_text())
    g = acc.data / schema.acc_divisor(ACC_KEY)
    binning.check_g(g, schema.acc_g_bounds(), f"stress-predict {subject}")
    duration_s = int(len(g) / acc.fs)
    ibi_t = ibi_t + (ibi_start - acc.start)
    keep = (ibi_t >= 0) & (ibi_t < duration_s)
    labels = minute_labels(labels_for(subject, acc.start, duration_s))
    return windows(task, g, acc.fs, temp.data[:, 0], temp.fs, ibi_t[keep], ibi[keep], labels, record=subject)
