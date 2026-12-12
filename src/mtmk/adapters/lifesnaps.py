"""LifeSnaps (Yfantidou et al. 2022, Zenodo 7229547, CC BY 4.0) Fitbit Sense -> E4.

71 participants wore a Fitbit Sense in daily life for about four months; all timestamps
are local wall-clock time (Zenodo description), so the clock hour is a real time of day.
Subject = participant (the anonymised ``id``).

E4 input: 168 hourly rows (7 days, midnight aligned), slots as in configs/schema.json:

* activity       steps per minute in the hour (``steps`` / 60, unit ``steps_per_min``).
                 Fitbit steps are not NHANES MIMS and not g. NaN when the hourly CSV has no
                 step value (no zero fill). Calories are never used: they are present for every
                 hour because they include the basal rate, so they do not tell worn from not worn.
* sleep_duration hours asleep inside the clock hour (unit ``fitbit_hours``, 0..1), from the
                 Fitbit sleep logs in the mongo export (stages: light + deep + rem minus the
                 short wake bouts; classic: ``asleep``). Defined only for hours the watch was
                 worn (a step or heart-rate value exists or a sleep log covers the hour); NaN
                 otherwise. Never a PSG label.
* rmssd          mean of the 5-minute Fitbit RMSSD values (ms) in the hour, from the mongo
                 ``Heart Rate Variability Details`` documents (recorded during sleep only).
                 NaN unless >= HRV_MIN_POINTS values with coverage >= HRV_MIN_COVERAGE.
* skin_temp      hourly CSV ``temperature``: the Fitbit wrist temperature as a deviation from
                 the wearer's baseline (unit ``degC_rel``), not an absolute temperature.
* rhr            Fitbit resting heart rate is a daily value only, so it is NaN here.
* circadian      from the local hour at the start of the row.

Target (as NHANES): mean of the next 24 rows per measured channel (activity, sleep_duration,
rmssd, skin_temp); rhr and circadian have no target. Windows start at every midnight
(stride 24 h) where 168 + 24 rows exist; a sample is kept when at least half of the input
activity hours and the target activity mean exist.

The mongo export is streamed once (about 4 minutes) and cached under
``ARTIFACTS/cache/lifesnaps``.
"""

from __future__ import annotations

import json
import re
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .. import binning, schema
from ..config import TaskConfig
from ..paths import ARTIFACTS, DATA
from ..windows import Sample

NAME = "lifesnaps"
ROOT = DATA / "lifesnaps"
HOURLY_CSV = ROOT / "csv_rais_anonymized" / "hourly_fitbit_sema_df_unprocessed.csv"
FITBIT_BSON = ROOT / "mongo_rais_anonymized" / "fitbit.bson"
CACHE_DIR = ARTIFACTS / "cache" / "lifesnaps"

# Units this adapter produces; a task must declare exactly these (alt_units in configs/schema.json).
UNITS = {"activity": "steps_per_min", "sleep_duration": "fitbit_hours", "skin_temp": "degC_rel"}

STEPS_PER_HOUR_TO_PER_MIN = 60.0
HOURS_PER_DAY = 24
SEC_PER_STEP = 30  # sleep levels are multiples of 30 s (stages) or 60 s (classic)
STEPS_PER_HOUR_30S = 3600 // SEC_PER_STEP
# Fitbit Web API sleep levels: "stages" logs use wake/light/deep/rem (+ shortData wake bouts of
# <= 3 min that lie inside the stage series), "classic" logs use awake/restless/asleep.
# minutesAsleep equals light+deep+rem minus shortData wake, and classic ``asleep`` alone
# (restless counts as not asleep); checked on all 4141 logs, mean difference < 0.3 min.
ASLEEP_LEVELS = frozenset({"light", "deep", "rem", "asleep"})
SHORT_KIND = "short"
DATA_KIND = "data"
# Fitbit HRV details: RMSSD per 5 minutes with a coverage fraction of expected beats.
HRV_MIN_COVERAGE = 0.5
HRV_MIN_POINTS = 3  # 15 min of valid 5-minute values in the hour
# E4 window rules, mirroring nhanes.py (12 of the 24 target hours, half of the input hours).
MIN_TARGET_HOURS = 12
MIN_TARGET_HOURS_SLEEP_ONLY = 3  # rmssd is only recorded asleep
MIN_INPUT_ACTIVITY_COVERAGE = 0.5
STRIDE_H = HOURS_PER_DAY
TARGET_SLOTS = ("activity", "sleep_duration", "rmssd", "skin_temp")
SLEEP_ONLY_SLOTS = frozenset({"rmssd"})
# Gap-length bins (hours) used in the coverage report.
GAP_BINS = (1, 2, 4, 12, 24, 72, 168)

_TYPE_RE = re.compile(rb"\x02type\x00....([^\x00]+)\x00", re.S)
_HEAD_BYTES = 160  # _id, id and type sit in the first bytes of every document
_WANTED = {"sleep", "Heart Rate Variability Details"}


# ---------------------------------------------------------------- mongo export -> cache


def _doc_type(head: bytes) -> str | None:
    m = _TYPE_RE.search(head)
    return m.group(1).decode() if m else None


def read_mongo(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream a mongodump ``fitbit.bson`` and keep sleep segments and 5-minute HRV rows.

    Only the header of each document is read for the other 71 M documents (heart rate,
    calories, steps ...), so a full pass takes minutes, not hours.
    """
    import bson  # pymongo's bson; imported here so the CSV-only paths need no dependency

    sleep_rows: list[tuple] = []
    hrv_rows: list[tuple] = []
    with open(path, "rb") as f:
        while True:
            b = f.read(4)
            if len(b) < 4:
                break
            n = struct.unpack("<i", b)[0]
            head = f.read(min(_HEAD_BYTES, n - 4))
            kind = _doc_type(head)
            if kind not in _WANTED:
                f.seek(n - 4 - len(head), 1)
                continue
            doc = bson.decode(b + head + f.read(n - 4 - len(head)))
            data = doc["data"]
            if kind == "sleep":
                lv = data["levels"]
                for seg_kind, key in ((DATA_KIND, "data"), (SHORT_KIND, "shortData")):
                    for e in lv.get(key, []):
                        sleep_rows.append(
                            (str(doc["id"]), data["logId"], seg_kind, e["dateTime"], e["level"], e["seconds"])
                        )
            else:
                hrv_rows.append((str(doc["id"]), data["timestamp"], data["rmssd"], data["coverage"]))
    sleep = pd.DataFrame(sleep_rows, columns=["id", "log", "kind", "start", "level", "seconds"])
    hrv = pd.DataFrame(hrv_rows, columns=["id", "timestamp", "rmssd", "coverage"])
    return sleep, hrv


def _cache_paths(cache_dir: Path) -> tuple[Path, Path, Path]:
    return cache_dir / "sleep.csv.gz", cache_dir / "hrv.csv.gz", cache_dir / "source.json"


def mongo_tables(bson_path: Path = FITBIT_BSON, cache_dir: Path = CACHE_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sleep segments and HRV rows, from the cache when it matches the source file."""
    sp, hp, mp = _cache_paths(cache_dir)
    st = bson_path.stat()
    sig = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    if sp.exists() and hp.exists() and mp.exists() and json.loads(mp.read_text()) == sig:
        return pd.read_csv(sp), pd.read_csv(hp)
    sleep, hrv = read_mongo(bson_path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    sleep.to_csv(sp, index=False)
    hrv.to_csv(hp, index=False)
    mp.write_text(json.dumps(sig))
    return sleep, hrv


# ---------------------------------------------------------------- hourly series


def _hour_index(ts: pd.Series, start: pd.Timestamp) -> np.ndarray:
    return ((pd.to_datetime(ts) - start) // pd.Timedelta(hours=1)).to_numpy()


def grid_from_csv(rows: pd.DataFrame) -> tuple[pd.Timestamp, int, dict[str, np.ndarray]]:
    """Hourly arrays on the wall-clock grid from the participant's first to last CSV date.

    Hours without a CSV row stay NaN. Exact duplicate rows (the export repeats some hours of
    one participant) are dropped.
    """
    rows = rows.drop_duplicates(["date", "hour"])
    dates = pd.to_datetime(rows["date"])
    start = dates.min().normalize()
    n = int((dates.max().normalize() - start).days + 1) * HOURS_PER_DAY
    idx = ((dates - start).dt.days.to_numpy() * HOURS_PER_DAY + rows["hour"].to_numpy()).astype(int)
    out = {}
    for col in ("steps", "bpm", "temperature"):
        a = np.full(n, np.nan)
        a[idx] = rows[col].to_numpy(dtype=float)
        out[col] = a
    return start, n, out


def sleep_grid(sleep: pd.DataFrame, start: pd.Timestamp, n_hours: int) -> tuple[np.ndarray, np.ndarray]:
    """(hours asleep per clock hour, hour covered by any sleep log) on the 30 s grid."""
    n = n_hours * STEPS_PER_HOUR_30S
    asleep = np.zeros(n, dtype=bool)
    covered = np.zeros(n, dtype=bool)
    short = []
    for r in sleep.itertuples(index=False):
        i0 = int((pd.Timestamp(r.start) - start) // pd.Timedelta(seconds=SEC_PER_STEP))
        i1 = i0 + int(round(r.seconds / SEC_PER_STEP))
        if i1 <= 0 or i0 >= n:
            continue
        i0, i1 = max(i0, 0), min(i1, n)
        if r.kind == SHORT_KIND:
            short.append((i0, i1))
            continue
        covered[i0:i1] = True
        if r.level in ASLEEP_LEVELS:
            asleep[i0:i1] = True
    for i0, i1 in short:
        asleep[i0:i1] = False
    hours = asleep.reshape(n_hours, STEPS_PER_HOUR_30S).sum(axis=1) / STEPS_PER_HOUR_30S
    return hours, covered.reshape(n_hours, STEPS_PER_HOUR_30S).any(axis=1)


def hrv_grid(hrv: pd.DataFrame, start: pd.Timestamp, n_hours: int) -> np.ndarray:
    """Hourly mean of valid 5-minute RMSSD values; NaN below HRV_MIN_POINTS values."""
    out = np.full(n_hours, np.nan)
    if hrv.empty:
        return out
    v = hrv[hrv["coverage"] >= HRV_MIN_COVERAGE].copy()
    v["rmssd"] = schema.clip_to_range("rmssd", v["rmssd"].to_numpy())
    v = v[np.isfinite(v["rmssd"])]
    v["h"] = _hour_index(v["timestamp"], start)
    v = v[(v["h"] >= 0) & (v["h"] < n_hours)]
    g = v.groupby("h")["rmssd"].agg(["mean", "count"])
    g = g[g["count"] >= HRV_MIN_POINTS]
    out[g.index.to_numpy(dtype=int)] = g["mean"].to_numpy()
    return out


def subject_frame(rows: pd.DataFrame, sleep: pd.DataFrame, hrv: pd.DataFrame) -> pd.DataFrame:
    """One participant's hourly frame: slot columns in task units, ``worn`` and ``clock_h``."""
    start, n, g = grid_from_csv(rows)
    asleep_h, covered = sleep_grid(sleep, start, n)
    worn = np.isfinite(g["steps"]) | np.isfinite(g["bpm"]) | covered
    activity = schema.clip_to_range("activity", g["steps"] / STEPS_PER_HOUR_TO_PER_MIN, unit=UNITS["activity"])
    slp = np.where(worn, asleep_h, np.nan)
    return pd.DataFrame(
        {
            "activity": activity,
            "sleep_duration": schema.clip_to_range("sleep_duration", slp, unit=UNITS["sleep_duration"]),
            "rmssd": hrv_grid(hrv, start, n),
            "skin_temp": schema.clip_to_range("skin_temp", g["temperature"], unit=UNITS["skin_temp"]),
            "worn": worn,
            "clock_h": (np.arange(n) % HOURS_PER_DAY).astype(float),
        },
        index=start + pd.to_timedelta(np.arange(n), unit="h"),
    )


def read_hourly_csv(path: Path = HOURLY_CSV) -> pd.DataFrame:
    return pd.read_csv(path, usecols=["id", "date", "hour", "steps", "bpm", "temperature"], dtype={"id": str})


@lru_cache(maxsize=1)
def _frames() -> dict[str, pd.DataFrame]:
    csv = read_hourly_csv()
    sleep, hrv = mongo_tables()
    sleep_by = {k: v for k, v in sleep.groupby("id")}
    hrv_by = {k: v for k, v in hrv.groupby("id")}
    empty_s, empty_h = sleep.iloc[:0], hrv.iloc[:0]
    stray = (set(sleep_by) | set(hrv_by)) - set(csv["id"])
    if stray:  # participants in the mongo export that the CSV does not know would be dropped silently
        raise ValueError(f"{len(stray)} mongo participants are absent from the hourly CSV")
    return {
        str(k): subject_frame(v, sleep_by.get(k, empty_s), hrv_by.get(k, empty_h))
        for k, v in csv.groupby("id", sort=True)
    }


# ---------------------------------------------------------------- E4 windows


def e4_windows(spec: schema.InputSpec, frame: pd.DataFrame) -> list[Sample]:
    T = spec.steps
    span = T + HOURS_PER_DAY
    sl = spec.slots
    cols = {s: frame[s].to_numpy() for s in ("activity", "sleep_duration", "rmssd", "skin_temp")}
    _, circ = binning.clock_features(frame["clock_h"].to_numpy())
    out = []
    for s in range(0, len(frame) - span + 1, STRIDE_H):
        full = schema.blank(spec, span)
        for name, a in cols.items():
            full[:, sl.index(name)] = a[s : s + span]
        full[:, sl.index("circadian")] = circ[s : s + span]
        x, nxt = full[:T], full[T:]
        y = np.full(spec.n_channels, np.nan, dtype=np.float32)
        for name in TARGET_SLOTS:
            j = sl.index(name)
            need = MIN_TARGET_HOURS_SLEEP_ONLY if name in SLEEP_ONLY_SLOTS else MIN_TARGET_HOURS
            if np.isfinite(nxt[:, j]).sum() >= need:
                y[j] = np.nanmean(nxt[:, j])
        ja = sl.index("activity")
        if np.isfinite(x[:, ja]).mean() < MIN_INPUT_ACTIVITY_COVERAGE or not np.isfinite(y[ja]):
            continue
        day = (frame.index[s + T]).date().isoformat()
        out.append(Sample(x, y, float((s + T) * 3600), day))
    return out


def subjects() -> list[str]:
    spec = schema.input_spec("E4")
    return [k for k, f in _frames().items() if e4_windows(spec, f)]


def samples(task: TaskConfig, subject: str) -> list[Sample]:
    if task.input != "E4":
        raise ValueError(f"lifesnaps has no adapter for input {task.input}")
    for slot, unit in UNITS.items():
        if task.units.get(slot) != unit:
            raise ValueError(
                f"task {task.name}: lifesnaps produces {slot} in unit {unit!r}, task declares {task.units.get(slot)!r}"
            )
    return e4_windows(task.spec, _frames()[subject])


def subject_label(task: TaskConfig, subject: str) -> int | None:
    """No subject-level class label (regression task)."""
    return None


# ---------------------------------------------------------------- missingness report


def run_lengths(missing: np.ndarray) -> np.ndarray:
    """Lengths of maximal runs of True."""
    m = np.concatenate([[False], np.asarray(missing, dtype=bool), [False]]).astype(np.int8)
    d = np.diff(m)
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def _observed(f: pd.DataFrame, slot: str) -> np.ndarray:
    return f[slot].to_numpy(dtype=bool) if slot == "worn" else np.isfinite(f[slot].to_numpy(dtype=float))


def active_span(f: pd.DataFrame) -> pd.DataFrame:
    """Rows from the first to the last worn hour (drops enrolment lead-in and drop-out tail)."""
    w = np.flatnonzero(f["worn"].to_numpy(dtype=bool))
    return f.iloc[w[0] : w[-1] + 1] if len(w) else f.iloc[:0]


def _slot_report(frames: list[pd.DataFrame], slot: str) -> dict:
    per, runs, obs_total, hours = [], [], 0, 0
    for f in frames:
        ok = _observed(f, slot)
        per.append(float(1.0 - ok.mean()) if len(ok) else 1.0)
        runs.append(run_lengths(~ok))
        obs_total += int(ok.sum())
        hours += len(ok)
    r = np.concatenate(runs) if runs else np.array([])
    edges = np.array((*GAP_BINS, np.inf))
    cls = np.searchsorted(edges, r, side="right") - 1
    tot = r.sum()
    share = [float(r[cls == i].sum() / tot) if tot else 0.0 for i in range(len(GAP_BINS))]
    return {
        "hours": hours,
        "missing_fraction_pooled": float(1.0 - obs_total / hours) if hours else 1.0,
        "missing_fraction_per_participant_quantiles": [float(q) for q in np.quantile(per, [0, 0.25, 0.5, 0.75, 1])],
        "participants_with_no_values": int(sum(1 for f in frames if not _observed(f, slot).any())),
        "gap_count": int(len(r)),
        "gap_hours_median": float(np.median(r)) if len(r) else 0.0,
        "gap_hours_share_by_class": dict(zip((f">={b}h" for b in GAP_BINS), share, strict=True)),
    }


SLOT_NAMES = ("activity", "sleep_duration", "rmssd", "skin_temp", "worn")


def coverage_report(frames: dict[str, pd.DataFrame] | None = None) -> dict:
    """Natural missingness per slot, per participant and per gap length (hours).

    ``enrolment_span``: first to last CSV date of each participant. ``active_span``: first to
    last worn hour, so lead-in and drop-out tails are not counted as missing. ``gap_hours_share_
    by_class`` is the share of all missing hours that lie in a gap of at least the class bound
    (and shorter than the next bound). ``worn_days`` counts calendar days by worn hours.
    """
    frames = _frames() if frames is None else frames
    out: dict = {"participants": len(frames)}
    for name, fs in (
        ("enrolment_span", list(frames.values())),
        ("active_span", [active_span(f) for f in frames.values()]),
    ):
        fs = [f for f in fs if len(f)]
        out[name] = {s: _slot_report(fs, s) for s in SLOT_NAMES}
    days = np.concatenate(
        [f["worn"].to_numpy(dtype=bool)[: len(f) // 24 * 24].reshape(-1, 24).sum(axis=1) for f in frames.values()]
    )
    out["worn_days"] = {
        "days": int(len(days)),
        "no_worn_hour": float((days == 0).mean()),
        "under_12_worn_hours": float((days < 12).mean()),
        "full_24": float((days == 24).mean()),
    }
    return out


def window_report(frames: dict[str, pd.DataFrame] | None = None) -> dict:
    """How many E4 windows survive the validity rule, and how often each target exists."""
    frames = _frames() if frames is None else frames
    spec = schema.input_spec("E4")
    per = {k: e4_windows(spec, f) for k, f in frames.items()}
    allw = [w for v in per.values() for w in v]
    n_possible = sum(max(0, (len(f) - (spec.steps + HOURS_PER_DAY)) // STRIDE_H + 1) for f in frames.values())
    sl = spec.slots
    X = np.stack([w.x for w in allw]) if allw else np.empty((0, spec.steps, spec.n_channels))
    Y = np.stack([w.y for w in allw]) if allw else np.empty((0, spec.n_channels))
    counts = np.array([len(v) for v in per.values()])
    return {
        "windows_possible": int(n_possible),
        "windows_kept": len(allw),
        "participants_with_windows": int((counts > 0).sum()),
        "windows_per_participant_quantiles": [
            float(q) for q in np.quantile(counts[counts > 0], [0, 0.25, 0.5, 0.75, 1])
        ]
        if (counts > 0).any()
        else [],
        "input_observed_fraction_per_slot": {s: float(np.isfinite(X[:, :, sl.index(s)]).mean()) for s in sl}
        if len(allw)
        else {},
        "target_present_fraction": {s: float(np.isfinite(Y[:, sl.index(s)]).mean()) for s in TARGET_SLOTS}
        if len(allw)
        else {},
    }
