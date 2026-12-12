"""LifeSnaps adapter: parsing, units, alignment and NaN handling on tiny fixtures, plus a
real-data contract test that is skipped when the data or the mongo cache is absent."""

import dataclasses
import json

import bson
import numpy as np
import pandas as pd
import pytest
from bson import ObjectId

from mtmk import config, schema
from mtmk.adapters import lifesnaps as L
from mtmk.paths import CONFIGS

from .conftest import need

UID = ObjectId("621e2e8e67b776a24055b564")
START = pd.Timestamp("2021-06-01")


@pytest.fixture(autouse=True)
def pending_units():
    """Register the alt units proposed in configs/pending/lifesnaps.json until the lead merges them."""
    add = json.loads((CONFIGS / "pending" / "lifesnaps.json").read_text())["schema_additions"]
    changed = []
    for c in schema._raw()["registry"]:
        for unit, spec in add.get(c["name"], {}).items():
            if unit not in c.setdefault("alt_units", {}):
                c["alt_units"][unit] = spec
                changed.append((c, unit))
    schema.channel.cache_clear()
    yield
    for c, unit in changed:
        del c["alt_units"][unit]
        if not c["alt_units"]:
            del c["alt_units"]
    schema.channel.cache_clear()


def _csv_rows(n_days=2, drop=()):
    rows = []
    for d in range(n_days):
        for h in range(24):
            if (d, h) in drop:
                continue
            rows.append(
                {
                    "date": (START + pd.Timedelta(days=d)).date().isoformat(),
                    "hour": float(h),
                    "steps": 600.0 if h == 12 else 60.0,
                    "bpm": 70.0,
                    "temperature": -1.5,
                }
            )
    return pd.DataFrame(rows)


def _doc(kind, data):
    return {"_id": ObjectId(), "id": UID, "type": kind, "data": data}


def test_doc_type_reads_the_header():
    raw = bson.encode(_doc("Heart Rate Variability Details", {"x": 1}))
    assert L._doc_type(raw[4:164]) == "Heart Rate Variability Details"


def test_read_mongo_keeps_only_sleep_and_hrv_with_string_ids(tmp_path):
    stages = {
        "logId": 1,
        "levels": {
            "data": [
                {"dateTime": "2021-06-01T23:30:00.000", "level": "wake", "seconds": 1800},
                {"dateTime": "2021-06-02T00:00:00.000", "level": "light", "seconds": 3600},
            ],
            "shortData": [{"dateTime": "2021-06-02T00:10:00.000", "level": "wake", "seconds": 120}],
        },
    }
    classic = {
        "logId": 2,
        "levels": {"data": [{"dateTime": "2021-06-03T01:00:00.000", "level": "asleep", "seconds": 60}]},
    }
    docs = [
        _doc("heart_rate", {"dateTime": "2021-06-01T00:00:01", "value": {"bpm": 60, "confidence": 1}}),
        _doc("sleep", stages),
        _doc("steps", {"dateTime": "2021-06-01T00:15:00", "value": "0"}),  # shorter than the header window
        _doc("Heart Rate Variability Details", {"timestamp": "2021-06-02T00:40:00", "rmssd": 50.0, "coverage": 0.9}),
        _doc("sleep", classic),
    ]
    p = tmp_path / "fitbit.bson"
    p.write_bytes(b"".join(bson.encode(d) for d in docs))
    sleep, hrv = L.read_mongo(p)
    assert len(sleep) == 4 and sleep.id.eq(str(UID)).all() and hrv.id.eq(str(UID)).all()
    assert sorted(sleep.kind.unique()) == ["data", "short"]
    assert hrv.rmssd.tolist() == [50.0]


def test_mongo_cache_is_reused_and_invalidated(tmp_path):
    src = tmp_path / "fitbit.bson"
    src.write_bytes(
        bson.encode(
            _doc("Heart Rate Variability Details", {"timestamp": "2021-06-02T00:40:00", "rmssd": 50.0, "coverage": 0.9})
        )
    )
    cache = tmp_path / "cache"
    L.mongo_tables(src, cache)
    (cache / "hrv.csv.gz").unlink()  # a missing part forces a rebuild
    _, hrv = L.mongo_tables(src, cache)
    assert len(hrv) == 1
    src.write_bytes(
        src.read_bytes()
        + bson.encode(
            _doc("Heart Rate Variability Details", {"timestamp": "2021-06-02T00:45:00", "rmssd": 60.0, "coverage": 0.9})
        )
    )
    _, hrv = L.mongo_tables(src, cache)
    assert len(hrv) == 2


def test_grid_keeps_missing_rows_nan_and_drops_exact_duplicates():
    rows = _csv_rows(2, drop={(0, 5)})
    rows = pd.concat([rows, rows.iloc[[0]]])
    start, n, g = L.grid_from_csv(rows)
    assert start == START and n == 48
    assert np.isnan(g["steps"][5]) and g["steps"][12] == 600.0
    assert np.isfinite(g["steps"]).sum() == 47


def test_sleep_grid_subtracts_short_wake_and_marks_coverage():
    sleep = pd.DataFrame(
        [
            ("a", 1, "data", "2021-06-01T22:30:00.000", "wake", 1800),
            ("a", 1, "data", "2021-06-01T23:00:00.000", "light", 5400),
            ("a", 1, "short", "2021-06-01T23:10:00.000", "wake", 600),
        ],
        columns=["id", "log", "kind", "start", "level", "seconds"],
    )
    hours, covered = L.sleep_grid(sleep, START, 48)
    assert hours[22] == 0.0 and covered[22]
    assert hours[23] == pytest.approx(50 / 60)  # 60 min light minus 10 min short wake
    assert hours[24] == pytest.approx(0.5) and covered[24] and not covered[25]  # 30 min light in 00:00-00:30
    assert not covered[21]
    # classic logs: restless is not asleep
    classic = pd.DataFrame(
        [
            ("a", 2, "data", "2021-06-01T02:00:00.000", "asleep", 1800),
            ("a", 2, "data", "2021-06-01T02:30:00.000", "restless", 1800),
        ],
        columns=["id", "log", "kind", "start", "level", "seconds"],
    )
    h2, c2 = L.sleep_grid(classic, START, 24)
    assert h2[2] == pytest.approx(0.5) and c2[2]


def test_hrv_grid_filters_coverage_range_and_count():
    ts = [
        "2021-06-01T02:00:00",
        "2021-06-01T02:05:00",
        "2021-06-01T02:10:00",
        "2021-06-01T02:15:00",
        "2021-06-01T03:00:00",
        "2021-06-01T03:05:00",
        "2021-06-01T03:10:00",
    ]
    hrv = pd.DataFrame(
        {
            "timestamp": ts,
            "rmssd": [40.0, 50.0, 60.0, 30.0, 40.0, 40.0, 40.0],
            "coverage": [0.9, 0.9, 0.9, 0.2, 0.9, 0.9, 0.9],
        }
    )
    out = L.hrv_grid(hrv, START, 24)
    assert out[2] == pytest.approx(50.0)  # the low-coverage value is dropped
    assert np.isfinite(out).sum() == 2
    hrv.loc[4:, "rmssd"] = [400.0, 40.0, 40.0]  # above the registry range -> NaN, leaving 2 points
    assert np.isnan(L.hrv_grid(hrv, START, 24)[3])
    assert np.isnan(L.hrv_grid(hrv.iloc[:0], START, 24)).all()


def test_subject_frame_units_wear_and_nan():
    rows = _csv_rows(2, drop={(0, 3)})
    rows.loc[(rows.date == "2021-06-01") & (rows.hour == 4), ["steps", "bpm", "temperature"]] = np.nan
    rows.loc[(rows.date == "2021-06-01") & (rows.hour == 6), "temperature"] = -30.0  # out of range
    sleep = pd.DataFrame(
        [("a", 1, "data", "2021-06-01T03:00:00.000", "deep", 7200)],
        columns=["id", "log", "kind", "start", "level", "seconds"],
    )
    f = L.subject_frame(rows, sleep, pd.DataFrame(columns=["id", "timestamp", "rmssd", "coverage"]))
    assert f.activity.iloc[12] == pytest.approx(10.0)  # 600 steps in the hour = 10 per minute
    assert np.isnan(f.activity.iloc[4])  # no step value: NaN, not zero
    assert np.isnan(f.skin_temp.iloc[6])
    # hour 3 has no CSV row but a sleep log covers it: worn, asleep 1 h, activity unknown
    assert f.worn.iloc[3] and f.sleep_duration.iloc[3] == 1.0 and np.isnan(f.activity.iloc[3])
    # hour 4: no steps, no heart rate, but the log still covers it
    assert f.sleep_duration.iloc[4] == 1.0
    # hour 8 is worn and awake -> 0; the second day has no sleep log but is worn -> 0
    assert f.sleep_duration.iloc[8] == 0.0
    assert f.rmssd.isna().all()
    assert list(f.clock_h.iloc[:3]) == [0.0, 1.0, 2.0]


def test_subject_frame_unworn_hours_have_no_sleep_value():
    rows = _csv_rows(1)
    rows.loc[rows.hour.between(0, 3), ["steps", "bpm"]] = np.nan
    f = L.subject_frame(
        rows,
        pd.DataFrame(columns=["id", "log", "kind", "start", "level", "seconds"]),
        pd.DataFrame(columns=["id", "timestamp", "rmssd", "coverage"]),
    )
    assert f.sleep_duration.iloc[:4].isna().all() and f.sleep_duration.iloc[4] == 0.0


def _frame(days=10, activity=2.0, nan_activity=()):
    n = days * 24
    idx = START + pd.to_timedelta(np.arange(n), unit="h")
    act = np.full(n, activity)
    for a, b in nan_activity:
        act[a:b] = np.nan
    return pd.DataFrame(
        {
            "activity": act,
            "sleep_duration": np.where(np.arange(n) % 24 < 7, 1.0, 0.0),
            "rmssd": np.where(np.arange(n) % 24 < 3, 45.0, np.nan),
            "skin_temp": np.full(n, -1.0),
            "worn": True,
            "clock_h": (np.arange(n) % 24).astype(float),
        },
        index=idx,
    )


def test_e4_windows_shape_targets_and_stride():
    spec = schema.input_spec("E4")
    out = L.e4_windows(spec, _frame(days=10))
    assert len(out) == 3  # 10 days: starts at day 0, 1, 2 with 7 + 1 days each
    s = out[0]
    assert s.x.shape == (168, 6) and s.x.dtype == np.float32 and s.y.dtype == np.float32
    sl = spec.slots
    assert s.y[sl.index("activity")] == pytest.approx(2.0)
    assert s.y[sl.index("sleep_duration")] == pytest.approx(7 / 24)
    assert s.y[sl.index("rmssd")] == pytest.approx(45.0)  # sleep-only channel, 3 hours suffice
    assert s.y[sl.index("skin_temp")] == pytest.approx(-1.0)
    assert np.isnan(s.y[sl.index("rhr")]) and np.isnan(s.y[sl.index("circadian")])
    assert np.isnan(s.x[:, sl.index("rhr")]).all()
    assert np.isfinite(s.x[:, sl.index("circadian")]).all()
    assert s.x[0, sl.index("circadian")] == pytest.approx(0.5)  # local hour 0: sin(0) = 0
    assert [o.record for o in out] == ["2021-06-08", "2021-06-09", "2021-06-10"]


def test_e4_windows_drop_low_input_coverage_and_missing_target():
    spec = schema.input_spec("E4")
    half = _frame(days=8, nan_activity=[(0, 100)])  # 100 of 168 input hours missing
    assert L.e4_windows(spec, half) == []
    no_target = _frame(days=8, nan_activity=[(168, 192)])
    assert L.e4_windows(spec, no_target) == []
    short_target = _frame(days=8, nan_activity=[(168, 168 + 13)])  # 11 observed target hours
    assert L.e4_windows(spec, short_target) == []
    assert len(L.e4_windows(spec, _frame(days=8))) == 1
    assert L.e4_windows(spec, _frame(days=7)) == []


def test_samples_refuse_nhanes_units_and_other_inputs():
    with pytest.raises(ValueError, match="steps_per_min"):
        L.samples(config.load("E4"), "any")
    with pytest.raises(ValueError, match="no adapter"):
        L.samples(config.load("E3"), "any")


def test_run_lengths_and_coverage_report():
    assert L.run_lengths(np.array([1, 1, 0, 1, 0, 0, 1, 1, 1], dtype=bool)).tolist() == [2, 1, 3]
    assert L.run_lengths(np.zeros(4, dtype=bool)).tolist() == []
    f = _frame(days=2, nan_activity=[(0, 30)])
    rep = L.coverage_report({"a": f})["enrolment_span"]
    assert rep["activity"]["missing_fraction_pooled"] == pytest.approx(30 / 48)
    assert rep["activity"]["gap_count"] == 1 and rep["activity"]["gap_hours_median"] == 30.0
    assert rep["activity"]["gap_hours_share_by_class"][">=24h"] == 1.0
    assert rep["worn"]["missing_fraction_pooled"] == 0.0
    # a leading unworn stretch is not counted in the active span
    g = _frame(days=2)
    g.loc[g.index[:10], "worn"] = False
    act = L.coverage_report({"a": g})["active_span"]
    assert act["worn"]["hours"] == 38 and act["worn"]["missing_fraction_pooled"] == 0.0
    assert L.coverage_report({"a": g})["worn_days"]["no_worn_hour"] == 0.0


@need("lifesnaps", "csv_rais_anonymized", "hourly_fitbit_sema_df_unprocessed.csv")
@pytest.mark.data
def test_real_data_contract():
    if not (L.CACHE_DIR / "source.json").exists():
        pytest.skip("mongo cache not built (about 4 minutes); build it with lifesnaps.mongo_tables()")
    task = dataclasses.replace(config.load("E4"), units=dict(L.UNITS))
    subs = L.subjects()
    assert len(subs) >= 50
    got = [s for sub in subs[:3] for s in L.samples(task, sub)]
    assert got
    spec = task.spec
    for smp in got:
        assert smp.x.shape == (spec.steps, spec.n_channels) and smp.x.dtype == np.float32
        assert np.isfinite(smp.y[spec.slots.index("activity")])
    X = np.stack([s.x for s in got])
    for j, slot in enumerate(spec.slots):
        v = X[:, :, j]
        v = v[np.isfinite(v)]
        if len(v):
            lo, hi = schema.valid_range(slot, task.units.get(slot))
            assert lo - 1e-6 <= v.min() and v.max() <= hi + 1e-6, slot
