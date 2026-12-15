"""On-device ingest: mapping tables, wearable binning, replay shapes, ECG lead order, missing slots."""

from __future__ import annotations

import json

import numpy as np
import pytest

from mtmk import paths, schema
from mtmk.deploy import ingest
from mtmk.deploy.ingest import (
    DEPLOY_TASKS,
    EcgFileAdapter,
    EcgShapeError,
    IngestAdapter,
    ReplayAdapter,
    SlotSample,
    Update,
    WearableAdapter,
    profile,
    resolve,
    support_matrix,
)
from mtmk.deploy.ingest import health_connect_map as hcm

HOUR = 3600.0
DAY0 = 1_700_000_000.0 - (1_700_000_000.0 % 86400)  # a UTC midnight


# ---------------------------------------------------------------- maps and unit policy
def test_every_slot_of_every_deploy_profile_is_supported_or_explicitly_unsupported():
    for task in DEPLOY_TASKS:
        prof = profile(task)
        sup = support_matrix(prof)
        assert tuple(sup) == prof.spec.slots
        for slot, s in sup.items():
            assert s.status in {"mapped", "derived", "ecg_file", "unsupported"}, (task, slot)
            if s.status == "unsupported":
                assert s.reason, f"{task}.{slot} is Unsupported without a reason"
            else:
                assert s.via, f"{task}.{slot} is {s.status} without a source"


def test_tables_are_consistent_with_the_registry():
    for m in hcm.MAPPED:
        ch = schema.channel(m.slot)
        assert m.target_unit == "registry" or m.target_unit in ch.alt_units
    assert all(m.reason for m in hcm.UNSUPPORTED)
    assert len(hcm.BY_SOURCE) > len(hcm.ALL_MAPS)  # aliases are indexed


def test_consumer_unit_policy_is_e4fit_for_trends():
    p = profile("E4fit")
    assert dict(p.units) == ingest.E4FIT_UNITS
    assert (p.unit("activity"), p.unit("sleep_duration"), p.unit("skin_temp")) == (
        "steps_per_min",
        "fitbit_hours",
        "degC_rel",
    )
    assert ingest.consumer_profile("trend").task == "E4fit"
    assert ingest.consumer_profile("state").task == "E2"
    assert ingest.consumer_profile("sleep").task == "E1"
    assert profile("E2").unit("activity") == "registry"  # g
    assert ingest.profile_for_input("E4").task == "E4fit"


@pytest.mark.parametrize(
    ("name", "task", "slot"),
    [
        ("StepsRecord", "E4fit", "activity"),
        ("steps", "E4fit", "activity"),
        ("HKQuantityTypeIdentifierStepCount", "E4fit", "activity"),
        ("HeartRateRecord", "E2", "rhr"),
        ("heart_rate", "E1", "rhr"),
        ("HeartRateVariabilityRmssdRecord", "E4fit", "rmssd"),
        ("Heart Rate Variability Details", "E2", "rmssd"),
        ("HKQuantityTypeIdentifierHeartRateVariabilitySDNN", "E1", "sdnn"),
        ("RespiratoryRateRecord", "E1", "resp_proxy"),
        ("SleepSessionRecord", "E4fit", "sleep_duration"),
        ("nightlyRelative", "E4fit", "skin_temp"),
        ("temperature", "E4fit", "skin_temp"),
        ("StepsCadenceRecord", "E4fit", "activity"),
    ],
)
def test_names_resolve_to_registry_slots(name, task, slot):
    r = resolve(name, profile(task))
    assert r.ok, r.unsupported
    assert r.mapping.slot == slot


@pytest.mark.parametrize(
    ("name", "task", "why"),
    [
        ("StepsRecord", "E2", "expects"),  # steps are not g
        ("StepsRecord", "E4", "expects"),  # nor MIMS
        ("SleepSessionRecord", "E4", "expects"),  # nor the NHANES algorithm hours
        ("SleepSessionRecord", "E2", "never observed"),
        ("HeartRateRecord", "E4fit", "never observed"),  # E4fit trained with rhr masked
        ("RestingHeartRateRecord", "E1", "daily"),
        ("dailyRmssd", "E4fit", "daily"),
        ("OxygenSaturationRecord", "E2", "never observed"),
        ("BodyTemperatureRecord", "E4fit", "baseline"),  # absolute degC for a degC_rel task
        ("SkinTemperatureRecord", "E2", "baseline"),
        ("ActiveCaloriesBurned", "E4fit", "no registry slot"),
        ("TotallyMadeUpMetric", "E4fit", "unknown metric"),
        ("eeg_delta", "E1eeg", "EEG"),
    ],
)
def test_unmapped_metrics_are_unsupported_with_a_reason(name, task, why):
    r = resolve(name, profile(task))
    assert not r.ok
    assert why in r.unsupported.reason


def test_absolute_and_relative_skin_temp_convert_with_a_baseline():
    assert resolve("BodyTemperatureRecord", profile("E4fit"), baseline_available=True).needs_baseline
    assert resolve("SkinTemperatureRecord", profile("E2"), baseline_available=True).needs_baseline
    assert not resolve("BodyTemperatureRecord", profile("E2")).needs_baseline  # degC to degC


def test_trained_slots_match_the_shipped_contracts():
    root = paths.ARTIFACTS / "deploy_v2"
    found = 0
    for task in DEPLOY_TASKS:
        f = root / task / "contract.json"
        if not f.exists():
            continue
        c = json.loads(f.read_text())
        seen = tuple(s for s, o in zip(c["slots"], c["scaler"]["observed"]) if o)
        assert set(seen) == set(ingest.TRAINED_SLOTS[task]), task
        assert {s: u for s, u in c["units"].items() if u != "registry"} == dict(profile(task).units)
        found += 1
    if not found:
        pytest.skip("no deploy_v2 contracts present")


# ---------------------------------------------------------------- update container
def test_update_invariants_and_merge():
    vals = np.full((4, 2), np.nan, dtype=np.float32)
    vals[1, 0] = 5.0
    a = Update.from_values("X", ("a", "b"), vals)
    assert a.mask.tolist() == [[False, False], [True, False], [False, False], [False, False]]
    assert a.observed_slots == ("a",)
    assert a.absent_slots == ("b",)
    b_vals = np.full((4, 2), np.nan, dtype=np.float32)
    b_vals[1, 0], b_vals[2, 1] = 9.0, 1.0
    m = a.merged(Update.from_values("X", ("a", "b"), b_vals))
    assert m.values[1, 0] == 9.0 and m.mask[2, 1]
    v, k = m.tensors()
    assert v.shape == k.shape == (1, 4, 2) and v[0, 0, 0] == 0.0 and k[0, 1, 0] == 1.0
    assert m.without(["a"]).observed_slots == ("b",)
    with pytest.raises(ValueError):
        Update("X", ("a", "b"), np.zeros((4, 2), np.float32), np.zeros((4, 2), bool))  # finite value, mask 0
    with pytest.raises(ValueError):
        a.merged(Update.from_values("Y", ("a", "b"), vals))


# ---------------------------------------------------------------- wearable adapter
def test_wearable_e4fit_week_of_hourly_trends():
    ad = WearableAdapter("E4fit", tz_offset_s=0.0)
    assert isinstance(ad, IngestAdapter)
    # day 6 (the last 24 rows): steps over each hour, 600 steps/h = 10 per minute
    for h in range(24):
        t0 = DAY0 + 6 * 86400 + h * HOUR
        assert ad.push_metric("StepsRecord", t0, 600, t_end_s=t0 + HOUR)
    # sleep 00:00-06:30 with a 30 min awake gap inside the 03:00 hour
    stages = [(0, 3.0, "light"), (3.0, 3.5, "awake"), (3.5, 6.5, "deep")]
    for a, b, s in stages:
        t0 = DAY0 + 6 * 86400
        assert ad.push_metric("SleepSessionRecord", t0 + a * HOUR, s, t_end_s=t0 + b * HOUR)
    ad.push_points("rmssd", [DAY0 + 6 * 86400 + 2 * HOUR + 600, DAY0 + 6 * 86400 + 2 * HOUR + 900], [30.0, 50.0])
    u = ad.update(end_s=DAY0 + 7 * 86400)
    assert u.shape == (168, 6)
    assert u.slots == schema.input_spec("E4").slots
    s = u.slots.index
    last = u.values[-24:]
    assert np.allclose(last[:, s("activity")], 10.0)  # steps per minute
    assert np.allclose(last[:3, s("sleep_duration")], 1.0)  # hours asleep in the hour
    assert last[3, s("sleep_duration")] == pytest.approx(0.5)  # awake 03:00-03:30, deep from 03:30
    assert last[6, s("sleep_duration")] == pytest.approx(0.5)
    assert last[10, s("sleep_duration")] == pytest.approx(0.0)  # worn (steps) and awake
    assert last[2, s("rmssd")] == pytest.approx(40.0)
    assert np.isnan(last[3, s("rmssd")])
    # circadian from the local clock at the start of the hour
    assert last[6, s("circadian")] == pytest.approx((1 + np.sin(2 * np.pi * 6 / 24)) / 2, abs=1e-6)
    # unobserved in training and unreachable from consumer APIs: absent
    assert not u.mask[:, s("rhr")].any() and not u.mask[:, s("skin_temp")].any()
    assert u.end_s == DAY0 + 7 * 86400
    assert not u.mask[:144, s("activity")].any()  # days without data stay absent, nothing imputed


def test_wearable_sleep_needs_worn_evidence_and_partial_step_coverage_is_absent():
    ad = WearableAdapter("E4fit", tz_offset_s=0.0)
    t = DAY0 + 3 * HOUR
    ad.push_metric("SleepSessionRecord", t - 2 * HOUR, "sleeping", t_end_s=t - HOUR)
    ad.push_metric("StepsRecord", t, 100, t_end_s=t + 600)  # 10 of 60 minutes: below the coverage floor
    ad.push_metric("StepsRecord", t + HOUR, 300, t_end_s=t + 2 * HOUR)
    u = ad.update(end_s=t + 3 * HOUR)
    s = u.slots.index
    sleep, act = u.values[:, s("sleep_duration")], u.values[:, s("activity")]
    assert sleep[-5] == pytest.approx(1.0)  # inside the logged session
    assert np.isnan(sleep[-4])  # no session, no samples: no evidence the watch was worn
    assert sleep[-3] == pytest.approx(0.0) and np.isnan(act[-3])  # worn (some steps), awake; rate itself absent
    assert sleep[-2] == pytest.approx(0.0) and act[-2] == pytest.approx(5.0)
    assert np.isnan(sleep[-1]) and np.isnan(act[-1])
    # no sleep log at all: the slot is absent rather than a made-up zero
    bare = WearableAdapter("E4fit", tz_offset_s=0.0)
    bare.push_metric("StepsRecord", t, 600, t_end_s=t + HOUR)
    assert not bare.update().mask[:, s("sleep_duration")].any()


def test_wearable_unmapped_metrics_are_counted_and_leave_slots_absent():
    ad = WearableAdapter("E4fit")
    assert not ad.push_metric("ActiveCaloriesBurned", DAY0, 100.0, t_end_s=DAY0 + 60)
    assert not ad.push_metric("HeartRateRecord", DAY0, 60.0)  # rhr never observed for E4fit
    assert ad.unmapped["ActiveCaloriesBurned"] == 1 and ad.unmapped["HeartRateRecord"] == 1
    u = ad.update()
    assert not u.mask.any() and u.notes == ("no data",)


def test_wearable_clock_slots_need_a_timezone():
    ad = WearableAdapter("E4fit")
    t = DAY0 + 10 * HOUR
    ad.push_metric("StepsRecord", t, 600, t_end_s=t + HOUR)
    u = ad.update()
    assert not u.mask[:, u.slots.index("circadian")].any()
    assert "no tz_offset_s" in u.notes[0]
    ad.tz_offset_s = 5.5 * HOUR  # IST: the 10:00 UTC sample sits in the 15:00 local row
    u = ad.update()
    assert u.mask[-1, u.slots.index("circadian")]


def test_wearable_e2_state_window_keeps_context_layout_and_units():
    ad = WearableAdapter("E2", tz_offset_s=0.0, skin_temp_baseline_c=None)
    t0 = DAY0 + 8 * HOUR
    for k in range(3):  # 3 context bins of 5 minutes
        tk = t0 + k * 300
        ad.push_points("heart_rate", [tk + 10, tk + 100, tk + 200], [60.0, 62.0, 64.0])
        ad.push_metric("rmssd", tk + 50, 40.0 + k)
        ad.push_metric("BodyTemperatureRecord", tk + 20, 33.0)
    u = ad.update()
    assert u.shape == (24, 7)
    s = u.slots.index
    assert u.mask[-3:, s("rhr")].all() and not u.mask[:-3].any()  # D14: only the last 3 rows
    assert np.allclose(u.values[-3:, s("rhr")], 62.0)
    assert np.allclose(u.values[-3:, s("skin_temp")], 33.0)
    assert not u.mask[:, s("spo2")].any() and not u.mask[:, s("activity")].any()
    # steps cannot feed E2 activity (g)
    assert not ad.push_metric("StepsRecord", t0, 100, t_end_s=t0 + 300)
    assert ad.unmapped["StepsRecord"] == 1


def test_wearable_absolute_and_relative_skin_temp_with_baseline():
    ad = WearableAdapter("E4fit", tz_offset_s=0.0, skin_temp_baseline_c=33.0)
    t = DAY0 + 5 * HOUR
    assert ad.push_metric("BodyTemperatureRecord", t, 34.5)
    assert ad.push_metric("BodyTemperatureFahrenheit", t + HOUR, 95.0)  # 35 C
    u = ad.update()
    col = u.values[:, u.slots.index("skin_temp")]
    assert col[-2] == pytest.approx(1.5) and col[-1] == pytest.approx(2.0)
    e2 = WearableAdapter("E2", tz_offset_s=0.0, skin_temp_baseline_c=33.0)
    e2.push_metric("SkinTemperatureRecord", t, -0.5)
    assert e2.update().values[-1, e2.spec.slots.index("skin_temp")] == pytest.approx(32.5)


def test_wearable_out_of_range_values_become_missing_not_clipped():
    ad = WearableAdapter("E4fit", tz_offset_s=0.0)
    ad.push_metric("rmssd", DAY0, 900.0)  # impossible RMSSD (range 5..250 ms)
    ad.push_metric("rmssd", DAY0 + HOUR, 45.0)
    v = ad.update().values[:, 0]
    assert np.isnan(v[-2]) and v[-1] == 45.0


def test_wearable_accel_gives_activity_and_movement_var_in_g():
    ad = WearableAdapter("E1", tz_offset_s=0.0)
    n = 300 * 30  # one 5-minute bin at 30 Hz
    t = DAY0 + np.arange(n) / 30.0
    acc = np.tile([0.0, 0.0, 1.0], (n, 1))
    acc[::2, 2] = 1.2  # norm alternates 1.2 / 1.0: ENMO mean 0.1, var 0.01
    assert ad.push_accel(t, acc, unit="g") == n
    u = ad.update()
    s = u.slots.index
    assert u.values[-1, s("activity")] == pytest.approx(0.1, abs=1e-5)
    assert u.values[-1, s("movement_var")] == pytest.approx(0.01, abs=1e-5)
    ad2 = WearableAdapter("E1", tz_offset_s=0.0)
    ad2.push_accel(t, acc * 9.80665, unit="m/s2")
    assert ad2.update().values[-1, s("activity")] == pytest.approx(0.1, abs=1e-4)
    with pytest.raises(ValueError, match="wrong unit"):
        ad2.push_accel(t, acc * 9.80665, unit="g")
    e4fit = WearableAdapter("E4fit", tz_offset_s=0.0)
    assert e4fit.push_accel(t, acc) == 0 and e4fit.unmapped["Accelerometer"] == n


def test_wearable_health_connect_records():
    ad = WearableAdapter("E4fit")
    recs = [
        {
            "type": "StepsRecord",
            "startTime": "2026-03-02T08:00:00+05:30",
            "endTime": "2026-03-02T09:00:00+05:30",
            "count": 1200,
        },
        {
            "type": "HeartRateVariabilityRmssdRecord",
            "time": "2026-03-02T08:10:00+05:30",
            "heartRateVariabilityMillis": 42.0,
        },
        {
            "type": "SkinTemperatureRecord",
            "deltas": [{"time": "2026-03-02T08:20:00+05:30", "delta": {"inCelsius": -0.4}}],
        },
        {
            "type": "SleepSessionRecord",
            "startTime": "2026-03-02T07:00:00+05:30",
            "endTime": "2026-03-02T09:00:00+05:30",
            "stages": [
                {"startTime": "2026-03-02T07:00:00+05:30", "endTime": "2026-03-02T08:30:00+05:30", "stage": 5},
                {"startTime": "2026-03-02T08:30:00+05:30", "endTime": "2026-03-02T09:00:00+05:30", "stage": 1},
            ],
        },
        {
            "type": "BodyTemperatureRecord",
            "time": "2026-03-02T08:00:00+05:30",
            "temperature": {"inCelsius": 37.0},
            "measurementLocation": 4,
        },  # mouth: a core site, not skin
        {"type": "ActiveCaloriesBurnedRecord", "startTime": "2026-03-02T08:00:00Z", "endTime": "2026-03-02T09:00:00Z"},
    ]
    kept = ad.push_health_connect(recs)
    assert kept >= 5
    assert ad.tz_offset_s == 5.5 * HOUR  # learned from the records
    assert ad.unmapped["BodyTemperatureRecord"] == 1 and ad.unmapped["ActiveCaloriesBurnedRecord"] == 1
    u = ad.update(end_s=parse_end("2026-03-02T09:00:00+05:30"))
    s = u.slots.index
    assert u.values[-1, s("activity")] == pytest.approx(20.0)  # 1200 steps / 60 min
    assert u.values[-1, s("rmssd")] == pytest.approx(42.0)
    assert u.values[-1, s("skin_temp")] == pytest.approx(-0.4)
    assert u.values[-1, s("sleep_duration")] == pytest.approx(0.5)  # deep until 08:30
    assert u.values[-2, s("sleep_duration")] == pytest.approx(1.0)
    assert u.values[-1, s("circadian")] == pytest.approx((1 + np.sin(2 * np.pi * 8 / 24)) / 2, abs=1e-6)
    with pytest.raises(ValueError, match="without type"):
        ad.push_health_connect([{"time": "2026-03-02T08:00:00Z"}])


def parse_end(iso: str) -> float:
    from mtmk.deploy.ingest.wearable import parse_time

    return parse_time(iso)[0]


def test_slot_keyed_push_follows_the_protocol():
    ad = WearableAdapter("E2", tz_offset_s=0.0)
    t = DAY0 + 600
    n = ad.push(
        [
            SlotSample("rhr", t, 60.0),
            SlotSample("rmssd", t, 35.0),
            SlotSample("spo2", t, 97.0),
            SlotSample("sdnn", t, 50.0),
            SlotSample("rhr", t, float("nan")),
        ]
    )
    assert n == 2  # spo2 was never observed for E2, sdnn is not an E2 slot, NaN is missing
    assert ad.dropped["spo2"] == 1 and ad.dropped["sdnn"] == 1
    with pytest.raises(schema.SchemaError):
        ad.push([SlotSample("heart_rate", t, 60.0)])  # not a registry name
    ad.allow_untrained = True
    assert ad.push([SlotSample("spo2", t, 97.0)]) == 1
    ad.reset()
    assert not ad.update().mask.any()


# ---------------------------------------------------------------- replay
@pytest.mark.parametrize("task", DEPLOY_TASKS)
def test_replay_synthetic_windows_match_the_schema(task, tmp_path):
    rp = ReplayAdapter(task, processed_dir=tmp_path, limit=5)
    assert rp.synthetic and len(rp) == 5
    spec = schema.input_spec(profile(task).input_name)
    prof = profile(task)
    for u in rp:
        assert u.shape == (spec.steps, spec.n_channels) and u.slots == spec.slots
        assert np.array_equal(u.mask, np.isfinite(u.values))
        for slot in prof.absent_slots:
            assert not u.mask[:, spec.slots.index(slot)].any()
        if spec.fs is None:
            assert not u.mask[: spec.steps - prof.context_bins].any()
            for j, slot in enumerate(spec.slots):
                if slot in prof.trained and slot not in ingest.CLOCK_SLOTS:
                    lo, hi = schema.valid_range(slot, prof.range_unit(slot))
                    col = u.values[u.mask[:, j], j]
                    assert col.size and (col >= lo).all() and (col <= hi).all()
        else:
            assert u.mask.all()


def test_replay_is_deterministic_and_drop_slots_mask_columns(tmp_path):
    a = ReplayAdapter("E4fit", processed_dir=tmp_path, limit=3, seed=4)
    b = ReplayAdapter("E4fit", processed_dir=tmp_path, limit=3, seed=4, drop_slots=["rmssd"])
    assert np.array_equal(
        a[1].values, ReplayAdapter("E4fit", processed_dir=tmp_path, limit=3, seed=4)[1].values, equal_nan=True
    )
    assert a[1].mask[:, 0].any() and not b[1].mask[:, 0].any()
    assert np.array_equal(a[1].values[:, 1:], b[1].values[:, 1:], equal_nan=True)
    with pytest.raises(schema.SchemaError):
        ReplayAdapter("E4fit", processed_dir=tmp_path, drop_slots=["nope"])


def test_replay_overlay_cursor_and_protocol(tmp_path):
    rp = ReplayAdapter("E2", processed_dir=tmp_path, limit=4)
    assert isinstance(rp, IngestAdapter)
    base = rp.update()
    rp.seek(2)
    assert not np.array_equal(base.values, rp.update().values, equal_nan=True)
    t = DAY0 + 600
    rp.push([SlotSample("rhr", t, 71.0)])
    merged = rp.update()
    assert merged.values[-1, merged.slots.index("rhr")] == 71.0
    rp.reset()
    assert np.array_equal(rp.update().values, base.values, equal_nan=True)
    with pytest.raises(IndexError):
        rp.seek(99)


def _write_processed(tmp_path, task, n=6):
    prof = profile(task)
    X = ingest.synthesize(prof, n, seed=1)
    role = np.array(["train", "val", "test"] * (n // 3))
    np.savez(tmp_path / f"{task}.npz", X=X, y=np.zeros(n, dtype=np.int64), role=role)
    return X, role


def test_replay_loads_processed_npz_lazily_and_by_role(tmp_path):
    X, _ = _write_processed(tmp_path, "E1")
    rp = ReplayAdapter("E1", processed_dir=tmp_path, limit=2)
    assert not rp.synthetic and len(rp) == 2
    assert np.array_equal(rp[1].values, X[1], equal_nan=True)
    test = ReplayAdapter("E1", processed_dir=tmp_path, role="test", limit=None)
    assert len(test) == 2 and np.array_equal(test[1].values, X[5], equal_nan=True)
    pick = ReplayAdapter("E1", processed_dir=tmp_path, indices=[4, 0])
    assert np.array_equal(pick[0].values, X[4], equal_nan=True)
    with pytest.raises(ValueError, match="no windows"):
        ReplayAdapter("E1", processed_dir=tmp_path, role="external")


def test_replay_rejects_shape_drift(tmp_path):
    np.savez(tmp_path / "E1.npz", X=np.zeros((3, 120, 7), np.float32), role=np.array(["train"] * 3))
    with pytest.raises(ValueError, match="contract"):
        ReplayAdapter("E1", processed_dir=tmp_path)


@pytest.mark.parametrize("task", ["E1", "E2", "E4fit", "ECG12"])
def test_replay_reads_the_real_processed_windows_when_present(task):
    if not (paths.PROCESSED / f"{task}.npz").exists():
        pytest.skip("processed artifacts not built")
    rp = ReplayAdapter(task, limit=8)
    assert not rp.synthetic and len(rp) == 8
    spec = rp.spec
    assert rp[0].shape == (spec.steps, spec.n_channels)
    assert rp[0].mask.any()


def test_replay_window_round_trips_through_the_wearable_slot_path(tmp_path):
    rp = ReplayAdapter("E2", processed_dir=tmp_path, limit=2)
    u = rp[0]
    ad = WearableAdapter("E2", tz_offset_s=0.0)
    T = u.shape[0]
    t_bin = (np.arange(T) + 0.5) * rp.profile.step_s + 1_000 * 300
    samples = [
        SlotSample(slot, float(t_bin[i]), float(u.values[i, j]))
        for j, slot in enumerate(u.slots)
        for i in range(T)
        if u.mask[i, j]
    ]
    ad.push(samples)
    out = ad.update()
    assert np.allclose(out.values[:, :], u.values, equal_nan=True, atol=1e-5)


# ---------------------------------------------------------------- ECG files
def _ecg(n=1000, leads=12, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.normal(0, 0.2, (n, leads))).astype(np.float64)


def test_ecg_lead_order_follows_the_schema():
    assert ingest.LEADS == schema.input_spec("ECG12").slots == EcgFileAdapter().lead_order


def test_ecg_npy_twelve_leads_both_orientations(tmp_path):
    x = _ecg()
    np.save(tmp_path / "a.npy", x)
    np.save(tmp_path / "b.npy", x.T)
    ad = EcgFileAdapter()
    u = ad.load(tmp_path / "a.npy")
    assert u.shape == (1000, 12) and u.mask.all() and u.slots == ingest.LEADS
    assert np.allclose(u.values, x, atol=1e-6)
    assert np.allclose(ad.load(tmp_path / "b.npy").values, x, atol=1e-6)
    assert isinstance(ad, IngestAdapter) and ad.derived == ()


def test_ecg_csv_header_names_override_column_order(tmp_path):
    x = _ecg(seed=2)
    order = ["V6", "aVR", "I", "V1", "III", "II", "aVL", "V2", "aVF", "V3", "V4", "V5"]
    cols = ["Lead V6", "aVR", "I", "V1", "III", "II", "aVL", "V2", "aVF", "ECG_V3", "V4", "V5"]
    csv = tmp_path / "ecg.csv"
    lines = ["time," + ",".join(cols)]
    lines += [f"{i / 100:.2f}," + ",".join(f"{v:.6f}" for v in row) for i, row in enumerate(x)]
    csv.write_text("\n".join(lines))
    u = EcgFileAdapter().load(csv)
    for j, name in enumerate(order):
        lead = ingest.LEADS.index(name.upper())
        assert np.allclose(u.values[:, lead], x[:, j], atol=1e-5), name


def test_ecg_headerless_csv_is_schema_order(tmp_path):
    x = _ecg(seed=3)
    np.savetxt(tmp_path / "ecg.csv", x, delimiter=",", fmt="%.6f")
    u = EcgFileAdapter().load(tmp_path / "ecg.csv")
    assert np.allclose(u.values, x, atol=1e-5)


def test_ecg_eight_lead_file_derives_the_limb_leads():
    x = _ecg(leads=8, seed=4)  # I, II, V1..V6
    ad = EcgFileAdapter()
    u = ad.load_array(x)
    g = u.values
    i, ii = x[:, 0], x[:, 1]
    L = ingest.LEADS.index
    assert ad.derived == ("III", "AVR", "AVL", "AVF")
    assert np.allclose(g[:, L("III")], ii - i, atol=1e-5)
    assert np.allclose(g[:, L("AVR")], -(i + ii) / 2, atol=1e-5)
    assert np.allclose(g[:, L("AVL")], i - ii / 2, atol=1e-5)
    assert np.allclose(g[:, L("AVF")], ii - i / 2, atol=1e-5)
    assert np.allclose(g[:, L("V4")], x[:, 5], atol=1e-5)
    assert not EcgFileAdapter(derive_limb=False).load_array(x).mask[:, L("III")].any()


def test_ecg_missing_leads_are_absent_not_filled():
    x = _ecg(leads=3, seed=5)
    u = EcgFileAdapter().load_array(x, leads=["V1", "V2", "V3"])
    assert u.observed_slots == ("V1", "V2", "V3")
    assert set(u.absent_slots) == set(ingest.LEADS) - {"V1", "V2", "V3"}
    nan = _ecg(seed=6)
    nan[200:300, 4] = np.nan  # a lead dropout
    u = EcgFileAdapter().load_array(nan)
    assert not u.mask[200:300, 4].any() and u.mask[:200, 4].all() and u.mask[300:, 4].all()
    only_ii = EcgFileAdapter().load_array(_ecg(leads=1), leads=["II"])
    assert only_ii.observed_slots == ("II",)  # no I, so nothing to derive from


def test_ecg_resamples_crops_and_converts_units():
    x500 = np.tile(np.sin(2 * np.pi * 1.0 * np.arange(6000) / 500.0)[:, None], (1, 12))  # 12 s at 500 Hz, 1 mV
    u = EcgFileAdapter().load_array(x500, fs=500.0)
    assert u.shape == (1000, 12) and u.mask.all()
    ref = np.sin(2 * np.pi * 1.0 * np.arange(1000) / 100.0)
    assert np.allclose(u.values[100:900, 0], ref[100:900], atol=0.02)
    off = EcgFileAdapter().load_array(x500, fs=500.0, offset_s=0.5)
    assert np.allclose(off.values[100:900, 0], np.sin(2 * np.pi * (np.arange(1000) + 50) / 100.0)[100:900], atol=0.02)
    uv = EcgFileAdapter().load_array(_ecg(seed=7) * 1000, unit="uV")
    assert np.allclose(uv.values, _ecg(seed=7), atol=1e-5)
    mislabelled = EcgFileAdapter().load_array(_ecg(seed=7) * 1000, unit="mV")  # uV passed as mV: out of range
    assert mislabelled.mask.mean() < 0.1  # almost everything is rejected as out of range, not clipped


def test_ecg_short_and_malformed_records():
    short = _ecg(n=800)
    with pytest.raises(EcgShapeError, match="need 10 s"):
        EcgFileAdapter().load_array(short)
    u = EcgFileAdapter(allow_short=True).load_array(short)
    assert u.mask[:800].all() and not u.mask[800:].any()
    with pytest.raises(EcgShapeError, match=r"lead axis|columns"):
        EcgFileAdapter().load_array(np.zeros((1000, 5)))
    with pytest.raises(EcgShapeError, match="unknown ECG lead"):
        EcgFileAdapter().load_array(_ecg(leads=2), leads=["I", "ZZ"])
    with pytest.raises(EcgShapeError, match="duplicate"):
        EcgFileAdapter().load_array(_ecg(leads=2), leads=["I", "lead1"])
    with pytest.raises(ValueError, match="unit"):
        EcgFileAdapter().load_array(_ecg(), unit="parsecs")
    with pytest.raises(EcgShapeError, match="unsupported"):
        EcgFileAdapter().load("x.edf")


def test_ecg_single_lead_input():
    ad = EcgFileAdapter("ECG1")
    u = ad.load_array(_ecg(n=900, leads=1, seed=8))
    assert u.shape == (900, 1) and u.mask.all() and u.slots == ("lead_I_like",)
    with pytest.raises(schema.SchemaError):
        EcgFileAdapter("E1")


def test_ecg_slot_push_follows_the_protocol():
    ad = EcgFileAdapter()
    t = np.arange(1000) / 100.0
    ad.push([SlotSample("II", float(ti), 0.1) for ti in t[:50]])
    u = ad.update()
    assert u.observed_slots == ("II",) and u.mask[:50, 1].all() and not u.mask[50:, 1].any()
