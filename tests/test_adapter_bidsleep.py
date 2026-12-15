"""BIDSleep adapter: unit tests on tiny fixtures plus a real-data contract test."""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from mtmk import config, schema
from mtmk.adapters import bidsleep

from .conftest import need

TASK = config.load("E1")
START = "2021-12-11 23:34:23"  # EST, UTC-5
START_UNIX = 1639283663.0  # 2021-12-12 04:34:23 UTC
N_EPOCHS = 600  # 5 h, above the 4 h minimum


def _write_night(d, codes, start=START, hr_gap=None, acc_gap=None, g=1.0):
    d.mkdir(parents=True)
    savemat(
        d / "labels.mat",
        {
            "expert_label": np.asarray(codes, dtype=np.uint8)[None, :],
            # the raw automated scoring differs everywhere; the adapter must not read it
            "dreem_label": np.full((1, len(codes)), 5, dtype=np.uint8),
            "recStart": np.array([start]),
        },
    )
    dur = len(codes) * 30.0
    t_hr = START_UNIX + np.arange(0, dur, 5.0)
    if hr_gap:
        t_hr = t_hr[(t_hr < START_UNIX + hr_gap[0]) | (t_hr >= START_UNIX + hr_gap[1])]
    pd.DataFrame({"t": t_hr, "hr": 60.0}).to_csv(d / "hr.csv", header=False, index=False)
    t_acc = START_UNIX + np.arange(0, dur, 0.1)  # 10 Hz is enough for the fixture; min count is set below
    if acc_gap:
        t_acc = t_acc[(t_acc < START_UNIX + acc_gap[0]) | (t_acc >= START_UNIX + acc_gap[1])]
    pd.DataFrame({"Timestamp": t_acc, "x": 0.0, "y": 0.0, "z": g}).to_csv(d / "motion.csv", index=False)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    monkeypatch.setattr(bidsleep, "root", lambda: tmp_path)
    monkeypatch.setattr(bidsleep, "ACC_MIN_PER_BIN", 1500)  # 10 Hz fixture: half of a 5-min bin
    return tmp_path


def _codes(n=N_EPOCHS):
    # 0 wake, then 1/2 light, 3 deep, 4 REM in blocks of 10 epochs (one 5-min bin = 10 epochs)
    pattern = [0, 2, 3, 4, 1]
    return np.repeat(pattern * (n // 50 + 1), 10)[:n]


def test_label_mapping_and_start_time(fake):
    codes = _codes()
    codes[:10] = 5  # unscored
    _write_night(fake / "Bidslab01" / "1", codes)
    t0, out = bidsleep.read_labels(fake / "Bidslab01" / "1" / "labels.mat")
    assert t0 == START_UNIX
    assert (out[:10] == -1).all()
    # blocks after the unscored one: N2 -> light, N3 -> deep, REM
    assert list(out[10:20]) == [1] * 10 and list(out[20:30]) == [2] * 10 and list(out[30:40]) == [3] * 10


def test_dst_is_resolved_with_local_zone():
    # 2021-07-01 12:00 EDT = 16:00 UTC; local hour must be 12, not 11.
    t = datetime(2021, 7, 1, 16, 0, 0).replace(tzinfo=bidsleep.ZoneInfo("UTC")).timestamp()
    assert bidsleep.clock_hours(np.array([t]))[0] == pytest.approx(12.0)


def test_samples_alignment_and_units(fake):
    _write_night(fake / "Bidslab01" / "1", _codes())
    ss = bidsleep.samples(TASK, "Bidslab01")
    assert ss
    assert {s.record for s in ss} == {"Bidslab01/1"}
    sl = TASK.spec.slots
    x = np.stack([s.x for s in ss])
    assert np.nanmax(np.abs(x[:, :, sl.index("rhr")] - 60.0)) < 1e-4
    assert np.nanmax(x[:, :, sl.index("activity")]) < 1e-6  # |a| = 1 g -> ENMO 0
    assert np.nanmax(x[:, :, sl.index("movement_var")]) < 1e-9
    for slot in ("rmssd", "sdnn", "skin_temp", "resp_proxy"):
        assert np.isnan(x[:, :, sl.index(slot)]).all()
    # tod_sin at the last bin of the first window: bin index 23, centre = t0 + 23.5 * 300 s
    first = ss[0]
    hour = bidsleep.clock_hours(np.array([START_UNIX + 23.5 * 300]))[0]
    assert first.x[-1, sl.index("tod_sin")] == pytest.approx(np.sin(2 * np.pi * hour / 24), abs=1e-5)
    # label of the first window is the majority label of bin 23 (epochs 230..239)
    assert int(first.y) == bidsleep.STAGE_MAP[int(_codes()[235])]


def test_gaps_stay_nan(fake):
    _write_night(fake / "Bidslab01" / "1", _codes(), hr_gap=(3000, 6000), acc_gap=(9000, 12000))
    rep = bidsleep.night_report(TASK, "Bidslab01", "1")
    assert rep["coverage"]["rhr"] < 1.0 and rep["coverage"]["activity"] < 1.0
    ss = bidsleep.samples(TASK, "Bidslab01")
    sl = TASK.spec.slots
    x = np.stack([s.x for s in ss])
    assert np.isnan(x[:, :, sl.index("rhr")]).any()
    assert np.isnan(x[:, :, sl.index("activity")]).any()


def test_short_night_excluded(fake):
    _write_night(fake / "Bidslab01" / "1", _codes(300))  # 2.5 h
    assert bidsleep.samples(TASK, "Bidslab01") == []
    assert bidsleep.night_report(TASK, "Bidslab01", "1")["long_enough"] is False


def test_subject_is_person_and_nights_ordered(fake):
    for n in ("2", "10", "1"):
        _write_night(fake / "Bidslab07" / n, _codes())
    (fake / "Bidslab08" / "1").mkdir(parents=True)  # incomplete night folder: ignored
    assert bidsleep.subjects() == ["Bidslab07"]
    assert bidsleep.nights("Bidslab07") == ["1", "2", "10"]
    assert {s.record for s in bidsleep.samples(TASK, "Bidslab07")} == {f"Bidslab07/{n}" for n in ("1", "2", "10")}


def test_wrong_acceleration_unit_is_rejected(fake):
    _write_night(fake / "Bidslab01" / "1", _codes(), g=9.81)  # m/s^2 instead of g
    with pytest.raises(ValueError, match="wrong unit"):
        bidsleep.samples(TASK, "Bidslab01")


@pytest.mark.data
@need("bidsleep")
def test_real_data_contract():
    subs = bidsleep.subjects()
    assert subs
    got = []
    for s in subs[:2]:
        got.extend(bidsleep.samples(TASK, s))
    assert got
    spec = TASK.spec
    for smp in got:
        assert smp.x.shape == (spec.steps, spec.n_channels) and smp.x.dtype == np.float32
        assert 0 <= int(smp.y) < len(TASK.classes)
        assert "/" in smp.record
    X = np.stack([s.x for s in got])
    for j, slot in enumerate(spec.slots):
        v = X[:, :, j]
        v = v[np.isfinite(v)]
        if len(v):
            lo, hi = schema.valid_range(schema.channel_for_slot(spec, slot).name, TASK.units.get(slot))
            assert lo - 1e-6 <= v.min() and v.max() <= hi + 1e-6, slot
