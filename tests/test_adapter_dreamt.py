"""DREAMT adapter. Unit tests use synthetic frames that only exercise parsing, alignment and
NaN handling (they are not evidence); the contract test needs the downloaded data."""

import numpy as np
import pandas as pd
import pytest

from mtmk import config, schema
from mtmk.adapters import dreamt

from .conftest import require

FS = dreamt.FS
TASK = config.load("E1")
SL = TASK.spec.slots


def held_ibi(n: int, beats: list[tuple[float, float]]) -> np.ndarray:
    """IBI held on the grid; each (time s, ibi s) starts at the grid sample of its time."""
    x = np.full(n, np.nan)
    for t, v in beats:
        x[int(round(t * FS)) :] = v
    return x


def frame(seconds: float, stages: list[tuple[float, str]], ibi=None, acc_g=(0.0, 0.0, 1.0), temp=33.0) -> pd.DataFrame:
    n = int(seconds * FS)
    stage = np.empty(n, dtype=object)
    stage[:] = dreamt.PREP_LABEL
    for t0, name in stages:
        stage[int(round(t0 * FS)) :] = name
    return pd.DataFrame(
        {
            "TIMESTAMP": np.arange(n) / FS,
            "IBI": np.full(n, np.nan) if ibi is None else ibi,
            "TEMP": np.full(n, temp),
            "ACC_X": acc_g[0] * dreamt.ACC_DIVISOR,
            "ACC_Y": acc_g[1] * dreamt.ACC_DIVISOR,
            "ACC_Z": acc_g[2] * dreamt.ACC_DIVISOR,
            "Sleep_Stage": pd.Categorical(stage),
        }
    )


def alternating_beats(start: float, stop: float, ibis=(0.8, 0.85)) -> list[tuple[float, float]]:
    """Beats whose intervals alternate, so successive differences are known and held values change."""
    out, t, k = [], start, 0
    while t < stop:
        out.append((t, ibis[k % 2]))
        t += ibis[(k + 1) % 2]
        k += 1
    return out


def test_ibi_units():
    assert np.allclose(dreamt.ibi_to_seconds(np.array([0.8, np.nan, 0.9])), [0.8, np.nan, 0.9], equal_nan=True)
    assert np.allclose(dreamt.ibi_to_seconds(np.array([800.0, 900.0])), [0.8, 0.9])
    with pytest.raises(ValueError):
        dreamt.ibi_to_seconds(np.array([50.0, 60.0]))


def test_beats_equal_pair_is_split():
    # beats close intervals 0.8 (at 1.0), 0.8 (at 1.8, equal so the held value does not change), 0.9 (at 2.7)
    t = np.arange(20 * FS) / FS
    x = held_ibi(len(t), [(1.0, 0.8), (2.7, 0.9)])
    bt, bi = dreamt.beats_from_held_ibi(t, x)
    assert np.allclose(bt, [1.0, 1.8, 2.7], atol=1 / FS)  # the held value changes on the next grid sample
    assert list(np.round(bi, 3)) == [0.8, 0.8, 0.9]


def test_beats_leading_nan_and_empty():
    t = np.arange(10 * FS) / FS
    x = np.full(len(t), np.nan)
    bt, bi = dreamt.beats_from_held_ibi(t, x)
    assert len(bt) == 0 and len(bi) == 0
    bt, bi = dreamt.beats_from_held_ibi(t[:0], x[:0])
    assert len(bt) == 0


def test_beats_gap_keeps_only_first_beat():
    t = np.arange(60 * FS) / FS
    x = held_ibi(len(t), [(2.0, 0.8), (30.0, 0.85)])  # 28 s gap after the first beat
    bt, bi = dreamt.beats_from_held_ibi(t, x)
    assert list(np.round(bt, 3)) == [2.0, 30.0]
    assert list(np.round(bi, 3)) == [0.8, 0.85]


def test_epoch_grid_starts_after_preparation():
    # 100 s of P, 3 epochs W, one Missing, one N2, then N3, R, N1
    fr = frame(
        100 + 8 * 30,
        [(100, "W"), (190, "Missing"), (220, "N2"), (250, "N3"), (280, "R"), (310, "N1")],
    )
    t, c = dreamt.epoch_labels(fr["Sleep_Stage"])
    assert list(c) == [0, 0, 0, -1, 1, 2, 3, 1]
    assert np.allclose(t[:2], [115.0, 145.0])


def test_epoch_labels_all_preparation():
    t, c = dreamt.epoch_labels(frame(60, []).Sleep_Stage)
    assert len(t) == 0 and len(c) == 0


def test_night_columns_units_and_nan_slots():
    secs = 1800.0
    fr = frame(secs, [(0, "W")], ibi=held_ibi(int(secs * FS), alternating_beats(0.0, secs)), temp=33.2)
    ser, lab, _ = dreamt.night(TASK, fr, "syn")
    assert ser.shape == (6, TASK.spec.n_channels)
    assert np.allclose(ser[:, SL.index("rhr")], 60 / 0.825, atol=3.0)
    assert np.allclose(ser[:, SL.index("rmssd")], 50.0, atol=2.0)  # |0.85 - 0.8| s between neighbours
    assert np.allclose(ser[:, SL.index("sdnn")], 25.0, atol=2.0)
    assert np.allclose(ser[:, SL.index("activity")], 0.0, atol=1e-6)  # 1 g at rest -> ENMO 0
    assert np.allclose(ser[:, SL.index("movement_var")], 0.0, atol=1e-9)
    assert np.allclose(ser[:, SL.index("skin_temp")], 33.2, atol=0.01)
    assert np.isnan(ser[:, SL.index("resp_proxy")]).all()
    assert np.isnan(ser[:, SL.index("tod_sin")]).all()
    assert list(lab[:5]) == [0] * 5


def test_acc_unit_is_counts_per_64g():
    # 1.5 g norm along z -> ENMO 0.5 g only if counts are divided by 64
    fr = frame(1800, [(0, "W")], acc_g=(0.0, 0.0, 1.5))
    with pytest.raises(ValueError):
        dreamt.night(TASK, fr, "syn")  # median magnitude 1.5 g fails the unit guard
    fr = frame(1800, [(0, "W")], acc_g=(0.0, 0.0, 1.05))
    ser, _, _ = dreamt.night(TASK, fr, "syn")
    assert np.allclose(ser[:, SL.index("activity")], 0.05, atol=1e-3)


def test_missing_sensor_data_stays_nan():
    fr = frame(1800, [(0, "W")])  # no IBI at all
    fr.loc[:, "TEMP"] = np.nan
    ser, _, _ = dreamt.night(TASK, fr, "syn")
    for slot in ("rhr", "rmssd", "sdnn", "skin_temp"):
        assert np.isnan(ser[:, SL.index(slot)]).all()


def test_irregular_timestamp_is_rejected():
    fr = frame(600, [(0, "W")])
    fr.loc[1000:, "TIMESTAMP"] += 0.5
    with pytest.raises(ValueError):
        dreamt.night(TASK, fr, "syn")


def test_no_scored_epochs_gives_none():
    assert dreamt.night(TASK, frame(600, []), "syn") is None


def test_samples_from_csv(tmp_path, monkeypatch):
    d = tmp_path / "data_64Hz"
    d.mkdir()
    secs = 4.2 * 3600
    fr = frame(secs, [(60, "W"), (7200, "N2"), (9000, "N3"), (11000, "R"), (13000, "W")])
    fr.insert(1, "BVP", 0.0)
    fr.to_csv(d / "S001_whole_df.csv", index=False)
    short = frame(1800, [(0, "W")])
    short.to_csv(d / "S002_whole_df.csv", index=False)
    monkeypatch.setattr(dreamt, "root", lambda: d)
    assert dreamt.subjects() == ["S001", "S002"]
    out = dreamt.samples(TASK, "S001")
    assert out and {int(s.y) for s in out} == {0, 1, 2, 3}
    assert all(s.record == "S001" and s.x.shape == (TASK.spec.steps, TASK.spec.n_channels) for s in out)
    assert dreamt.samples(TASK, "S002") == []  # shorter than the 4 h minimum night


@pytest.mark.data
def test_real_subject_respects_contract():
    require("dreamt", "data_64Hz")
    subs = dreamt.subjects()
    assert subs
    out = []
    for s in subs[:3]:
        out.extend(dreamt.samples(TASK, s))
    spec = TASK.spec
    if not out:
        pytest.skip("none of the first three DREAMT subjects has a long enough scored night")
    for smp in out:
        assert smp.x.shape == (spec.steps, spec.n_channels) and smp.x.dtype == np.float32
        assert 0 <= int(smp.y) < len(TASK.classes)
        assert np.isfinite(smp.x).any()
    X = np.stack([s.x for s in out])
    assert np.isnan(X[:, :, SL.index("resp_proxy")]).all() and np.isnan(X[:, :, SL.index("tod_sin")]).all()
    for j, slot in enumerate(SL):
        v = X[:, :, j]
        v = v[np.isfinite(v)]
        if len(v):
            lo, hi = schema.valid_range(schema.channel_for_slot(spec, slot).name, TASK.units.get(slot))
            assert lo - 1e-6 <= v.min() and v.max() <= hi + 1e-6, slot
