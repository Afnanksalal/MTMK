"""Wearanize+ OA adapter: parsing, zero-padding handling, alignment, label mapping."""

import json

import numpy as np
import pytest

from mtmk import config, schema
from mtmk.adapters import wearanize as W
from mtmk.adapters import wearanize_scores as WS

from .conftest import require

TASK = config.load("E1")
HR_HZ = 1.1  # 66 bpm


def _bvp(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * W.BVP_FS)) / W.BVP_FS
    return 50.0 * np.sin(2 * np.pi * HR_HZ * t) + 0.5


def _acc(seconds: float, wiggle: float = 0.0) -> np.ndarray:
    n = int(seconds * W.ACC_FS)
    rng = np.random.default_rng(0)
    a = np.zeros((n, 3))
    a[:, 2] = W.E4_ACC_COUNTS_PER_G + wiggle * rng.standard_normal(n)
    return a


def test_subject_of_night_id():
    assert W.subject_of("Sub007s1") == "Sub007"
    assert W.subject_of("Sub100s2") == "Sub100"
    with pytest.raises(ValueError):
        W.subject_of("night7")


def test_epoch_classes_aasm_four_class():
    codes = W.epoch_classes(np.array([-1, 0, 1, 2, 3, 4, 9], dtype=np.int8))
    assert codes.tolist() == [-1, 0, 1, 1, 2, 3, -1]


def test_psg_start_hour_reads_local_wall_clock():
    meta = {"devices": {W.PSG_DEVICE: {"SignalStartDateTime": {"C3": "2023-10-23 22:48:01"}}}}
    assert W.psg_start_hour(meta) == pytest.approx(22 + 48 / 60 + 1 / 3600)
    assert np.isnan(W.psg_start_hour({"devices": {W.PSG_DEVICE: {"SignalStartDateTime": {"C3": "Unreliable"}}}}))
    assert np.isnan(W.psg_start_hour({"devices": {}}))


def test_clean_acc_converts_counts_and_blanks_zero_triplets():
    raw = np.array([[0, 0, 64], [0, 0, 0], [32, 0, 0]], dtype=np.float32)
    g = W.clean_acc(raw)
    assert g[0, 2] == pytest.approx(1.0)
    assert np.isnan(g[1]).all()
    assert g[2, 0] == pytest.approx(0.5)


def test_clean_bvp_blanks_long_zero_runs_only():
    x = np.ones(1000)
    x[100:110] = 0.0  # a zero crossing-sized run stays
    x[300 : 300 + int(W.BVP_FS) + 1] = 0.0  # padding-sized run goes
    out = W.clean_bvp(x)
    assert np.isfinite(out[100:110]).all()
    assert np.isnan(out[300 : 300 + int(W.BVP_FS) + 1]).all()
    assert np.isfinite(out[:300]).all()


def test_temp_bins_drop_zeros_and_spikes():
    step, nb = 300.0, 3
    t = np.full(int(nb * step * W.TEMP_FS), 34.0)
    t[: int(300 * W.TEMP_FS)] = 0.0  # padding before the E4 started
    t[int(600 * W.TEMP_FS) + 40 : int(600 * W.TEMP_FS) + 80] = 39.0  # one minute, jump of 5 degC
    out = W.temp_bins(W.clean_temp(t), step, nb)
    assert np.isnan(out[0])
    assert out[1] == pytest.approx(34.0)
    assert out[2] == pytest.approx(34.0)  # spike minutes dropped, 3 of 5 minutes remain


def test_night_series_slots_ranges_and_late_start_is_nan_not_shifted():
    nb = 6
    secs = nb * 300
    acc = _acc(secs, wiggle=2.0)
    bvp = _bvp(secs)
    temp = np.full(int(secs * W.TEMP_FS), 33.5)
    pad = 600  # E4 only started 10 min after the PSG: first two bins are zero padding
    acc[: int(pad * W.ACC_FS)] = 0.0
    bvp[: int(pad * W.BVP_FS)] = 0.0
    temp[: int(pad * W.TEMP_FS)] = 0.0
    s = W.night_series(TASK, W.clean_acc(acc), W.clean_bvp(bvp), W.clean_temp(temp), 23.0, nb)
    sl = TASK.spec.slots
    for slot in ("rhr", "activity", "movement_var", "skin_temp"):
        col = s[:, sl.index(slot)]
        assert np.isnan(col[:2]).all(), slot
        assert np.isfinite(col[2:]).all(), slot
    assert np.nanmedian(s[2:, sl.index("rhr")]) == pytest.approx(HR_HZ * 60, abs=1.0)
    assert np.isnan(s[:, sl.index("rmssd")]).all() and np.isnan(s[:, sl.index("sdnn")]).all()
    assert np.isnan(s[:, sl.index("resp_proxy")]).all()
    tod = s[:, sl.index("tod_sin")]
    assert tod[0] == pytest.approx(np.sin(2 * np.pi * (23.0 + 150 / 3600) / 24), abs=1e-6)
    lo, hi = schema.valid_range("movement_var")
    assert lo <= np.nanmin(s[:, sl.index("movement_var")]) and np.nanmax(s[:, sl.index("movement_var")]) <= hi


def test_night_series_short_e4_leaves_tail_nan():
    nb = 4
    full = nb * 300
    short = 2 * 300
    s = W.night_series(
        TASK,
        W.clean_acc(_acc(short, 2.0)),
        W.clean_bvp(_bvp(short)),
        W.clean_temp(np.full(int(short * W.TEMP_FS), 33.0)),
        float("nan"),
        int(full / 300),
    )
    sl = TASK.spec.slots
    assert np.isfinite(s[:2, sl.index("activity")]).all()
    assert np.isnan(s[2:, sl.index("activity")]).all()
    assert np.isnan(s[:, sl.index("tod_sin")]).all()


@pytest.fixture
def fake_root(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "root", lambda: tmp_path)
    monkeypatch.setattr(WS, "root", lambda: tmp_path)
    return tmp_path


def _write_night(root, night, with_e4, stages, score_in_night=True, secs=None):
    n_ep = len(stages)
    secs = n_ep * 30 if secs is None else secs
    meta = {
        "night": night,
        "has_e4": with_e4,
        "devices": {W.PSG_DEVICE: {"SignalStartDateTime": {"C3": "2024-01-10 23:00:00"}}},
    }
    (root / f"{night}.json").write_text(json.dumps(meta))
    arrays = {}
    if with_e4:
        acc = _acc(secs, wiggle=1.0)
        arrays.update(
            e4_ACCX=acc[:, 0].astype(np.float32),
            e4_ACCY=acc[:, 1].astype(np.float32),
            e4_ACCZ=acc[:, 2].astype(np.float32),
            e4_BVP=_bvp(secs).astype(np.float32),
            e4_TEMP=np.full(int(secs * W.TEMP_FS), 33.0, dtype=np.float32),
            e4_HR=np.full(int(secs), 66.0, dtype=np.float32),
        )
    if score_in_night:
        arrays["score_ManualScores1"] = np.asarray(stages, dtype=np.int8)
    np.savez(root / f"{night}.npz", **arrays)


def _long_stages():
    return [0] * 40 + [2] * 200 + [3] * 200 + [4] * 200 + [2] * 120 + [0] * 40  # 800 epochs = 6.7 h


def test_samples_subject_with_and_without_e4(fake_root):
    _write_night(fake_root, "Sub001s1", False, _long_stages())
    _write_night(fake_root, "Sub002s1", True, _long_stages())
    assert W.subjects() == ["Sub002"]
    assert W.samples(TASK, "Sub001") == []
    out = W.samples(TASK, "Sub002")
    assert out
    assert {int(s.y) for s in out} == {0, 1, 2, 3}
    for s in out:
        assert s.x.shape == (TASK.spec.steps, TASK.spec.n_channels)
        assert s.x.dtype == np.float32
        assert s.record == "Sub002s1"


def test_short_nights_are_dropped(fake_root):
    _write_night(fake_root, "Sub003s1", True, [2] * 400)  # 3.3 h < MIN_NIGHT_H
    assert W.samples(TASK, "Sub003") == []


def test_scores_fall_back_to_sidecar_and_missing_is_loud(fake_root):
    _write_night(fake_root, "Sub004s1", True, _long_stages(), score_in_night=False)
    with pytest.raises(FileNotFoundError, match="wearanize_scores"):
        W.samples(TASK, "Sub004")
    np.savez(WS.sidecar("Sub004s1"), ManualScores1=np.asarray(_long_stages(), dtype=np.int8))
    assert W.samples(TASK, "Sub004")


@pytest.mark.data
def test_real_data_contract():
    require("wearanize")
    subs = W.subjects()
    if not subs:
        pytest.skip("no extracted Wearanize nights with an E4")
    done = [s for s in subs if WS.sidecar(f"{s}s1").exists()][:2]
    if not done:
        pytest.skip("no score sidecars yet (python -m mtmk.adapters.wearanize_scores)")
    out = [smp for s in done for smp in W.samples(TASK, s)]
    assert out
    X = np.stack([s.x for s in out])
    assert X.shape[1:] == (TASK.spec.steps, TASK.spec.n_channels)
    for j, slot in enumerate(TASK.spec.slots):
        v = X[:, :, j]
        v = v[np.isfinite(v)]
        if len(v):
            lo, hi = schema.valid_range(schema.channel_for_slot(TASK.spec, slot).name, TASK.units.get(slot))
            assert lo - 1e-6 <= v.min() and v.max() <= hi + 1e-6, slot
    sl = TASK.spec.slots
    for slot in ("rhr", "activity", "movement_var", "skin_temp", "tod_sin"):
        assert np.isfinite(X[:, :, sl.index(slot)]).any(), slot
    for slot in ("rmssd", "sdnn", "resp_proxy"):
        assert np.isnan(X[:, :, sl.index(slot)]).all(), slot
    assert all(0 <= int(s.y) < len(TASK.classes) for s in out)
