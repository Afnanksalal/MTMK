"""Stress-Predict adapter: parsing, label construction and a real-data contract test."""

import datetime as dt

import numpy as np
import pytest

from mtmk import config, schema
from mtmk.adapters import stress_predict as sp

from .conftest import require

DAY = dt.date(2022, 2, 14)
T = dt.time


def _row(pairs, sid="S99"):
    flat = [x for p in pairs for x in p]
    return (sid, T(9, 0), T(10, 0), 1, *flat, "Day 2", dt.datetime(2022, 2, 14))


def _pairs():
    """Ten (start, end) pairs in protocol order, one minute apart per boundary."""
    marks = [
        (9, 0, 9, 5),  # consent
        (9, 10, 9, 20),  # baseline
        (9, 23, 9, 29),  # stroop
        (9, 29, 9, 34),  # relax1
        (9, 34, 9, 44),  # interview
        (9, 44, 9, 49),  # relax2
        (9, 49, 9, 51),  # hyperventilation
        (9, 51, 9, 56),  # relax3
        (9, 56, 10, 1),  # questionnaire
        (10, 1, 10, 6),  # relax4
    ]
    return [(T(a, b), T(c, d)) for a, b, c, d in marks]


def test_to_epoch_handles_12h_clock_and_utc_in_winter():
    base = dt.datetime(2022, 2, 14, tzinfo=dt.UTC).timestamp()
    assert sp.to_epoch(DAY, T(9, 30)) == base + 9.5 * 3600
    assert sp.to_epoch(DAY, T(1, 5)) == base + 13 * 3600 + 5 * 60
    assert sp.to_epoch(DAY, T(12, 55)) == base + 12 * 3600 + 55 * 60


def test_parse_log_row_names_all_segments():
    sid, seg = sp.parse_log_row(_row(_pairs()))
    assert sid == "S99"
    assert tuple(seg) == sp.SEGMENTS
    assert seg["stroop"][1] - seg["stroop"][0] == 6 * 60


def test_parse_log_row_skips_missing_pairs():
    pairs = _pairs()
    pairs[8] = (None, None)
    _, seg = sp.parse_log_row(_row(pairs))
    assert "questionnaire" not in seg
    assert "relax4" in seg


def test_refine_uses_close_tags_and_ignores_far_ones():
    _, seg = sp.parse_log_row(_row(_pairs()))
    stroop0 = seg["stroop"][0]
    tags = np.array([stroop0 + 20, seg["stroop"][1] + 90, seg["interview"][0] + sp.TAG_TOLERANCE_S + 60])
    out = sp.refine_with_tags(seg, tags)
    assert out["stroop"][0] == stroop0 + 20
    assert out["stroop"][1] == seg["stroop"][1] + 90
    assert out["interview"][0] == seg["interview"][0]  # tag too far: logged time kept
    assert out["relax1"] == (out["stroop"][1], out["interview"][0])  # rest follows the task boundary


def test_refine_never_reuses_or_reorders_tags():
    _, seg = sp.parse_log_row(_row(_pairs()))
    one = seg["stroop"][1] + 10
    out = sp.refine_with_tags(seg, np.array([one]))
    assert out["stroop"][1] == one
    assert out["interview"][0] == seg["interview"][0]


def test_second_labels_classes_and_ignored_periods():
    _, seg = sp.parse_log_row(_row(_pairs()))
    start = seg["consent"][0]
    sec = sp.second_labels(seg, start, 70 * 60)
    at = lambda h, m: sec[int(sp.to_epoch(DAY, T(h, m)) - start)]  # noqa: E731
    assert at(9, 2) == -1  # consent
    assert at(9, 15) == 0  # baseline
    assert at(9, 25) == 1  # stroop
    assert at(9, 31) == 0  # relax
    assert at(9, 40) == 1  # interview
    assert at(9, 50) == 1  # hyperventilation
    assert at(9, 53) == 0  # relax
    assert at(9, 58) == -1  # questionnaire
    assert at(10, 3) == 0  # final relax
    assert at(9, 21) == -1  # gap between baseline and stroop


def test_second_labels_clip_to_recording():
    _, seg = sp.parse_log_row(_row(_pairs()))
    start = seg["stroop"][0] + 60
    sec = sp.second_labels(seg, start, 120)
    assert len(sec) == 120
    assert (sec == 1).all()


def test_minute_labels_need_half_a_minute():
    sec = np.full(180, -1, dtype=np.int64)
    sec[0:29] = 1  # 29 s: no label
    sec[60:120] = 0
    sec[120:150] = 1  # exactly 30 s
    assert sp.minute_labels(sec).tolist() == [-1, 0, 1]


def test_windows_follow_label_rule_and_nan_is_kept():
    task = config.load("E2")
    n_min = 40
    labels = np.full(n_min, -1, dtype=np.int64)
    labels[10:20] = 0
    labels[20:30] = 1
    fs, n = 32.0, 40 * 60 * 32
    acc = np.zeros((n, 3))
    acc[:, 2] = 1.0
    temp = np.full(40 * 60 * 4, 33.0)
    ibi_t = np.arange(0.0, 40 * 60.0, 0.8)
    ibi = np.full(len(ibi_t), 0.8)
    ibi[::7] = 0.8
    out = sp.windows(task, acc, fs, temp, 4.0, ibi_t, ibi, labels, record="S99")
    ys = [int(s.y) for s in out]
    assert set(ys) == {0, 1}
    spec = task.spec
    assert all(s.x.shape == (spec.steps, spec.n_channels) for s in out)
    sl = spec.slots
    assert all(np.isnan(s.x[:, sl.index("spo2")]).all() for s in out)
    assert all(np.isfinite(s.x[-1, sl.index("skin_temp")]) for s in out)


@pytest.mark.data
def test_real_data_labels_match_authors_and_contract():
    require("stress-predict", "Raw_data", "S05", "ACC.csv")
    require("stress-predict", "Processed_data", "Time_logs.xlsx")
    import pandas as pd

    from mtmk.io import e4

    assert len(sp.subjects()) == 35
    ref = pd.read_csv(sp.root() / "Processed_data" / "Improved_All_Combined_hr_rsp_binary.csv")
    for sid in ("S05", "S12", "S21"):
        acc = e4.read_signal((sp.root() / "Raw_data" / sid / "ACC.csv").read_text())
        dur = int(len(acc.data) / acc.fs)
        sec = sp.labels_for(sid, acc.start, dur)
        g = ref[ref.Participant == int(sid[1:])]
        idx = (g["Time(sec)"].to_numpy() - acc.start).astype(int)
        keep = (idx >= 0) & (idx < dur)
        mine, theirs = sec[idx[keep]], g.Label.to_numpy()[keep]
        lab = mine >= 0
        assert lab.sum() > 1000
        assert (mine[lab] == theirs[lab]).mean() > 0.995
        assert ((theirs == 1) & (mine == 1)).sum() > 0.97 * (theirs == 1).sum()

    task = config.load("E2")
    got = sp.samples(task, "S05")
    assert got
    assert {int(s.y) for s in got} == {0, 1}
    X = np.stack([s.x for s in got])
    assert X.shape[1:] == (task.spec.steps, task.spec.n_channels)
    for j, slot in enumerate(task.spec.slots):
        v = X[:, :, j]
        v = v[np.isfinite(v)]
        if len(v):
            lo, hi = schema.valid_range(schema.channel_for_slot(task.spec, slot).name, task.units.get(slot))
            assert lo - 1e-6 <= v.min() and v.max() <= hi + 1e-6, slot
