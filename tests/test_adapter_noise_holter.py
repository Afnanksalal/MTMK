"""Noise Holter adapter: header parsing, windowing, label rows and a real-data contract test."""

import numpy as np
import pytest
import wfdb

from mtmk import config
from mtmk.adapters import noise_holter as nh

from .conftest import require

FS = 200


def _write(root, name, seconds, comment, leads=("A", "B"), amp=1.0):
    t = np.arange(seconds * FS) / FS
    sig = np.stack([amp * np.sin(2 * np.pi * (1.0 + i) * t) for i in range(len(leads))], axis=1)
    wfdb.wrsamp(
        name,
        fs=FS,
        units=["mV"] * len(leads),
        sig_name=list(leads),
        p_signal=sig,
        fmt=["16"] * len(leads),
        write_dir=str(root),
        comments=[comment],
    )


@pytest.fixture
def fake(tmp_path, monkeypatch):
    root = tmp_path / "wfdb_files"
    root.mkdir()
    _write(root, "001-001", 20, "CLASS:Clean | NOISE:None | EVENTS:None")
    _write(root, "001-002", 8, "CLASS:N1 | NOISE:Mid Frequency | EVENTS:SVPB")  # shorter than 9 s
    _write(root, "002-001", 19, "CLASS:N2 | NOISE:High Frequency | EVENTS:A. Fib. | VPB", leads=("B",))
    _write(root, "002-002", 30, "CLASS:N2 | NOISE:Baseline Wander | EVENTS:None", amp=12.0)  # beyond +-10 mV
    monkeypatch.setattr(nh, "root", lambda: root)
    nh._segments.cache_clear()
    yield root
    nh._segments.cache_clear()


def test_parse_comment_splits_only_the_first_two_separators():
    q, n, e = nh.parse_comment("CLASS:N2 | NOISE:Mid Frequency | EVENTS:A. Fib. | MB | SVPB")
    assert (q, n) == (2, nh.NOISE["Mid Frequency"])
    assert e == ("A. Fib.", "MB", "SVPB")
    assert nh.parse_comment("# CLASS:Clean | NOISE:None | EVENTS:None") == (0, 0, ("None",))


def test_parse_comment_rejects_unknown_class_or_noise():
    with pytest.raises(KeyError):
        nh.parse_comment("CLASS:N3 | NOISE:None | EVENTS:None")
    with pytest.raises(KeyError):
        nh.parse_comment("CLASS:N1 | NOISE:Sunspots | EVENTS:None")


def test_label_row_columns():
    row = nh.label_row(2, nh.NOISE["High Frequency"], "B", 1, ("A. Fib.", "VPB"))
    assert dict(zip(nh.LABEL_COLUMNS, row.tolist(), strict=True)) == {
        "quality": 2,
        "noise_type": 3,
        "lead": 1,
        "n_leads": 1,
        "af": 1,
        "any_event": 1,
    }
    assert nh.label_row(0, 0, "A", 2, ("None",)).tolist() == [0, 0, 0, 2, 0, 0]


def test_windows_are_disjoint_and_drop_the_remainder():
    w = nh.windows(np.arange(2000.0), 900)
    assert [s for s, _ in w] == [0, 900]
    assert nh.windows(np.arange(899.0), 900) == []


def test_subjects_are_patients(fake):
    assert nh.subjects() == ["001", "002"]


def test_samples_follow_the_ecg1_contract(fake):
    task = config.load("ECG1")
    s1 = nh.samples(task, "001")
    # 20 s -> 2 windows per lead, two leads; the 8 s segment gives nothing
    assert len(s1) == 4
    assert {s.record for s in s1} == {"001-001:A", "001-001:B"}
    for s in s1:
        assert s.x.shape == (900, 1) and s.x.dtype == np.float32 and np.isfinite(s.x).all()
        assert s.y.tolist()[:4] == [0, 0, 0 if s.record.endswith("A") else 1, 2]


def test_single_lead_segment_keeps_its_lead_and_events(fake):
    task = config.load("ECG1")
    s2 = [s for s in nh.samples(task, "002") if s.record.startswith("002-001")]
    assert len(s2) == 2  # 19 s -> two windows, remainder dropped
    for s in s2:
        row = dict(zip(nh.LABEL_COLUMNS, s.y.tolist(), strict=True))
        assert row == {"quality": 2, "noise_type": 3, "lead": 1, "n_leads": 1, "af": 1, "any_event": 1}


def test_out_of_range_samples_become_nan_not_clipped(fake):
    task = config.load("ECG1")
    s = [s for s in nh.samples(task, "002") if s.record.startswith("002-002")]
    assert s and all(np.isnan(w.x).any() for w in s)
    assert all(np.nanmax(np.abs(w.x)) <= 10 for w in s)


def test_labels_are_not_in_the_signal_file(fake):
    # build_confirmation writes y to a separate file; the sample must carry y as an int vector
    task = config.load("ECG1")
    y = nh.samples(task, "001")[0].y
    assert y.dtype == np.int64 and y.shape == (len(nh.LABEL_COLUMNS),)


def test_real_data_contract():
    require("noise-holter", "wfdb_files", "001-001.hea")
    task = config.load("ECG1")
    subs = nh.subjects()
    assert len(subs) >= 300
    out = nh.samples(task, subs[0])
    assert out
    for s in out:
        assert s.x.shape == (900, 1) and s.y.shape == (len(nh.LABEL_COLUMNS),)
        assert 0 <= s.y[0] <= 2
