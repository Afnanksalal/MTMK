"""CinC 2011 adapter: grade lists, set-B exclusion, ECG12 contract and a real-data contract test."""

import numpy as np
import pytest
import wfdb

from mtmk import config
from mtmk.adapters import cinc2011 as c11

from .conftest import require

NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _write(d, name, seconds=10, flat=()):
    t = np.arange(seconds * 500) / 500
    sig = np.stack([np.sin(2 * np.pi * (1 + i / 4) * t) for i in range(12)], axis=1)
    for i in flat:
        sig[:, i] = 0.0
    wfdb.wrsamp(
        name,
        fs=500,
        units=["mV"] * 12,
        sig_name=NAMES,
        p_signal=sig,
        fmt=["16"] * 12,
        adc_gain=[1000.0] * 12,
        baseline=[0] * 12,
        write_dir=str(d),
    )


@pytest.fixture
def fake(tmp_path, monkeypatch):
    a = tmp_path / "set-a"
    a.mkdir()
    for name in ("1000001", "1000002", "1000003"):
        _write(a, name, flat=(3,) if name == "1000002" else ())
    (a / "RECORDS-acceptable").write_text("1000001\n1000003\n")
    (a / "RECORDS-unacceptable").write_text("1000002\n")
    b = tmp_path / "set-b"
    b.mkdir()
    _write(b, "2000001")
    monkeypatch.setattr(c11, "root", lambda: tmp_path)
    c11._grades.cache_clear()
    yield tmp_path
    c11._grades.cache_clear()


def test_grades_and_subjects_ignore_set_b(fake):
    assert c11.grades() == {"1000001": 0, "1000002": 1, "1000003": 0}
    assert c11.subjects() == ["1000001", "1000002", "1000003"]


def test_record_in_both_lists_is_an_error(fake):
    (fake / "set-a" / "RECORDS-unacceptable").write_text("1000002\n1000001\n")
    c11._grades.cache_clear()
    with pytest.raises(ValueError, match="graded twice"):
        c11.grades()


def test_graded_record_without_files_is_an_error(fake):
    (fake / "set-a" / "RECORDS-acceptable").write_text("1000001\n1000003\n1999999\n")
    c11._grades.cache_clear()
    with pytest.raises(FileNotFoundError):
        c11.subjects()


def test_missing_grade_list_is_an_error(fake):
    (fake / "set-a" / "RECORDS-acceptable").unlink()
    c11._grades.cache_clear()
    with pytest.raises(FileNotFoundError):
        c11.grades()


def test_sample_follows_ecg12_contract_and_keeps_flat_lead(fake):
    task = config.load("ECG12")
    (ok,) = c11.samples(task, "1000001")
    (bad,) = c11.samples(task, "1000002")
    for s in (ok, bad):
        assert s.x.shape == (1000, 12) and s.x.dtype == np.float32
    assert int(ok.y) == c11.ACCEPTABLE and int(bad.y) == c11.UNACCEPTABLE
    assert ok.record == "1000001"
    # the flat lead (aVR, slot 3) stays recorded as zeros: observed, not NaN
    assert np.isfinite(bad.x).all() and np.abs(bad.x[:, 3]).max() < 1e-6
    assert np.abs(ok.x[:, 3]).max() > 0.5


def test_short_record_is_an_error(fake):
    _write(fake / "set-a", "1000004", seconds=6)
    (fake / "set-a" / "RECORDS-acceptable").write_text("1000001\n1000003\n1000004\n")
    c11._grades.cache_clear()
    with pytest.raises(ValueError, match="shorter"):
        c11.samples(config.load("ECG12"), "1000004")


def test_real_data_contract():
    require("cinc2011", "set-a", "RECORDS-unacceptable")
    task = config.load("ECG12")
    subs = c11.subjects()
    assert len(subs) > 900
    s = c11.samples(task, subs[0])[0]
    assert s.x.shape == (1000, 12) and int(s.y) in (0, 1)
