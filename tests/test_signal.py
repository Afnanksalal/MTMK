import numpy as np
import pytest

from mtmk import reliability
from mtmk.signal import ecg, eeg, hrv, ppg, resp

from .conftest import need


def synthetic_ecg(fs=250.0, seconds=60, hr=60.0, seed=0):
    rng = np.random.RandomState(seed)
    t = np.arange(int(fs * seconds)) / fs
    beats = np.arange(0.5, seconds - 0.5, 60.0 / hr)
    x = np.zeros_like(t)
    for b in beats:
        x += 1.2 * np.exp(-((t - b) ** 2) / (2 * 0.01**2))  # QRS
        x += 0.3 * np.exp(-((t - b - 0.25) ** 2) / (2 * 0.04**2))  # T wave
    return x + 0.02 * rng.randn(len(t)), beats


def test_r_peaks_on_synthetic_ecg():
    fs = 250.0
    x, beats = synthetic_ecg(fs)
    det = ecg.detect_r_peaks(x, fs)
    _, fn, fp = reliability.match_beats((beats * fs).astype(int), det, int(0.05 * fs))
    assert fn == 0 and fp == 0


def test_r_peaks_reject_low_rate_input():
    with pytest.raises(ValueError):
        ecg.detect_r_peaks(np.zeros(100), 20.0)


def test_nan_stretch_has_no_beats():
    fs = 250.0
    x, _ = synthetic_ecg(fs)
    x[int(20 * fs) : int(30 * fs)] = np.nan
    det = ecg.detect_r_peaks(x, fs) / fs
    assert not np.any((det > 20.2) & (det < 29.8))


def test_hrv_constant_rhythm():
    t = np.arange(1, 301) * 1.0
    s = hrv.from_ibi(t, np.ones(300))
    st = hrv.window_stats(s, np.array([0.0, 150.0, 300.0]))
    assert np.allclose(st[:, 0], 60.0)
    assert np.allclose(st[:, 1], 0.0)


def test_hrv_known_rmssd():
    ibi = np.tile([0.95, 1.05], 150)
    t = np.cumsum(ibi)
    st = hrv.window_stats(hrv.from_ibi(t, ibi), np.array([0.0, t[-1] + 1]))
    assert st[0, 1] == pytest.approx(100.0, rel=1e-6)


def test_hrv_skips_pairs_across_a_gap():
    ibi = np.full(200, 1.0)
    t = np.cumsum(ibi)
    t[100:] += 5.0  # a missing stretch: beat 100 does not follow beat 99
    st = hrv.window_stats(hrv.from_ibi(t, ibi), np.array([0.0, t[-1] + 1]))
    assert st[0, 1] == pytest.approx(0.0, abs=1e-9)


def test_hrv_irregular_rhythm_is_nan():
    rng = np.random.RandomState(0)
    ibi = rng.uniform(0.4, 1.4, 300)
    st = hrv.window_stats(hrv.from_ibi(np.cumsum(ibi), ibi), np.array([0.0, 1e6]))
    assert np.isfinite(st[0, 0]) and np.isnan(st[0, 1]) and np.isnan(st[0, 2])


def test_resp_rate_from_sinusoid():
    fs = 25.0
    t = np.arange(int(300 * fs)) / fs
    x = np.sin(2 * np.pi * 0.25 * t)
    r = resp.rate_from_signal(x, fs, np.array([0.0, 300.0]))
    assert r[0] == pytest.approx(15.0, abs=0.5)


def test_eeg_band_power_of_alpha():
    fs = 100.0
    t = np.arange(int(30 * fs)) / fs
    x = 20 * np.sin(2 * np.pi * 10 * t) + np.random.RandomState(0).randn(len(t))
    bp = eeg.epoch_band_powers(x, fs)
    assert bp.shape == (1, 5)
    assert np.argmax(bp[0]) == list(eeg.BANDS).index("eeg_alpha")
    assert bp[0].sum() == pytest.approx(1.0, abs=0.05)


def test_eeg_flat_epoch_is_nan():
    assert np.isnan(eeg.epoch_band_powers(np.zeros(3000), 100.0)).all()


def test_ppg_peaks_on_sinusoid():
    fs = 125.0
    t = np.arange(int(60 * fs)) / fs
    pk = ppg.detect_peaks(np.sin(2 * np.pi * 1.2 * t), fs)
    assert abs(len(pk) - 72) <= 1


@need("mitdb", "RECORDS")
@pytest.mark.data
@pytest.mark.slow
def test_mitdb_detector_holds_documented_level():
    # documented in D20: Se 0.9947, PPV 0.9953 on all 48 records (in-sample)
    r = reliability.mitdb()
    assert r["all"]["se"] >= 0.994 and r["all"]["ppv"] >= 0.995
