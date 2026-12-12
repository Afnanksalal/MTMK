import numpy as np
import pytest

from mtmk.io import e4, edf


def test_e4_signal_numeric_and_datetime_headers():
    s = e4.read_signal("1500966308.000000, 1500966308.000000\n32.000000, 32.000000\n1,2\n3,4\n")
    assert s.start == 1500966308.0 and s.fs == 32.0 and s.data.shape == (2, 2)
    s2 = e4.read_signal("2013-02-20 17:55:19\n4.0\n30.1\n30.2\n")
    assert s2.start == pytest.approx(1361382919.0) and s2.data.shape == (2, 1)


def test_e4_ibi_stops_at_second_session():
    text = "1000.0, IBI\n1.0,0.8\n1.8,0.8\n2000.0, IBI\n5.0,0.7\n"
    start, t, ibi = e4.read_ibi(text)
    assert start == 1000.0 and list(t) == [1.0, 1.8] and list(ibi) == [0.8, 0.8]


def test_e4_tags():
    assert len(e4.read_tags("1.0\n2.0\n\n")) == 2


def test_e4_bad_rate():
    with pytest.raises(e4.E4FormatError):
        e4.read_signal("1.0\n0\n1\n")


def test_tal_parser():
    raw = b"+0\x14\x14\x00+30\x1530\x14Sleep stage W\x14\x00+60\x1530\x14Sleep stage 1\x14\x00\x00"
    tals = edf.parse_tals(raw)
    assert tals == [(30.0, 30.0, "Sleep stage W"), (60.0, 30.0, "Sleep stage 1")]
    assert np.isfinite(tals[0][0])
