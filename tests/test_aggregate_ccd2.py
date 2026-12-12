import numpy as np
import pytest

from mtmk import aggregate_ccd2 as agg
from mtmk import config, metrics


def test_fast_metrics_match_reference():
    task = config.load("ECG12")
    rng = np.random.RandomState(0)
    p = rng.dirichlet([1, 1], 300)
    y = rng.randint(0, 2, 300)
    s = p.max(1)
    f = agg._fast(task, p, s, y, np.zeros(0, int), np.arange(300))
    ref = metrics.classification(p, y, s)
    for k in ("aurc", "e_aurc", "risk@80", "acc"):
        assert f[k] == pytest.approx(ref[k])


def test_regimes_defers_the_low_scored_regime():
    task = config.load("ECG12")
    n = 100
    regime = np.array(["full"] * 80 + ["stale"] * 20)
    y = np.zeros(n, int)
    p = np.tile([0.9, 0.1], (n, 1))
    score = np.where(regime == "stale", 0.1, 0.9)
    out = agg._regimes(task, {"CCD2": [(p, score)]}, y, np.zeros(0, int), regime)
    assert out["CCD2"]["stale"]["deferred"] == pytest.approx(1.0)
    assert out["CCD2"]["full"]["deferred"] == pytest.approx(0.0)


def test_record_units_average_segments():
    task = config.load("ECG1")
    groups = np.array(["a", "a", "b"])
    records = np.array(["r1", "r1", "r2"])
    g, reduce, _ = agg._units(task, groups, records)
    assert list(g) == ["a", "b"]
    assert np.allclose(reduce(np.array([1.0, 3.0, 5.0])), [2.0, 5.0])
