import numpy as np
import pytest

from mtmk import ccd2, config, missingness
from mtmk.models import for_task
from mtmk.scaling import RobustScaler
from mtmk.train import fill_values


def test_repeat_runs_lengths():
    X = np.array([[1, 1, 1, 2, 2, 3]], np.float32).reshape(1, 6, 1)
    M = np.ones_like(X, bool)
    length, obs = ccd2.repeat_runs(X, M)
    assert list(length[0, :, 0]) == [3, 3, 3, 2, 2, 1] and obs[0, 0] == 6


def test_repeat_runs_ignore_missing_and_break_on_gaps():
    X = np.array([1, 1, 1, 1], np.float32).reshape(1, 4, 1)
    M = np.array([1, 1, 0, 1], bool).reshape(1, 4, 1)
    length, obs = ccd2.repeat_runs(X, M)
    assert list(length[0, :, 0]) == [2, 2, 0, 1] and obs[0, 0] == 3


def _ecg_like(n=40, t=300, c=3, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, t, c).astype(np.float32)
    return X, np.ones_like(X, bool)


def test_fault_mask_flags_stale_not_clean():
    task = config.load("ECG12")
    X, M = _ecg_like(c=12, t=1000)
    fm = ccd2.FaultMask.fit(task, X, M, np.full(12, 0.05), seed=0)
    assert (fm.threshold >= ccd2.RUN_FLOOR).all()
    _, flag_clean = fm.apply(X, M)
    assert not flag_clean.any()
    Xs, Ms = missingness.stale(X, M, 0.4, np.random.RandomState(1))
    M2, flag = fm.apply(Xs, Ms)
    assert flag.all() and (M2.sum() < Ms.sum())


def test_layout_support_rejects_unseen_patterns():
    task = config.load("ECG12")
    M = np.ones((50, 20, 12), bool)
    ls = ccd2.LayoutSupport.fit(task, M, seed=0)
    single = M.copy()
    single[:, :, 1:] = False
    assert ls.unsupported(single).all()
    assert not ls.unsupported(M).any()


def test_ordered_puts_unsupported_last_and_keeps_order():
    s = np.array([-0.1, -0.5, -2.0, -0.01])
    unsup = np.array([False, True, False, True])
    out = ccd2.ordered(s, unsup, np.array([0.9, 0.8, 0.7, 0.95]))
    assert out[[0, 2]].min() > out[[1, 3]].max()
    assert out[0] > out[2] and out[3] > out[1]


def test_sirc_monotone_in_both_scores():
    sirc = ccd2.Sirc(a=-0.3, b=10.0, conf_ref=None)
    base = sirc.score(np.array([0.8]), np.array([-0.1]))
    assert sirc.score(np.array([0.9]), np.array([-0.1])) > base
    assert sirc.score(np.array([0.8]), np.array([-0.05])) > base


def test_heldout_faults_shapes_and_semantics():
    task = config.load("ECG12")
    X, M = _ecg_like(c=12, t=1000)
    rng = np.random.RandomState(0)
    for f in missingness.faults_for(task):
        X2, M2 = missingness.apply_fault(task, f, X, M, rng)
        assert X2.shape == X.shape and M2.shape == M.shape and np.isfinite(X2[M2]).all()
    X2, _ = missingness.polarity(X, M)
    assert np.allclose(X2, -X)
    X2, _ = missingness.flatline0(X, M, 0.4, np.random.RandomState(0))
    assert (X2 == 0).any()
    assert "polarity" not in missingness.faults_for(config.load("E2"))


def test_mixture_weights_sum_to_one_and_assign_per_unit():
    for t in ("ECG12", "ECG1", "E1"):
        task = config.load(t)
        for name in ("mix", "heldout_mix"):
            assert sum(missingness.mixture_weights(task, name).values()) == pytest.approx(1.0)
    task = config.load("ECG1")
    X, M = _ecg_like(n=30, t=900, c=1)
    units = np.repeat(np.arange(10), 3)
    _, _, assigned = missingness.apply_any(task, "mix", X, M, np.full(1, 0.05), np.random.RandomState(0), units)
    for u in range(10):
        assert len(set(assigned[units == u])) == 1


def test_ccd2_end_to_end_routes_unsupported_to_a():
    task = config.load("E2")
    rng = np.random.RandomState(0)
    n = 80
    X = rng.randn(n, 24, 7).astype(np.float32)
    X[:, :21] = np.nan
    X[:, :, 3] = np.nan
    X[:, :, 5:] = np.nan
    M = np.isfinite(X)
    sc = RobustScaler.fit(X)
    nets = {v: for_task(v, task).eval() for v in ("A", "C")}
    fills = {v: fill_values(v, sc.median, sc.iqr) for v in ("A", "C")}
    model = ccd2.CCD2.fit(
        task,
        nets["A"],
        nets["C"],
        sc,
        X,
        M,
        np.full(7, np.nan),
        np.arange(60),
        np.arange(60, 80),
        np.zeros(0, int),
        fills,
        seed=0,
    )
    Xs = X.copy()
    Xs[:, :, 1:] = np.nan  # one channel only: unseen in training draws?
    Ms = np.isfinite(Xs)
    out = model.score(nets["A"], nets["C"], sc.transform(Xs), Xs, Ms, fills, np.random.RandomState(1))
    for k in ("A", "C", "C-TTME", "C+FM", "CCD2-noroute", "CCD2"):
        assert out[f"{k}/pred"].shape == (n, 2) and np.isfinite(out[f"{k}/score"]).all()
    unsup = out["flag/unsupported"]
    assert np.allclose(out["CCD2/pred"][unsup], out["A/pred"][unsup])
    if unsup.any() and (~unsup).any():
        assert out["CCD2/score"][~unsup].min() > out["CCD2/score"][unsup].max()
