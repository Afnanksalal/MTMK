import numpy as np
import pytest
import torch

from mtmk import binning, config, metrics, missingness, selective, splits, stats
from mtmk.models import MAX_PARAMS, VARIANTS, Net, n_params, per_sample_loss, selective_loss
from mtmk.scaling import RobustScaler
from mtmk.train import fill_values, make_input
from mtmk.windows import fixed_context, minute_windows


def test_binning_mean_and_min_count():
    m = binning.mean([0, 1, 2, 10], [1, 2, 3, 9], 0.0, 5.0, 3, min_count=2)
    assert m[0] == 2.0 and np.isnan(m[1]) and np.isnan(m[2])


def test_majority_labels():
    t = np.arange(10) * 30.0
    lab = np.array([1] * 6 + [2] * 4)
    assert binning.majority_labels(t, lab, 300.0, 1, 6)[0] == 1
    assert binning.majority_labels(t, lab, 300.0, 1, 7)[0] == -1


def test_enmo_floor():
    assert np.allclose(binning.enmo(np.array([[0, 0, 0.5], [0, 0, 2.0]])), [0.0, 1.0])


def test_check_g_rejects_counts():
    with pytest.raises(ValueError):
        binning.check_g(np.full((100, 3), 37.0), (0.9, 1.1), "x")


def test_fixed_context_padding_is_identical():
    series = np.random.RandomState(0).rand(50, 2).astype(np.float32)
    labels = np.zeros(50, dtype=int)
    ws = list(fixed_context(series, labels, steps=20, context_bins=5, stride=1))
    assert len(ws) == 46
    layouts = {tuple(np.isnan(w.x).any(1)) for w in ws}
    assert len(layouts) == 1


def test_minute_windows_label_rule():
    n = 40
    lab = np.array([0] * 20 + [1] * 20)
    ws = minute_windows(6, 2, {0: np.ones(n)}, {}, lab, context_bins=2, stride_min=1)
    assert ws and {int(w.y) for w in ws} == {0, 1}
    for w in ws:
        end = int(w.start // 60)
        assert np.sum(lab[end - 5 : end] == int(w.y)) >= 4


def test_folds_are_subject_disjoint_balanced_and_seeded():
    subs = [f"s{i}" for i in range(103)]
    strata = ["a" if i % 3 else "b" for i in range(103)]
    f1 = splits.assign_folds(subs, strata, 5, 1337)
    assert f1 == splits.assign_folds(subs, strata, 5, 1337)
    counts = np.bincount(list(f1.values()))
    assert counts.max() - counts.min() <= 1
    for g in ("a", "b"):
        c = np.bincount([f1[s] for s, st in zip(subs, strata, strict=True) if st == g], minlength=5)
        assert c.max() - c.min() <= 1
    val = splits.inner_split(subs[:50], strata[:50], 0.15, 1)
    assert val <= set(subs[:50]) and 5 <= len(val) <= 10


def test_scaler_fits_train_only_and_keeps_nan():
    X = np.random.RandomState(0).randn(50, 4, 2).astype(np.float32)
    X[:, :, 1] = np.nan
    sc = RobustScaler.fit(X[:25])
    Z = sc.transform(X)
    assert np.isnan(Z[:, :, 1]).all() and not sc.observed[1]
    assert np.median(Z[:25, :, 0]) == pytest.approx(0.0, abs=1e-6)


def _task():
    return config.load("E1")


@pytest.mark.parametrize("name", ["full", "chan75", "chan50", "chan25", "block"])
def test_mask_scenarios_only_remove(name):
    rng = np.random.RandomState(0)
    M = rng.rand(30, 120, 8) > 0.3
    X = np.where(M, rng.randn(*M.shape), np.nan).astype(np.float32)
    X2, M2 = missingness.apply(_task(), name, X, M, np.full(8, np.nan), np.random.RandomState(1))
    assert (M2 <= M).all()
    assert np.array_equal(np.isfinite(X2) | ~M, np.ones_like(M)) or np.allclose(np.nan_to_num(X2), np.nan_to_num(X))


def test_channel_levels_keep_ceil_of_available():
    M = np.zeros((10, 20, 8), bool)
    M[:, :, :3] = True  # three available channels
    for level, k in ((0.75, 3), (0.5, 2), (0.25, 1)):
        M2 = missingness.keep_channels(M, level, np.random.RandomState(0))
        assert (M2.any(1).sum(1) == k).all()


def test_block_hits_observed_extent():
    M = np.zeros((5, 120, 1), bool)
    M[:, 96:, :] = True  # 24 observed bins at the right end
    M2 = missingness.block(M, 0.4, np.random.RandomState(0))
    assert ((M & ~M2).sum(axis=(1, 2)) == round(0.4 * 24)).all()


def test_stale_repeats_last_value_and_marks_observed():
    X = np.arange(20, dtype=np.float32).reshape(1, 20, 1)
    M = np.ones_like(X, bool)
    X2, M2 = missingness.stale(X, M, 0.5, np.random.RandomState(3))
    changed = np.flatnonzero(X2[0, :, 0] != X[0, :, 0])
    assert len(changed) and M2.all()
    assert np.all(X2[0, changed, 0] == X[0, changed[0] - 1, 0])


def test_quantise():
    q = missingness.quantise(np.array([[[61.0, 0.123]]], np.float32), np.array([5.0, np.nan]))
    assert q[0, 0, 0] == 60.0 and q[0, 0, 1] == pytest.approx(0.123)


def test_scenarios_are_paired_by_name():
    a = missingness.rng_for("E1", 0, "test", "block").rand()
    b = missingness.rng_for("E1", 0, "test", "block").rand()
    assert a == b


@pytest.mark.parametrize("task", config.task_names())
def test_every_model_is_under_budget_and_causal(task):
    t = config.load(task)
    spec = t.spec
    for v in VARIANTS:
        net = Net(v, spec.n_channels, t.n_out, t.model, t.kind)
        assert n_params(net) < MAX_PARAMS
    net = Net("C", spec.n_channels, t.n_out, t.model, t.kind).eval()
    x = torch.randn(1, spec.steps, spec.n_channels)
    m = torch.ones_like(x)
    h1 = net.backbone.net(torch.cat([x, m], -1).transpose(1, 2))
    x2 = x.clone()
    x2[:, -1] += 10.0
    h2 = net.backbone.net(torch.cat([x2, m], -1).transpose(1, 2))
    assert torch.allclose(h1[:, :, :-1], h2[:, :, :-1], atol=1e-5)


def test_fill_values_and_input():
    med, iqr = np.array([2.0, 0.0], np.float32), np.array([2.0, 1.0], np.float32)
    assert np.allclose(fill_values("A", med, iqr), [-1.0, 0.0])
    assert np.allclose(fill_values("B", med, iqr), 0.0)
    Z = np.array([[[np.nan, 1.0]]], np.float32)
    x = make_input(Z, np.isfinite(Z), fill_values("A", med, iqr))
    assert np.allclose(x, [[[-1.0, 1.0]]])


def test_regression_loss_ignores_missing_targets():
    out = torch.zeros(2, 4)
    y = torch.tensor([[1.0, float("nan")], [float("nan"), float("nan")]])
    loss = per_sample_loss("reg", out, y, 2)
    assert torch.isfinite(loss).all() and loss[1] == 0


def test_selective_loss_penalises_low_coverage():
    loss = torch.ones(100)
    low = selective_loss(loss, torch.full((100,), -5.0), 0.8)
    mid = selective_loss(loss, torch.full((100,), 1.4), 0.8)
    assert low > mid


def test_aurc_known_values():
    loss = np.array([0, 0, 1, 1], float)
    assert metrics.aurc(np.array([4, 3, 2, 1.0]), loss) == pytest.approx((0 + 0 + 1 / 3 + 2 / 4) / 4)
    assert metrics.e_aurc(-loss, loss) == pytest.approx(0.0)


def test_auroc_matches_sklearn():
    from sklearn.metrics import roc_auc_score

    rng = np.random.RandomState(0)
    y = rng.randint(0, 2, 200)
    s = rng.rand(200) + 0.3 * y
    assert metrics.auroc_binary(s, y == 1) == pytest.approx(roc_auc_score(y, s))


def test_ece_of_perfect_calibration_is_small():
    p = np.tile([[1.0, 0.0]], (100, 1))
    assert metrics.ece(p, np.zeros(100, int)) == pytest.approx(0.0)


def test_temperature_recovers_scale():
    rng = np.random.RandomState(0)
    logits = 2.0 * rng.randn(20000, 3)
    p = selective.softmax(logits)
    y = (rng.rand(20000, 1) > np.cumsum(p, 1)).sum(1)  # labels drawn from the softmax: T = 1
    assert selective.fit_temperature(logits, y) == pytest.approx(1.0, abs=0.08)
    assert selective.fit_temperature(logits * 3.0, y) == pytest.approx(3.0, abs=0.25)


def test_deferral_model_prefers_confident_full_coverage():
    rng = np.random.RandomState(0)
    n = 2000
    conf = rng.rand(n)
    cov = rng.rand(n)
    correct = (rng.rand(n) < 0.3 + 0.35 * conf + 0.35 * cov).astype(int)
    feats = np.column_stack([conf, conf, 1 - conf, cov[:, None], cov])
    d = selective.fit_deferral("cls", feats, correct)
    s = d.score(feats)
    assert metrics.aurc(s, 1 - correct) < metrics.aurc(conf, 1 - correct)


def test_deferral_fallback_when_one_class():
    d = selective.fit_deferral("cls", np.random.default_rng(0).random((10, 4)), np.ones(10))
    assert d.fallback


def test_cluster_bootstrap_resamples_whole_subjects():
    groups = np.array(["a", "a", "b", "c", "c", "c"])
    b = stats.ClusterBootstrap(groups, 50, 0)
    for idx in b.indices():
        for g in ("a", "b", "c"):
            n = np.sum(groups[idx] == g)
            assert n % np.sum(groups == g) == 0


def test_holm_is_monotone():
    adj = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)


def test_p_two_sided():
    assert stats.p_two_sided(np.full(999, 1.0)) < 0.01
    assert stats.p_two_sided(np.random.RandomState(0).randn(999)) > 0.05
