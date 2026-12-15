"""Real-dataset edge cases for the research MoE package (requires processed data + V2-Distill)."""

from __future__ import annotations

from functools import cache
from itertools import combinations

import numpy as np
import pytest
import torch

from mtmk import config, data, missingness
from mtmk.moe import GROUPS, SHIP_GROUPS, SHIP_TASKS, MoEPackage, all_expert_tasks, group_of, load_expert
from mtmk.moe.baselines import always_primary, rule_router, uniform_soft
from mtmk.paths import ARTIFACTS, MODELS_V2, PROCESSED

PACKAGE = ARTIFACTS / "moe" / "research" / "f0_s0" / "package.pt"
N = 8


def _ready() -> bool:
    for task in all_expert_tasks(research=True):
        if not (PROCESSED / f"{task}.npz").is_file():
            return False
        if not (MODELS_V2 / task / "f0_s0" / "V2-Distill.pt").is_file():
            return False
    return True


pytestmark = [
    pytest.mark.data,
    pytest.mark.slow,
    pytest.mark.skipif(not _ready(), reason="needs processed data and V2-Distill experts"),
]


@pytest.fixture(scope="module", params=["fresh", "trained"])
def pkg(request) -> MoEPackage:
    if request.param == "trained":
        if not PACKAGE.is_file():
            pytest.skip("needs trained gates")
        return MoEPackage.load(PACKAGE).eval()
    return MoEPackage.from_artifacts(0, 0, research=True).eval()


@cache
def _windows(task, fold):
    # Retain only 64 windows per task, not the full waveform datasets.
    td = data.load(task)
    idx = data.fold_index(td, fold).test[:64]
    assert len(idx) == 64, task
    return td.X[idx], td.M[idx], td.quanta


def _batch(pkg: MoEPackage, task: str, n: int = N, scenario: str = "full"):
    x, m, quanta = _windows(task, pkg.experts[task].fold)
    X, M = x[:n], m[:n]
    rng = missingness.rng_for(task, 0, "edgecase", scenario)
    X, M = missingness.apply(config.load(task), scenario, X, M, quanta, rng)
    X = np.nan_to_num(np.asarray(X, np.float32), nan=0.0)
    M = np.asarray(M, np.float32)
    return torch.from_numpy(X.copy()), torch.from_numpy(M.copy())


def test_package_loads_all_twelve_experts(pkg):
    assert sorted(pkg.experts) == sorted(all_expert_tasks(research=True))
    assert sum(p.numel() for p in pkg.parameters()) < 100_000
    _check_output(pkg(_inputs(pkg, GROUPS, 64)), GROUPS, 64)


@pytest.mark.parametrize("scenario", ["full", "block", "stale", "chan50"])
def test_sleep_soft_finite_under_missingness(pkg, scenario):
    X, M = _batch(pkg, "E1", scenario=scenario)
    out = pkg({"E1": (X, M), "E1multi": (X, M)}, group="sleep")
    pred = next(iter(out.groups["sleep"].mixed.values()))
    assert torch.isfinite(pred).all()
    assert set(out.groups["sleep"].chosen) <= {"E1", "E1multi"}


def test_sleep_eeg_only_routes_hard(pkg):
    out = pkg({"E1eeg": _batch(pkg, "E1eeg")}, group="sleep")
    assert out.groups["sleep"].chosen == ["E1eeg"] * N


@pytest.mark.parametrize("task", all_expert_tasks(research=True))
def test_all_tasks_pinned_forward_finite(pkg, task):
    group = group_of(task)
    out = pkg({task: _batch(pkg, task, n=64)}, group=group, task=task)
    assert out.group_gate is None
    assert out.groups[group].chosen == [task] * 64
    _check_output(out, [group], 64)


def test_partial_groups_chosen_group_indices(pkg):
    out = pkg({"E2": _batch(pkg, "E2"), "E3": _batch(pkg, "E3")})
    assert set(out.groups) == {"state", "metabolic"}
    assert out.group_order == tuple(pkg.specs)
    assert all(g in {"state", "metabolic"} for g in out.chosen_group)


def test_shared_input_mismatch_raises(pkg):
    X, M = _batch(pkg, "E1")
    out = pkg({"E1": (X, M), "E1multi": (X.clone(), M.clone())}, group="sleep")
    assert set(out.groups["sleep"].experts) == {"E1", "E1multi"}
    with pytest.raises(ValueError):
        pkg({"E1": (X, M), "E1multi": (X, 1 - M)})
    with pytest.raises(ValueError, match="same \\(X, M\\)"):
        pkg({"E1": (X, M), "E1multi": (X + 1, M)}, group="sleep")


def test_none_pair_and_empty_inputs_raise(pkg):
    with pytest.raises(ValueError, match="expected \\(X, M\\)"):
        pkg({"E1": None}, group="sleep")
    with pytest.raises(ValueError, match="no inputs"):
        pkg({}, group="sleep")


def test_group_task_pin_mismatch_raises(pkg):
    with pytest.raises(ValueError, match="belongs to group"):
        pkg({"E2": _batch(pkg, "E2")}, group="sleep", task="E2")


def test_batch_one_and_numpy_inputs(pkg):
    X, M = _batch(pkg, "E1", n=1)
    out = pkg({"E1": (X, M), "E1multi": (X, M)}, group="sleep")
    assert len(out.groups["sleep"].chosen) == 1
    out = pkg({"E1": (X.numpy(), M.numpy()), "E1multi": (X.numpy(), M.numpy())}, group="sleep")
    assert torch.isfinite(next(iter(out.groups["sleep"].mixed.values()))).all()


@pytest.mark.parametrize("observed", [False, True])
def test_nan_inputs(pkg, observed):
    inputs = _inputs(pkg, GROUPS, 2)
    for x, m in inputs.values():
        pos = tuple(m.nonzero()[0])
        x[pos], m[pos] = torch.nan, observed
    out = pkg(inputs)
    _check_output(out, GROUPS, 2)
    clean = pkg({t: (x.nan_to_num(), m) for t, (x, m) in inputs.items()})
    for name, g in out.groups.items():
        for task, expert in g.experts.items():
            torch.testing.assert_close(expert.pred, clean.groups[name].experts[task].pred)


def test_baselines_reject_bad_shapes():
    with pytest.raises(ValueError):
        rule_router(torch.zeros(3))
    with pytest.raises(ValueError):
        always_primary(torch.zeros(2, 3), primary_idx=3)
    empty = rule_router(torch.zeros(0, 3))
    assert empty.shape == (0, 3)
    assert torch.allclose(uniform_soft(torch.ones(2, 4)), torch.full((2, 4), 0.25))


def _inputs(pkg, groups, n):
    # Each shared contract receives a single window batch, regardless of expert count.
    return {t: _batch(pkg, t, n) for g in groups for t in GROUPS[g].inputs}


def _check_output(out, groups, batch):
    assert set(out.groups) == set(groups)
    assert len(out.chosen_group) == batch
    assert set(out.chosen_group) <= set(groups)
    if out.group_gate is not None:
        assert torch.isfinite(out.group_gate.logits).all()
        torch.testing.assert_close(out.group_gate.weights.sum(1), torch.ones(batch))
    for g in out.groups.values():
        assert set(g.chosen) <= g.experts.keys()
        assert torch.isfinite(g.gate.logits).all()
        torch.testing.assert_close(g.gate.weights.sum(1), torch.ones(batch))
        for task, expert in g.experts.items():
            cfg = config.load(task)
            assert expert.pred.shape == (batch, cfg.n_out)
            assert torch.isfinite(expert.out).all() and torch.isfinite(expert.pred).all()
            assert ((expert.coverage >= 0) & (expert.coverage <= 1)).all()
            if cfg.kind == "cls":
                torch.testing.assert_close(expert.pred.sum(1), torch.ones(batch))
            else:
                assert torch.isfinite(expert.logstd).all()
        for cluster, mixed in g.mixed.items():
            assert torch.isfinite(mixed).all()
            if config.load(cluster[0]).kind == "cls":
                selected = torch.tensor([task in cluster for task in g.chosen])
                torch.testing.assert_close(mixed.sum(1), selected.float())


SUBSETS = [subset for n in range(1, len(GROUPS) + 1) for subset in combinations(GROUPS, n)]


@pytest.mark.parametrize("groups", SUBSETS, ids="+".join)
def test_all_group_subsets(pkg, groups):
    out = pkg(_inputs(pkg, groups, 1))
    assert out.group_gate is not None
    _check_output(out, groups, 1)
    for name, g in out.groups.items():
        assert set(g.experts) == set(GROUPS[name].tasks)
        assert set(g.mixed) == set(GROUPS[name].clusters)


@pytest.mark.parametrize("scenario", ["all_missing", "single_channel", "block"])
def test_missingness(pkg, scenario):
    inputs = _inputs(pkg, GROUPS, 4)
    for task, (x, m) in inputs.items():
        if scenario == "all_missing":
            mask = torch.zeros_like(m)
        elif scenario == "single_channel":
            channel = m.sum(1).argmax(1)
            mask = m.bool() & (torch.arange(m.size(2)) == channel[:, None, None])
            assert (mask.any(1).sum(1) == 1).all()
        else:
            rng = missingness.rng_for("moe-edge", task)
            mask = torch.from_numpy(missingness.block(m.bool().numpy(), 0.4, rng))
            assert 0 < mask.sum() < m.sum()
        inputs[task] = x, mask
    _check_output(pkg(inputs), GROUPS, 4)


@pytest.mark.parametrize(
    "index", [0, np.s_[:, :, :-1], np.s_[:, :-1], np.s_[:, :0]], ids=["rank", "channels", "steps", "empty"]
)
def test_invalid_window_shape(pkg, index):
    x, m = _batch(pkg, "E1")
    with pytest.raises(ValueError):
        pkg({"E1": (x[index], m[index])})


def test_mismatched_shapes(pkg):
    x, m = _batch(pkg, "E1")
    with pytest.raises(ValueError):
        pkg({"E1": (x, m[:, :-1])})
    with pytest.raises(ValueError):
        pkg({"E1": (x, m), "E3": _batch(pkg, "E3", n=1)})


def test_ecg12_holdout(pkg):
    expert = load_expert("ECG12", fold=3, seed=0)
    assert expert.fold == 0
    x, m = _batch(pkg, "ECG12", n=1)
    actual = expert(x, m)
    expected = pkg({"ECG12": (x, m)}, task="ECG12").groups["ecg"].experts["ECG12"]
    torch.testing.assert_close(actual.pred, expected.pred)


SHIP_PACKAGE = ARTIFACTS / "moe" / "f0_s0" / "package.pt"


@pytest.fixture(scope="module", params=["fresh", "trained"])
def ship(request) -> MoEPackage:
    if request.param == "trained":
        if not SHIP_PACKAGE.is_file():
            pytest.skip("needs trained ship gates")
        return MoEPackage.load(SHIP_PACKAGE).eval()
    return MoEPackage.from_artifacts(0, 0).eval()


def test_ship_package_holds_only_ship_experts(ship):
    assert not ship.research
    assert tuple(ship.experts) == SHIP_TASKS
    assert {n: s.clusters for n, s in ship.specs.items()} == {n: s.clusters for n, s in SHIP_GROUPS.items()}
    inputs = {t: _batch(ship, t, 4) for s in SHIP_GROUPS.values() for t in s.inputs}
    out = ship(inputs)
    for g in out.groups.values():
        assert ((g.gate.weights == 0) | (g.gate.weights == 1)).all()


@pytest.mark.parametrize("task", SHIP_TASKS)
def test_ship_pinned_forward_finite(ship, task):
    group = group_of(task)
    out = ship({task: _batch(ship, task, n=16)}, task=task)
    assert out.groups[group].chosen == [task] * 16
    assert torch.isfinite(out.groups[group].mixed[(task,)]).all()
