"""MoE over frozen V2-Distill experts: groups, tiny gates, routing semantics, persistence."""

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from mtmk import config, models_v2
from mtmk.moe import (
    GROUPS,
    SHIP_GROUPS,
    SHIP_TASKS,
    ExpertRouter,
    Gate,
    GroupRouter,
    MoEPackage,
    TinyRouter,
    all_expert_tasks,
    features,
    group_names,
    group_of,
    load_expert,
)
from mtmk.moe.experts import Expert
from mtmk.paths import MODELS_V2

MOE_DIR = Path(__file__).resolve().parents[1] / "src" / "mtmk" / "moe"
SLEEP = ("E1", "E1multi", "E1eeg")
B = 3


def shell_expert(task: str) -> Expert:
    """Expert without a network: enough to build gates and count their parameters."""
    return Expert(config.load(task), 0, 0, "V2-Distill", None, {})


def synthetic_expert(task: str) -> Expert:
    cfg = config.load(task)
    n = cfg.spec.n_channels
    net = models_v2.for_task_v2("edge", cfg, np.zeros(n), np.ones(n))
    net.requires_grad_(False)
    return Expert(cfg, 0, 0, "V2-Distill", net.eval(), {})


def synthetic_inputs(task: str, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    spec = config.load(task).spec
    g = torch.Generator().manual_seed(seed)
    shape = (B, spec.steps, spec.n_channels)
    return torch.randn(shape, generator=g), (torch.rand(shape, generator=g) > 0.3).float()


@pytest.fixture(scope="module")
def sleep_experts() -> dict[str, Expert]:
    return {t: synthetic_expert(t) for t in SLEEP}


@pytest.fixture(scope="module")
def sleep_inputs() -> dict:
    e1 = synthetic_inputs("E1")
    return {"E1": e1, "E1multi": e1, "E1eeg": synthetic_inputs("E1eeg", 1)}


@pytest.fixture
def full_package() -> MoEPackage:
    return MoEPackage({t: shell_expert(t) for t in all_expert_tasks(research=True)}, research=True)


# 1. groups ---------------------------------------------------------------------------------------


def test_research_has_five_groups_twelve_tasks():
    assert group_names(research=True) == ["sleep", "state", "trends", "ecg", "metabolic"]
    tasks = all_expert_tasks(research=True)
    assert len(tasks) == 12
    assert len(set(tasks)) == 12
    for name in group_names(research=True):
        for t in GROUPS[name].tasks:
            assert group_of(t) == name


def test_unknown_task_has_no_group():
    with pytest.raises(KeyError):
        group_of("E99")


def test_soft_cluster_is_only_e1_and_e1multi():
    soft = [s for g in GROUPS.values() for s in g.soft]
    assert soft == [("E1", "E1multi")]
    for g in GROUPS.values():
        g.check()
    assert GROUPS["sleep"].clusters == (("E1", "E1multi"), ("E1eeg",))
    assert all(len(c) == 1 for n in ("state", "trends", "ecg", "metabolic") for c in GROUPS[n].clusters)


# 2. gate size ------------------------------------------------------------------------------------


def n_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def test_tiny_router_is_tiny():
    assert n_params(TinyRouter(40, 12)) == 40 * 12 + 12
    assert n_params(TinyRouter(40, 12, hidden=32)) < 100_000


@pytest.mark.parametrize("hidden", [0, 32])
def test_full_package_gates_far_below_100k(full_package, hidden):
    pkg = MoEPackage({t: shell_expert(t) for t in all_expert_tasks(research=True)}, hidden, research=True)
    assert set(pkg.specs) == set(group_names(research=True))
    assert n_params(pkg) < 100_000
    assert n_params(pkg) == sum(n_params(m) for m in (pkg.group_router, *pkg.expert_routers.values()))


def test_experts_are_not_part_of_gate_state(sleep_experts):
    pkg = MoEPackage(sleep_experts, research=True)
    assert not any(k.startswith("experts") or "conditioner" in k for k in pkg.state_dict())
    assert n_params(pkg) < 1_000


# 3. gate semantics -------------------------------------------------------------------------------


def test_soft_weights_sum_to_one(sleep_experts, sleep_inputs):
    pkg = MoEPackage(sleep_experts, research=True)
    gate = pkg(sleep_inputs, group="sleep").groups["sleep"].gate
    assert isinstance(gate, Gate)
    assert torch.allclose(gate.weights.sum(dim=1), torch.ones(B), atol=1e-6)


def test_soft_blend_only_inside_e1_set(sleep_experts, sleep_inputs):
    out = MoEPackage(sleep_experts, research=True)(sleep_inputs, group="sleep").groups["sleep"]
    soft = out.gate.weights[:, :2]
    for i in range(B):
        c = int(out.gate.choice[i])
        if c < 2:
            assert soft[i].sum().item() == pytest.approx(1.0, abs=1e-6)
            assert out.gate.weights[i, 2].item() == 0
        else:
            assert out.gate.weights[i, 2].item() == pytest.approx(1.0)
            assert soft[i].sum().item() == 0


def test_hard_choice_is_one_hot():
    spec = GROUPS["trends"]
    X, M = synthetic_inputs("E4")
    inputs = features.by_input({"E4": (X, M), "E4fit": (X, M)})
    gate = ExpertRouter(spec)(inputs, torch.tensor([True, True]))
    assert ((gate.weights == 0) | (gate.weights == 1)).all()
    assert torch.equal(gate.weights.sum(dim=1), torch.ones(B))
    assert torch.equal(gate.weights.argmax(dim=1), gate.choice)


def test_group_router_is_hard_one_hot(sleep_inputs):
    names = group_names(research=True)
    router = GroupRouter(tuple(names))
    inputs = features.by_input(sleep_inputs)
    available = torch.tensor([True, False, False, False, False])
    gate = router(inputs, available)
    assert gate.weights.shape == (B, 5)
    assert torch.equal(gate.weights.sum(dim=1), torch.ones(B))
    assert ((gate.weights == 0) | (gate.weights == 1)).all()
    assert (gate.choice == 0).all()  # unavailable groups are masked out
    assert (gate.logits[:, 1:] <= -1e8).all()


def test_pinned_task_forces_choice_and_limits_blend(sleep_experts, sleep_inputs):
    pkg = MoEPackage(sleep_experts, research=True)
    out = pkg(sleep_inputs, task="E1eeg")
    assert out.group_gate is None
    g = out.groups["sleep"]
    assert g.chosen == ["E1eeg"] * B
    assert torch.equal(g.gate.weights[:, 2], torch.ones(B))

    g = pkg(sleep_inputs, task="E1").groups["sleep"]
    assert (g.gate.weights[:, 2] == 0).all()
    assert torch.allclose(g.gate.weights.sum(dim=1), torch.ones(B), atol=1e-6)
    assert g.gate.choice.tolist() == [0] * B


def test_task_group_mismatch_rejected(sleep_experts, sleep_inputs):
    pkg = MoEPackage(sleep_experts, research=True)
    with pytest.raises(ValueError):
        pkg(sleep_inputs, group="state", task="E1")
    with pytest.raises(KeyError):
        pkg(sleep_inputs, group="state")


def test_experts_outside_any_group_rejected():
    with pytest.raises(KeyError):
        MoEPackage({"E99": shell_expert("E1")})


# 4. frozen experts -------------------------------------------------------------------------------


def test_synthetic_expert_frozen_and_outside_state(sleep_experts):
    for e in sleep_experts.values():
        assert not any(p.requires_grad for p in e.net.parameters())


def test_load_expert_freezes_grads():
    if not (MODELS_V2 / "E1" / "f0_s0" / "V2-Distill.pt").is_file():
        pytest.skip("needs artifacts/models_v2/E1/f0_s0/V2-Distill.pt")
    e = load_expert("E1", 0, 0)
    assert e.task.name == "E1"
    assert not e.net.training
    assert not any(p.requires_grad for p in e.net.parameters())


# 5. save / load ----------------------------------------------------------------------------------


@pytest.mark.parametrize("hidden", [0, 8])
def test_save_load_round_trip_preserves_gates(tmp_path, sleep_experts, sleep_inputs, hidden):
    torch.manual_seed(0)
    pkg = MoEPackage(sleep_experts, hidden, research=True)
    with torch.no_grad():
        for p in pkg.parameters():
            p.add_(torch.randn_like(p))
    path = tmp_path / "sub" / "gates.pt"
    pkg.save(path)
    assert path.is_file()
    assert not path.with_suffix(".pt.tmp").exists()

    loaded = MoEPackage.load(path, experts=sleep_experts)
    assert loaded.hidden == hidden
    assert loaded.gate_config() == pkg.gate_config()
    a, b = pkg.state_dict(), loaded.state_dict()
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)

    ga = pkg(sleep_inputs, group="sleep").groups["sleep"].gate
    gb = loaded(sleep_inputs, group="sleep").groups["sleep"].gate
    assert torch.equal(ga.weights, gb.weights)
    assert torch.equal(ga.choice, gb.choice)


def test_load_rejects_mismatched_experts(tmp_path, sleep_experts):
    path = tmp_path / "gates.pt"
    MoEPackage(sleep_experts, research=True).save(path)
    with pytest.raises(ValueError):
        MoEPackage.load(path, experts={"E1": sleep_experts["E1"]})


# 6. no second network class ----------------------------------------------------------------------


def test_moe_defines_no_netv2():
    defined = []
    for f in MOE_DIR.glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.ClassDef):
                defined.append(node.name)
                assert node.name != "NetV2", f"{f.name} redefines NetV2"
                assert not any(getattr(b, "id", getattr(b, "attr", "")) == "NetV2" for b in node.bases)
    assert {"TinyRouter", "MoEPackage", "Expert"} <= set(defined)


def test_expert_wraps_the_shared_netv2(sleep_experts):
    assert all(isinstance(e.net, models_v2.NetV2) for e in sleep_experts.values())


# 7. forward --------------------------------------------------------------------------------------


def test_forward_group_with_synthetic_tensors(sleep_experts, sleep_inputs):
    pkg = MoEPackage(sleep_experts, research=True)
    out = pkg(sleep_inputs, group="sleep")
    assert out.group_gate is None
    g = out.groups["sleep"]
    assert set(g.experts) == set(SLEEP)
    for o in g.experts.values():
        assert o.pred.shape == (B, 4)
        assert torch.allclose(o.pred.sum(dim=1), torch.ones(B), atol=1e-5)
        assert o.coverage.shape == (B,)
    mixed = g.mixed
    assert set(mixed) == {("E1", "E1multi"), ("E1eeg",)}
    assert all(m.shape == (B, 4) for m in mixed.values())
    assert set(g.chosen) <= set(SLEEP)
    # chosen cluster rows are probability vectors
    for i, t in enumerate(g.chosen):
        row = mixed[GROUPS["sleep"].cluster(t)][i]
        assert row.sum().item() == pytest.approx(1.0, abs=1e-5)


def test_forward_has_gate_gradients_only(sleep_experts, sleep_inputs):
    pkg = MoEPackage(sleep_experts, research=True)
    g = pkg(sleep_inputs, group="sleep").groups["sleep"]
    g.mixed[("E1", "E1multi")].sum().backward()
    router = pkg.expert_routers["sleep"]
    assert any(p.grad is not None for p in router.parameters())
    assert not any(p.requires_grad for e in sleep_experts.values() for p in e.net.parameters())


def test_forward_skips_experts_whose_input_is_absent(sleep_experts):
    pkg = MoEPackage(sleep_experts, research=True)
    out = pkg({"E1eeg": synthetic_inputs("E1eeg")})
    g = out.groups["sleep"]
    assert set(g.experts) == {"E1eeg"}
    assert g.chosen == ["E1eeg"] * B
    assert out.chosen_group == ["sleep"] * B


def test_forward_rejects_bad_shapes(sleep_experts):
    pkg = MoEPackage(sleep_experts, research=True)
    X, M = synthetic_inputs("E1")
    with pytest.raises(ValueError):
        pkg({"E1": (X, M[:, :-1])}, group="sleep")
    with pytest.raises(ValueError):
        pkg({}, group="sleep")


# baselines (owned by the training agent; skipped until the module exists) -----------------------


def test_baselines_return_simplex_weights():
    from mtmk.moe.baselines import BASELINES, always_primary, rule_router, uniform_soft

    scores = torch.tensor([[0.1, 0.7, 0.2], [0.9, 0.05, 0.05]], dtype=torch.float32)
    rule = rule_router(scores)
    uni = uniform_soft(scores)
    prim = always_primary(scores, primary_idx=0)
    assert rule.shape == scores.shape
    assert torch.allclose(rule.sum(1), torch.ones(2))
    assert rule[0].tolist() == [0.0, 1.0, 0.0]
    assert torch.allclose(uni, torch.full_like(scores, 1.0 / 3.0))
    assert prim[0, 0] == 1.0 and prim[0, 1:].sum() == 0.0
    assert set(BASELINES) == {"rule", "uniform", "always_primary"}


def test_chosen_group_with_partial_inputs(sleep_experts):
    """group_gate.choice indexes loaded groups, not only the present subset."""
    experts = {**sleep_experts, "E2": synthetic_expert("E2"), "E3": synthetic_expert("E3")}
    pkg = MoEPackage(experts, research=True).eval()
    out = pkg({"E2": synthetic_inputs("E2"), "E3": synthetic_inputs("E3")})
    assert set(out.groups) == {"state", "metabolic"}
    assert out.group_order == tuple(pkg.specs)
    assert len(out.chosen_group) == B
    assert all(g in {"state", "metabolic"} for g in out.chosen_group)


# 8. audit regressions ----------------------------------------------------------------------------


def test_routers_reject_misaligned_or_empty_availability(sleep_inputs):
    inputs = features.by_input(sleep_inputs)
    router = ExpertRouter(GROUPS["sleep"])
    with pytest.raises(ValueError, match="shape"):
        router(inputs, torch.tensor([True]))  # would broadcast to every expert
    group = GroupRouter(tuple(group_names(research=True)))
    with pytest.raises(ValueError, match="no option"):
        group(inputs, torch.zeros(5, dtype=torch.bool))  # argmax would silently pick group 0
    with pytest.raises(ValueError, match="shape"):
        group(inputs, torch.tensor([True, False]))


def test_pinned_task_without_input_is_rejected():
    X, M = synthetic_inputs("E1eeg")
    inputs = features.by_input({"E1eeg": (X, M)})
    with pytest.raises(ValueError, match="E1"):
        ExpertRouter(GROUPS["sleep"])(inputs, torch.tensor([False, False, True]), task="E1")


def test_chosen_group_rejects_order_not_aligned_with_gate():
    from mtmk.moe import MoEOutput

    gate = Gate(torch.zeros(2, 5), torch.zeros(2, 5), torch.tensor([3, 3]))
    with pytest.raises(ValueError, match="align"):
        _ = MoEOutput(gate, {"sleep": None, "ecg": None}).chosen_group


def test_baselines_reject_empty_scores_and_bad_primary():
    from mtmk.moe.baselines import always_primary, rule_router, uniform_soft

    scores = torch.rand(2, 3)
    for idx in (-1, 3):
        with pytest.raises(ValueError):
            always_primary(scores, idx)
    for fn in (rule_router, uniform_soft, always_primary):
        with pytest.raises(ValueError):
            fn(torch.zeros(2, 0))


def test_by_input_rejects_wrong_window_length():
    spec = config.load("E1").spec
    X = torch.zeros(B, spec.steps - 1, spec.n_channels)
    with pytest.raises(ValueError):
        features.by_input({"E1": (X, torch.ones_like(X))})


def _request_columns(spec) -> slice:
    return slice(features.expert_feature_dim(spec) - len(spec.tasks), None)


@pytest.mark.parametrize("group,task", [("state", "E2multi"), ("sleep", "E1")])
def test_hard_gate_loss_does_not_learn_from_request_one_hot(group, task, sleep_inputs):
    """The request one-hot is the label; the hard route must be learned from masks only."""
    from mtmk.moe.train import _Examples, _gate_loss

    spec = GROUPS[group]
    pkg = MoEPackage({t: shell_expert(t) for t in spec.tasks}, research=True)
    X, M = synthetic_inputs(task)
    inputs = features.by_input({task: (X, M)})
    soft = len(spec.cluster(task)) > 1
    k = len(config.load(task).classes)
    examples = _Examples(
        features.group_features(inputs),
        features.expert_features(spec, inputs),
        features.expert_features(spec, inputs, task),
        torch.zeros(B, dtype=torch.long),
        torch.full((B, len(spec.cluster(task)), k), 1.0 / k) if soft else None,
    )
    loss = _gate_loss(pkg, spec, task, examples, torch.arange(B), balance=0.0)
    loss.backward()
    # Identical (uniform) soft-set experts make the blend term flat, so only the hard route could
    # put gradient on the request columns (up to float rounding through the flat softmax).
    grad = pkg.expert_routers[group].gate.net.weight.grad[:, _request_columns(spec)]
    assert grad.abs().max().item() < 1e-6


def test_soft_blend_reads_request_but_hard_route_does_not():
    from mtmk.moe.train import _Examples, _gate_loss

    spec, task = GROUPS["sleep"], "E1"
    pkg = MoEPackage({t: shell_expert(t) for t in spec.tasks}, research=True)
    X, M = synthetic_inputs(task)
    inputs = features.by_input({task: (X, M)})
    # Experts disagree, so the blend weights matter and receive gradient.
    probs = torch.tensor([[0.9, 0.05, 0.03, 0.02], [0.1, 0.6, 0.2, 0.1]]).expand(B, 2, 4)
    free = features.expert_features(spec, inputs)
    requested = features.expert_features(spec, inputs, task)
    examples = _Examples(features.group_features(inputs), free, requested, torch.zeros(B, dtype=torch.long), probs)
    _gate_loss(pkg, spec, task, examples, torch.arange(B), balance=0.0).backward()
    grad = pkg.expert_routers["sleep"].gate.net.weight.grad[:, _request_columns(spec)]
    assert torch.count_nonzero(grad[:, spec.tasks.index(task)]) > 0  # blend learns from the request
    # With the request blanked out of the blend features too, no gradient reaches those columns.
    pkg.zero_grad()
    blank = _Examples(examples.group_features, free, free, examples.labels, probs)
    _gate_loss(pkg, spec, task, blank, torch.arange(B), balance=0.0).backward()
    grad = pkg.expert_routers["sleep"].gate.net.weight.grad[:, _request_columns(spec)]
    assert torch.count_nonzero(grad) == 0


class _FakeTD:
    def __init__(self, task: str, subjects: dict[str, list[str]]):
        self.task = config.load(task)
        order = [s for split in ("train", "val", "test", "external") for s in subjects.get(split, [])]
        self.subject = np.array(order, dtype=object)
        self.splits, start = {}, 0
        for split in ("train", "val", "test", "external"):
            n = len(subjects.get(split, []))
            self.splits[split] = np.arange(start, start + n)
            start += n


def _fake_data(monkeypatch, tds: dict[str, _FakeTD], calls: list | None = None):
    from mtmk import data as data_mod

    def fold_index(td, fold):
        if calls is not None:
            calls.append((td.task.name, fold))
        return data_mod.FoldIndex(**td.splits)

    monkeypatch.setattr(data_mod, "load", lambda name: tds[name])
    monkeypatch.setattr(data_mod, "fold_index", fold_index)


def test_test_indices_drop_subjects_that_trained_any_gate(monkeypatch):
    """E3/E4 share NHANES and E2/E2multi share WESAD: a test subject can be another task's val subject."""
    from mtmk.moe.train import _indices, gate_subjects

    tds = {
        "E2": _FakeTD("E2", {"train": ["a"], "val": ["b"], "test": ["c", "d", "e"]}),
        "E2multi": _FakeTD("E2multi", {"train": ["c"], "val": ["d"], "test": ["b"]}),
        "E3": _FakeTD("E3", {"val": ["e"], "test": ["f"]}),
    }
    _fake_data(monkeypatch, tds)
    seen = gate_subjects(tds, fold=0)
    assert set(seen) == {"b", "d", "e"}
    idx = _indices(tds["E2"], 0, GROUPS["state"], "test", exclude=seen)
    assert tds["E2"].subject[idx].tolist() == ["c"]  # d and e trained gates via E2multi and E3
    with pytest.raises(ValueError, match="held-out"):
        _indices(tds["E2multi"], 0, GROUPS["state"], "test", exclude=seen)


def test_indices_resolve_each_experts_fold(monkeypatch):
    """A holdout expert always reads fold 0 while CV peers read the package fold."""
    from mtmk.moe.groups import GroupSpec
    from mtmk.moe.train import _indices

    tds = {
        "E1": _FakeTD("E1", {"val": ["a"], "test": ["b"]}),
        "ECG12": _FakeTD("ECG12", {"val": ["a"], "test": ["b"]}),
    }
    calls: list = []
    _fake_data(monkeypatch, tds, calls)
    spec = GroupSpec("mixed", ("E1", "ECG12"), soft=(("E1", "ECG12"),))  # resolution only, not check()
    _indices(tds["ECG12"], 3, spec, "test")
    assert calls == [("ECG12", 0), ("E1", 3)]
    calls.clear()
    _indices(tds["E1"], 3, spec, "test")
    assert calls == [("E1", 3), ("ECG12", 0)]


def test_eval_missing_package_names_the_train_command(monkeypatch, tmp_path):
    from mtmk import paths
    from mtmk.moe import eval as moe_eval

    monkeypatch.setattr(paths, "ARTIFACTS", tmp_path)
    with pytest.raises(FileNotFoundError, match="moe-train --fold 2 --seed 1"):
        moe_eval.eval_package(2, 1)


def test_eval_raw_cluster_acc_ignores_request_one_hot(sleep_experts):
    """A gate that only reads the request one-hot must not score a perfect raw route."""
    from mtmk import data as data_mod
    from mtmk.moe import eval as moe_eval

    pkg = MoEPackage(sleep_experts, research=True).eval()
    spec = GROUPS["sleep"]
    net = pkg.expert_routers["sleep"].gate.net
    with torch.no_grad():
        net.weight.zero_()
        net.bias.copy_(torch.tensor([0.0, 0.0, 5.0]))  # free routing prefers E1eeg
        net.weight[spec.tasks.index("E1"), _request_columns(spec).start + spec.tasks.index("E1")] = 50.0
    cfg = config.load("E1")
    X, M = synthetic_inputs("E1")
    n = len(X)
    td = data_mod.TaskData(
        cfg,
        X.numpy(),
        M.numpy().astype(bool),
        np.zeros(n, dtype=np.int64),
        np.array(["s"] * n),
        np.array(["d"] * n),
        np.arange(n),
        np.array(["cv"] * n),
        np.zeros(n, dtype=np.int64),
        np.full(cfg.spec.n_channels, np.nan),
    )
    out = moe_eval._scenario(pkg, spec, td, np.arange(n), "full")
    assert out["raw_cluster_acc"] == 0.0
    assert set(out["methods"]) == {"learned", "rule", "uniform", "always_primary"}


# 9. ship package (D37) ---------------------------------------------------------------------------


def test_ship_catalog_is_default_and_hard_only():
    assert SHIP_TASKS == ("E1", "E1eeg", "E2", "E2act", "E2cap", "E4", "E4fit", "ECG12")
    assert group_names() == ["sleep", "state", "trends", "ecg"]
    assert tuple(all_expert_tasks()) == SHIP_TASKS
    assert {n: g.tasks for n, g in SHIP_GROUPS.items()} == {
        "sleep": ("E1", "E1eeg"),
        "state": ("E2", "E2act", "E2cap"),
        "trends": ("E4", "E4fit"),
        "ecg": ("ECG12",),
    }
    assert all(g.soft == () for g in SHIP_GROUPS.values())
    assert SHIP_GROUPS["sleep"].clusters == (("E1",), ("E1eeg",))


@pytest.mark.parametrize("task", ["E1multi", "E2multi", "ECG1", "E3"])
def test_ship_package_refuses_research_experts(task):
    experts = {t: shell_expert(t) for t in ("E1", "E1eeg", task)}
    with pytest.raises(KeyError, match="research=True"):
        MoEPackage(experts)
    assert task in MoEPackage(experts, research=True).experts


def test_ship_sleep_routes_hard_and_rejects_unloaded_request(sleep_experts, sleep_inputs):
    pkg = MoEPackage({t: sleep_experts[t] for t in ("E1", "E1eeg")})
    assert not pkg.research
    out = pkg(sleep_inputs, group="sleep").groups["sleep"]
    assert set(out.mixed) == {("E1",), ("E1eeg",)}
    assert ((out.gate.weights == 0) | (out.gate.weights == 1)).all()
    with pytest.raises(KeyError, match="not loaded"):
        pkg(sleep_inputs, task="E1multi")


def test_ship_flag_survives_save_load(tmp_path, sleep_experts):
    ship = {t: sleep_experts[t] for t in ("E1", "E1eeg")}
    path = tmp_path / "gates.pt"
    MoEPackage(ship).save(path)
    loaded = MoEPackage.load(path, experts=ship)
    assert loaded.research is False and loaded.gate_config()["research"] is False
    with pytest.raises(ValueError):
        MoEPackage.load(path, experts=sleep_experts)  # E1multi is not part of this gate file


def test_from_artifacts_defaults_to_ship_and_remaps_ecg12_fold(monkeypatch):
    """Holdout ECG12 reads its single fold-0 split whatever package fold is requested."""
    from mtmk import runner_v2

    calls = []

    def load_model(cfg, fold, seed, method):
        calls.append((cfg.name, fold))
        return torch.nn.Identity(), {}

    monkeypatch.setattr(runner_v2, "load_model", load_model)
    pkg = MoEPackage.from_artifacts(3, 0)
    assert tuple(pkg.experts) == SHIP_TASKS
    assert dict(calls) == {t: (0 if t == "ECG12" else 3) for t in SHIP_TASKS}
    assert pkg.experts["ECG12"].fold == 0
    with pytest.raises(KeyError):
        MoEPackage.from_artifacts(3, 0, groups=["metabolic"])


def test_ship_train_and_cli_reject_research_groups():
    from mtmk.cli import _moe_groups
    from mtmk.moe.train import train_package

    with pytest.raises(ValueError, match="choose distinct groups"):
        train_package(0, 0, ["metabolic"])
    with pytest.raises(SystemExit):
        _moe_groups(["metabolic"])
    assert _moe_groups([], research=True)[-1] == "metabolic"


def test_ship_and_research_packages_use_separate_paths(monkeypatch, tmp_path):
    from mtmk import paths
    from mtmk.moe import eval as moe_eval
    from mtmk.moe.train import package_dir

    monkeypatch.setattr(paths, "ARTIFACTS", tmp_path)
    assert package_dir(0, 1) == tmp_path / "moe" / "f0_s1"
    assert package_dir(0, 1, research=True) == tmp_path / "moe" / "research" / "f0_s1"
    with pytest.raises(FileNotFoundError, match="moe-train --research --fold 0 --seed 1"):
        moe_eval.eval_package(0, 1, research=True)
