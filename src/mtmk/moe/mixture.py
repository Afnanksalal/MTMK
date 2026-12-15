"""MoEPackage: one group router and one expert router per group over frozen V2-Distill experts.

Only the gates are trainable and only the gates are saved; experts are reloaded from
``artifacts/models_v2`` by the (task, fold, seed, method) recorded with the gates.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from . import features
from .experts import Expert, ExpertOutput, load_expert
from .groups import GroupSpec, catalog, group_of, input_for_task
from .router import ExpertRouter, Gate, GroupRouter


@dataclass
class GroupOutput:
    group: str
    tasks: tuple[str, ...]
    gate: Gate  # over ``tasks``
    experts: dict[str, ExpertOutput]  # experts whose input was present
    mixed: dict[tuple[str, ...], torch.Tensor]  # per cluster: sum_j w_j * pred_j; zero rows where not chosen

    @property
    def chosen(self) -> list[str]:
        return [self.tasks[i] for i in self.gate.choice.tolist()]


@dataclass
class MoEOutput:
    group_gate: Gate | None  # None when the group was requested or implied by the task
    groups: dict[str, GroupOutput]
    group_order: tuple[str, ...] = ()
    """Names aligned with ``group_gate.choice`` indices (all loaded groups, not only present ones)."""

    @property
    def chosen_group(self) -> list[str]:
        if self.group_gate is None:
            names = tuple(self.groups)
            return [names[0]] * len(next(iter(self.groups.values())).gate.choice)
        order = self.group_order or tuple(self.groups)
        if len(order) != self.group_gate.logits.shape[1]:
            raise ValueError(
                f"group_order {order} does not align with the {self.group_gate.logits.shape[1]} gate columns; "
                "pass every loaded group in router order"
            )
        return [order[i] for i in self.group_gate.choice.tolist()]


class MoEPackage(nn.Module):
    def __init__(self, experts: dict[str, Expert], hidden: int = 0, research: bool = False):
        """A ship package (the default) holds only ``SHIP_GROUPS`` experts; ``research=True``
        admits every research expert and its soft sets."""
        super().__init__()
        self.experts = dict(experts)  # plain dict: expert weights stay out of state_dict()
        self.hidden = int(hidden)
        self.research = bool(research)
        specs = {}
        for name, group in catalog(self.research).items():
            spec = group.restrict(self.experts)
            if spec.tasks:
                spec.check()
                specs[name] = spec
        unknown = set(self.experts) - {t for s in specs.values() for t in s.tasks}
        if unknown:
            kind = "research" if self.research else "ship (pass research=True for research experts)"
            raise KeyError(f"experts {sorted(unknown)} belong to no {kind} MoE group")
        self.specs: dict[str, GroupSpec] = specs
        self.group_router = GroupRouter(tuple(specs), hidden)
        self.expert_routers = nn.ModuleDict({g: ExpertRouter(s, hidden) for g, s in specs.items()})

    @classmethod
    def from_artifacts(
        cls,
        fold: int,
        seed: int,
        groups=None,
        hidden: int = 0,
        method: str = "V2-Distill",
        research: bool = False,
    ) -> MoEPackage:
        groups_by_name = catalog(research)
        names = tuple(groups_by_name) if groups is None else tuple(groups)
        unknown = [g for g in names if g not in groups_by_name]
        if unknown:
            raise KeyError(f"groups {unknown} not in {tuple(groups_by_name)}")
        experts = {t: load_expert(t, fold, seed, method) for g in names for t in groups_by_name[g].tasks}
        return cls(experts, hidden, research)

    def _available(self, spec: GroupSpec, inputs: dict) -> torch.Tensor:
        return torch.tensor([input_for_task(t) in inputs for t in spec.tasks])

    def _route_group(self, name: str, inputs: dict, task: str | None) -> GroupOutput:
        spec = self.specs[name]
        available = self._available(spec, inputs)
        gate = self.expert_routers[name](inputs, available, task)
        outs = {
            t: self.experts[t](*inputs[input_for_task(t)])
            for t, on in zip(spec.tasks, available.tolist(), strict=True)
            if on
        }
        mixed = {}
        for cluster in spec.clusters:
            members = [t for t in cluster if t in outs]
            if members:
                mixed[cluster] = sum(gate.weights[:, spec.tasks.index(t), None] * outs[t].pred for t in members)
        return GroupOutput(name, spec.tasks, gate, outs, mixed)

    def forward(self, inputs_by_task: dict, group: str | None = None, task: str | None = None) -> MoEOutput:
        """``inputs_by_task`` maps expert task -> ``(X, M)`` ``[B, T, C]``. Every expert whose
        input is present competes. ``task`` pins group and expert; ``group`` pins the group;
        neither lets the group router pick per sample (all present groups are evaluated)."""
        inputs = features.by_input(inputs_by_task)
        if task is not None:
            if task not in self.experts:
                raise KeyError(f"task {task!r} not loaded; have {', '.join(self.experts)}")
            implied = group_of(task)
            if group is not None and group != implied:
                raise ValueError(f"task {task!r} belongs to group {implied!r}, not {group!r}")
            group = implied
        if group is not None:
            if group not in self.specs:
                raise KeyError(f"group {group!r} not loaded; have {', '.join(self.specs)}")
            return MoEOutput(None, {group: self._route_group(group, inputs, task)}, group_order=(group,))
        names = tuple(self.specs)
        available = torch.tensor([bool(self._available(self.specs[g], inputs).any()) for g in names])
        if not bool(available.any()):
            raise ValueError("no loaded group has any input present")
        gate = self.group_router(inputs, available)
        present = {g: self._route_group(g, inputs, None) for g, on in zip(names, available) if on}
        return MoEOutput(gate, present, group_order=names)

    def gate_config(self) -> dict:
        return {
            "hidden": self.hidden,
            "research": self.research,
            "experts": {t: {"fold": e.fold, "seed": e.seed, "method": e.method} for t, e in self.experts.items()},
        }

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save({"config": self.gate_config(), "state": self.state_dict()}, tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path, experts: dict[str, Expert] | None = None) -> MoEPackage:
        blob = torch.load(Path(path), map_location="cpu", weights_only=True)
        cfg = blob["config"]
        if experts is None:
            experts = {t: load_expert(t, e["fold"], e["seed"], e["method"]) for t, e in cfg["experts"].items()}
        elif set(experts) != set(cfg["experts"]):
            raise ValueError(f"gate file expects experts {sorted(cfg['experts'])}, got {sorted(experts)}")
        # Gate files written before the ship split held the full research package.
        pkg = cls(experts, cfg["hidden"], cfg.get("research", True))
        pkg.load_state_dict(blob["state"])
        return pkg
