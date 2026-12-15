"""Expert groups for the MTMK mixture: which frozen V2-Distill experts compete, and which may blend.

A group is routed hard (argmax) unless experts sit in a declared soft set. A soft set is legal
only when every member reads the same input tensor and predicts the same class labels, so a
probability blend is well defined.
"""

from __future__ import annotations

from dataclasses import dataclass

from .. import config


@dataclass(frozen=True)
class GroupSpec:
    name: str
    tasks: tuple[str, ...]
    soft: tuple[tuple[str, ...], ...] = ()

    @property
    def inputs(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(input_for_task(t) for t in self.tasks))

    @property
    def clusters(self) -> tuple[tuple[str, ...], ...]:
        """Partition of ``tasks`` into soft sets and hard singletons, in task order."""
        out = []
        for t in self.tasks:
            c = self.cluster(t)
            if c not in out:
                out.append(c)
        return tuple(out)

    def cluster(self, task: str) -> tuple[str, ...]:
        if task not in self.tasks:
            raise KeyError(f"{task!r} is not in group {self.name!r}")
        return next((s for s in self.soft if task in s), (task,))

    def restrict(self, tasks) -> GroupSpec:
        keep = tuple(t for t in self.tasks if t in set(tasks))
        soft = tuple(s for s in (tuple(t for t in s if t in keep) for s in self.soft) if len(s) > 1)
        return GroupSpec(self.name, keep, soft)

    def check(self) -> None:
        seen = [t for s in self.soft for t in s]
        if len(seen) != len(set(seen)) or not set(seen) <= set(self.tasks):
            raise ValueError(f"{self.name}: soft sets must be disjoint subsets of {self.tasks}")
        for s in self.soft:
            if not soft_compatible(*s):
                raise ValueError(f"{self.name}: soft set {s} needs one input tensor and identical class labels")


GROUPS: dict[str, GroupSpec] = {
    g.name: g
    for g in (
        GroupSpec("sleep", ("E1", "E1multi", "E1eeg"), soft=(("E1", "E1multi"),)),
        GroupSpec("state", ("E2", "E2multi", "E2act", "E2cap")),
        GroupSpec("trends", ("E4", "E4fit")),
        GroupSpec("ecg", ("ECG12", "ECG1")),
        GroupSpec("metabolic", ("E3",)),
    )
}
GROUP_ORDER: tuple[str, ...] = tuple(GROUPS)

# D37 product package: hard-routed specialists only. E1multi, E2multi, ECG1 and E3 stay research.
SHIP_TASKS: tuple[str, ...] = ("E1", "E1eeg", "E2", "E2act", "E2cap", "E4", "E4fit", "ECG12")
SHIP_GROUPS: dict[str, GroupSpec] = {
    name: spec for name, spec in ((n, g.restrict(SHIP_TASKS)) for n, g in GROUPS.items()) if spec.tasks
}
SHIP_GROUP_ORDER: tuple[str, ...] = tuple(SHIP_GROUPS)


def catalog(research: bool = False) -> dict[str, GroupSpec]:
    """Groups a package may hold: the ship set by default, every research expert on request."""
    return GROUPS if research else SHIP_GROUPS


def group_names(research: bool = False) -> list[str]:
    return list(catalog(research))


def input_for_task(task: str) -> str:
    return config.load(task).input


def all_expert_tasks(research: bool = False) -> list[str]:
    return [t for spec in catalog(research).values() for t in spec.tasks]


def group_of(task: str) -> str:
    for name in GROUP_ORDER:
        if task in GROUPS[name].tasks:
            return name
    raise KeyError(f"{task!r} has no MoE group; known: {', '.join(all_expert_tasks())}")


def soft_compatible(*tasks: str) -> bool:
    cfgs = [config.load(t) for t in tasks]
    first = cfgs[0]
    return first.kind == "cls" and all(c.input == first.input and c.classes == first.classes for c in cfgs)
