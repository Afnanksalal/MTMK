"""Router features built only from the observation mask: coverage summaries, per-channel coverage,
modality presence flags, and request one-hots. Values never reach the router, so it routes on
what is missing, not on what was measured."""

from __future__ import annotations

import numpy as np
import torch

from .. import schema
from .groups import GROUP_ORDER, GROUPS, GroupSpec, input_for_task

INPUT_ORDER: tuple[str, ...] = tuple(dict.fromkeys(i for g in GROUP_ORDER for i in GROUPS[g].inputs))
SUMMARY = ("coverage", "step_coverage", "channel_presence", "tail_coverage")


def _tensor(a) -> torch.Tensor:
    t = torch.as_tensor(np.asarray(a) if not isinstance(a, torch.Tensor) else a)
    return t.to(torch.float32)


def by_input(inputs_by_task: dict) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Resolve ``{task: (X, M)}`` to ``{input: (X, M)}`` as float tensors ``[B, T, C]``.

    Tasks that share an input must pass the same tensor; X has NaN zeroed as in ``predict_v2``."""
    out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    batch = None
    for task, pair in inputs_by_task.items():
        if pair is None or not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"{task}: expected (X, M), got {type(pair).__name__}")
        X, M = pair
        name = input_for_task(task)
        x = torch.nan_to_num(_tensor(X), nan=0.0)
        m = _tensor(M)
        spec = schema.input_spec(name)
        if x.shape != m.shape or x.shape[1:] != (spec.steps, spec.n_channels):
            raise ValueError(
                f"{task}: X and M must both be [B, {spec.steps}, {spec.n_channels}], "
                f"got {tuple(x.shape)} and {tuple(m.shape)}"
            )
        batch = len(x) if batch is None else batch
        if len(x) != batch:
            raise ValueError(f"{task}: batch {len(x)} differs from {batch}; all inputs must share one batch")
        if name in out:
            if not (torch.equal(out[name][0], x) and torch.equal(out[name][1], m)):
                raise ValueError(f"{task}: tasks reading input {name!r} must pass the same (X, M)")
            continue
        out[name] = (x, m)
    if not out:
        raise ValueError("no inputs given")
    return out


def batch_size(inputs: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> int:
    return len(next(iter(inputs.values()))[0])


def coverage_summary(M: torch.Tensor) -> torch.Tensor:
    """``[B, T, C]`` mask -> ``[B, len(SUMMARY)]`` coverage statistics in [0, 1]."""
    m = (M > 0.5).to(torch.float32)
    tail = m[:, -max(1, m.shape[1] // 4) :, :]
    return torch.stack(
        [m.mean(dim=(1, 2)), m.amax(dim=2).mean(dim=1), m.amax(dim=1).mean(dim=1), tail.mean(dim=(1, 2))], dim=1
    )


def channel_coverage(M: torch.Tensor) -> torch.Tensor:
    return (M > 0.5).to(torch.float32).mean(dim=1)


def modality_flags(inputs: dict, names: tuple[str, ...], batch: int) -> torch.Tensor:
    return torch.tensor([float(n in inputs) for n in names]).expand(batch, len(names))


def request_one_hot(name: str | None, names: tuple[str, ...], batch: int) -> torch.Tensor:
    """One-hot of a requested group/task; all zeros when nothing was requested."""
    v = torch.zeros(len(names))
    if name is not None:
        v[names.index(name)] = 1.0
    return v.expand(batch, len(names))


def group_features(inputs: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    """Per-input coverage summary over every known input (zeros if absent) + modality flags."""
    b = batch_size(inputs)
    parts = [coverage_summary(inputs[n][1]) if n in inputs else torch.zeros(b, len(SUMMARY)) for n in INPUT_ORDER]
    return torch.cat([*parts, modality_flags(inputs, INPUT_ORDER, b)], dim=1)


def group_feature_dim() -> int:
    return len(INPUT_ORDER) * (len(SUMMARY) + 1)


def expert_features(
    spec: GroupSpec, inputs: dict[str, tuple[torch.Tensor, torch.Tensor]], task: str | None = None
) -> torch.Tensor:
    """For the group's inputs: coverage summary + per-channel coverage, modality flags, task request."""
    b = batch_size(inputs)
    parts = []
    for n in spec.inputs:
        width = len(SUMMARY) + schema.input_spec(n).n_channels
        if n in inputs:
            m = inputs[n][1]
            parts.append(torch.cat([coverage_summary(m), channel_coverage(m)], dim=1))
        else:
            parts.append(torch.zeros(b, width))
    flags = modality_flags(inputs, spec.inputs, b)
    return torch.cat([*parts, flags, request_one_hot(task, spec.tasks, b)], dim=1)


def expert_feature_dim(spec: GroupSpec) -> int:
    per_input = sum(len(SUMMARY) + schema.input_spec(n).n_channels + 1 for n in spec.inputs)
    return per_input + len(spec.tasks)
