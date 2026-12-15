"""Fit tiny gates on validation windows with frozen, calibrated V2-Distill specialists."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .. import config, data, missingness, paths
from . import features
from .experts import expert_fold
from .groups import GroupSpec, catalog
from .mixture import MoEPackage


def package_dir(fold: int, seed: int, research: bool = False) -> Path:
    """Ship packages live at ``moe/f{fold}_s{seed}``; research packages under ``moe/research/``."""
    return paths.ARTIFACTS / "moe" / ("research" if research else "") / f"f{fold}_s{seed}"


def gate_subjects(tasks, fold: int) -> np.ndarray:
    """Subjects whose validation windows may have trained a gate of a package at ``fold``.

    Datasets are pooled across tasks (E3/E4 share NHANES, E2/E2multi share WESAD), so a test
    subject of one task can be a validation subject of another."""
    found = []
    for t in tasks:
        td = data.load(t)
        found.append(td.subject[data.fold_index(td, expert_fold(td.task, fold)).val])
    return np.unique(np.concatenate(found)) if found else np.array([], dtype=object)


def _indices(
    td: data.TaskData, fold: int, spec: GroupSpec, split: str, exclude: np.ndarray | None = None
) -> np.ndarray:
    """Windows of ``split`` for package ``fold``; each expert resolves its own fold (holdout -> 0).

    Shared subjects can have different folds in the base and pooled datasets, so soft-set peers
    must agree on the split. ``exclude`` drops further subjects (gate training data for test)."""
    own = data.fold_index(td, expert_fold(td.task, fold))
    idx = getattr(own, split)
    for peer in spec.cluster(td.task.name):
        if peer == td.task.name:
            continue
        other = data.load(peer)
        fi = data.fold_index(other, expert_fold(other.task, fold))
        # Keep a subject only if every expert that has seen it agrees on the split.
        excluded = np.r_[fi.train, fi.val if split == "test" else fi.test, fi.external]
        idx = idx[~np.isin(td.subject[idx], other.subject[excluded])]
    if exclude is not None:
        idx = idx[~np.isin(td.subject[idx], exclude)]
    if not len(idx):
        raise ValueError(f"{td.task.name} fold {fold}: no jointly held-out {split} windows")
    return idx


@dataclass
class _Examples:
    group_features: torch.Tensor
    expert_features: torch.Tensor  # no request: what the router sees when it routes freely
    requested_features: torch.Tensor  # task requested: what a pinned request blends with
    labels: torch.Tensor
    probabilities: torch.Tensor | None  # [windows, compatible experts, classes] for soft sets


@torch.no_grad()
def _examples(package: MoEPackage, spec: GroupSpec, task: str, fold: int, seed: int) -> _Examples:
    """Cache small feature vectors and soft predictions once, never raw windows across tasks."""
    td = data.load(task)
    idx = _indices(td, fold, spec, "val")
    cluster = spec.cluster(task)
    rng = missingness.rng_for("moe", task, expert_fold(td.task, fold), seed)
    group_x, expert_x, requested_x, preds = [], [], [], []
    batch = td.task.train.batch
    for start in range(0, len(idx), batch):
        j = idx[start : start + batch]
        mask = missingness.mixed(td.task, td.M[j], rng)
        inputs = features.by_input({task: (td.X[j], mask)})
        group_x.append(features.group_features(inputs))
        expert_x.append(features.expert_features(spec, inputs))
        requested_x.append(features.expert_features(spec, inputs, task))
        if len(cluster) > 1:
            x, m = inputs[td.task.input]
            preds.append(torch.stack([package.experts[t](x, m).pred for t in cluster], dim=1))
    return _Examples(
        torch.cat(group_x),
        torch.cat(expert_x),
        torch.cat(requested_x),
        torch.as_tensor(td.y[idx]),
        torch.cat(preds) if preds else None,
    )


def _gate_loss(
    package: MoEPackage, spec: GroupSpec, task: str, examples: _Examples, idx: torch.Tensor, balance: float
) -> torch.Tensor:
    group = package.group_router
    group_scores = group.gate(examples.group_features[idx])
    loss = F.cross_entropy(group_scores, torch.full((len(idx),), group.names.index(spec.name)))
    # The hard route is learned without the request one-hot: with it the label is in the input,
    # and free routing (no request) would see features never seen in training.
    gate = package.expert_routers[spec.name].gate
    scores = gate(examples.expert_features[idx])
    if examples.probabilities is None:
        return loss + F.cross_entropy(scores, torch.full((len(idx),), spec.tasks.index(task)))

    columns = [spec.tasks.index(t) for t in spec.cluster(task)]
    # Either member is a valid hard route to the wearable cluster.
    loss = loss - scores.log_softmax(1)[:, columns].logsumexp(1).mean()
    # A pinned request blends its soft set from features that include the request, as at inference.
    weights = gate(examples.requested_features[idx])[:, columns].softmax(1)
    prob = (weights.unsqueeze(-1) * examples.probabilities[idx]).sum(1)
    ce = F.nll_loss(prob.clamp_min(1e-12).log(), examples.labels[idx].long())
    # Penalize imbalance in average usage while allowing confident individual routes.
    load = weights.mean(0)
    return loss + ce + balance * (len(columns) * load.square().sum() - 1)


def train_package(
    fold: int = 0,
    seed: int = 0,
    groups: Sequence[str] | None = None,
    *,
    epochs: int = 15,
    lr: float = 0.01,
    balance: float = 0.01,
    research: bool = False,
) -> dict:
    """Fit one package and write gate weights and training metadata under the fold/seed.

    The ship package is the default; ``research=True`` trains every research group instead."""
    order = tuple(catalog(research))
    names = order if groups is None else tuple(groups)
    if not names or len(set(names)) != len(names) or not set(names) <= set(order):
        raise ValueError(f"choose distinct groups from {order}")
    if epochs < 1 or lr <= 0 or balance < 0:
        raise ValueError("epochs and lr must be positive and balance nonnegative")
    torch.manual_seed(seed)
    package = MoEPackage.from_artifacts(fold, seed, groups=names, research=research)
    for expert in package.experts.values():
        expert.net.eval().requires_grad_(False)
    examples = {t: _examples(package, spec, t, fold, seed) for spec in package.specs.values() for t in spec.tasks}
    optimizer = torch.optim.Adam(package.parameters(), lr=lr)
    history = []
    for _ in range(epochs):
        batches = []
        for spec in package.specs.values():
            for task in spec.tasks:
                order = torch.randperm(len(examples[task].labels))
                batches.extend((spec, task, idx) for idx in order.split(config.load(task).train.batch))
        total = 0.0
        for i in torch.randperm(len(batches)).tolist():
            spec, task, idx = batches[i]
            optimizer.zero_grad(set_to_none=True)
            loss = _gate_loss(package, spec, task, examples[task], idx, balance)
            if not torch.isfinite(loss):
                raise RuntimeError(f"{task}: non-finite gate loss")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        history.append(total / sum(len(x.labels) for x in examples.values()))

    directory = package_dir(fold, seed, research)
    meta = {
        "fold": fold,
        "seed": seed,
        "research": research,
        "groups": list(package.specs),
        "method": "V2-Distill",
        "epochs": epochs,
        "lr": lr,
        "balance": balance,
        "gate_parameters": sum(p.numel() for p in package.parameters()),
        "validation_windows": {t: len(x.labels) for t, x in examples.items()},
        "loss": history,
    }
    package.save(directory / "package.pt")
    (directory / "meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return meta


def _jobs(
    groups: list[str], folds: list[int] | None, seeds: list[int] | None, research: bool = False
) -> list[tuple[int, int]]:
    """Intersect configured CV folds and seeds. Holdout experts always read fold 0."""
    groups_by_name = catalog(research)
    protocols = [config.load(t).protocol for name in groups for t in groups_by_name[name].tasks]
    if not protocols:
        raise ValueError("select at least one group")
    n_folds = min((p.folds for p in protocols if p.kind == "cv"), default=1)
    common = set.intersection(*(set(p.seeds) for p in protocols))
    selected_folds = range(n_folds) if folds is None else folds
    selected_seeds = sorted(common) if seeds is None else seeds
    if not selected_folds or not set(selected_folds) <= set(range(n_folds)):
        raise ValueError(f"expected fold indices in 0..{n_folds - 1}")
    if not selected_seeds or not set(selected_seeds) <= common:
        raise ValueError(f"seeds shared by all selected experts: {sorted(common)}")
    return [(f, s) for f in selected_folds for s in selected_seeds]


def run(groups: list[str], folds: list[int] | None, seeds: list[int] | None, research: bool = False) -> dict:
    jobs = _jobs(groups, folds, seeds, research)
    return {f"f{f}_s{s}": train_package(f, s, groups, research=research) for f, s in jobs}
