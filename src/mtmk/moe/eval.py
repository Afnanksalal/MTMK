"""Compare task-conditioned predictions with compatible baselines on matched test windows."""

from __future__ import annotations

import json
from collections.abc import Sequence

import numpy as np
import torch

from .. import aggregate, data, metrics, missingness, paths
from . import features
from .baselines import BASELINES
from .groups import GroupSpec
from .mixture import MoEPackage
from .train import _indices, _jobs, gate_subjects, package_dir


@torch.no_grad()
def _scenario(package: MoEPackage, spec: GroupSpec, td: data.TaskData, idx: np.ndarray, scenario: str) -> dict:
    task = td.task.name
    cluster = spec.cluster(task)
    expert = package.experts[task]
    rng = missingness.rng_for(task, expert.fold, "test", scenario)
    predictions = {method: [] for method in ("learned", *BASELINES)}
    logstd = []
    group_hits = cluster_hits = 0
    batch = td.task.train.batch
    for start in range(0, len(idx), batch):
        j = idx[start : start + batch]
        x, m = missingness.apply(td.task, scenario, td.X[j], td.M[j], td.quanta, rng)
        inputs = {task: (x, m)}
        out = package(inputs, task=task).groups[spec.name]
        predictions["learned"].append(out.mixed[cluster])
        # The requested task pins hard routes. Measure the raw gates separately, without the
        # request one-hot, which would hand the gate its own label.
        resolved = features.by_input(inputs)
        group = package.group_router
        g = group.gate(features.group_features(resolved)).argmax(1)
        scores = package.expert_routers[spec.name].gate(features.expert_features(spec, resolved))
        group_hits += (g == group.names.index(spec.name)).sum().item()
        cluster_hits += sum((scores.argmax(1) == spec.tasks.index(t)).sum().item() for t in cluster)

        preds = torch.stack([out.experts[t].pred for t in cluster], dim=1)
        if td.task.kind == "cls":
            confidence = preds.amax(2)
        else:
            # Regression clusters are singletons. Never combine forecasts across units.
            uncertainty = out.experts[task].logstd[:, expert.meta["target_slots"]].mean(1)
            logstd.append(uncertainty)
            confidence = -uncertainty[:, None]
        for name, baseline in BASELINES.items():
            weights = baseline(confidence)
            predictions[name].append((weights.unsqueeze(-1) * preds).sum(1))

    _, reduce, first = aggregate._units(td.task, td, idx)
    y = td.y[idx[first]]
    if td.task.kind == "reg":
        scaler = expert.meta["scaler"]
        y = (y - np.asarray(scaler["median"])) / np.asarray(scaler["iqr"])
        reg_score = -reduce(torch.cat(logstd).numpy())
    results = {}
    for name, batches in predictions.items():
        pred = reduce(torch.cat(batches).numpy())
        if td.task.kind == "cls":
            loss = (pred.argmax(1) != y).astype(float)
            results[name] = {"acc": float(1 - loss.mean()), "aurc": metrics.aurc(pred.max(1), loss)}
        else:
            loss = metrics.regression_loss(pred, y)
            results[name] = {"mae": float(loss.mean()), "aurc": metrics.aurc(reg_score, loss)}
    return {
        "units": len(y),
        "raw_group_acc": group_hits / len(idx),
        "raw_cluster_acc": cluster_hits / len(idx),
        "methods": results,
    }


def eval_package(fold: int = 0, seed: int = 0, groups: Sequence[str] | None = None, research: bool = False) -> dict:
    """Score held-out windows. Regression MAE uses each checkpoint's robust-z units."""
    key = f"f{fold}_s{seed}"
    path = package_dir(fold, seed, research) / "package.pt"
    if not path.is_file():
        flag = " --research" if research else ""
        raise FileNotFoundError(f"{path} missing; run `mtmk moe-train{flag} --fold {fold} --seed {seed}` first")
    package = MoEPackage.load(path).eval()
    if package.research != research:
        raise ValueError(f"{path} holds a {'research' if package.research else 'ship'} package")
    names = tuple(package.specs) if groups is None else tuple(groups)
    if not names or not set(names) <= package.specs.keys():
        raise ValueError(f"{key}: choose groups from {tuple(package.specs)}")
    # Every package task's validation windows trained the gates; none of those subjects is test.
    seen = gate_subjects(package.experts, fold)
    tasks = {}
    for name in names:
        spec = package.specs[name]
        for task in spec.tasks:
            td = data.load(task)
            expert_fold = package.experts[task].fold
            idx = _indices(td, fold, spec, "test", exclude=seen)
            tasks[task] = {
                "group": name,
                "expert_fold": expert_fold,
                "test_windows": len(data.fold_index(td, expert_fold).test),
                "scored_windows": len(idx),
                "scenarios": {sc: _scenario(package, spec, td, idx, sc) for sc in ("full", "block")},
            }
    result = {"fold": fold, "seed": seed, "research": research, "groups": list(names), "tasks": tasks}
    directory = paths.RESULTS / "moe" / ("research" if research else "")
    paths.ensure(directory)
    (directory / f"{key}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def run(groups: list[str], folds: list[int] | None, seeds: list[int] | None, research: bool = False) -> dict:
    jobs = _jobs(groups, folds, seeds, research)
    return {f"f{f}_s{s}": eval_package(f, s, groups, research) for f, s in jobs}
