"""Paired evaluation of v2 models and frozen v1 baselines."""

from __future__ import annotations

import json
from collections import defaultdict
from contextlib import ExitStack

import numpy as np

from . import aggregate, data, postproc_v2, runner_v2, stats
from .paths import RESULTS_V2, RUNS, RUNS_V2, ensure
from .runner import jobs_for

PAIRS = (
    ("V2-Distill", "C"),
    ("V2-Distill", "C-ens"),
    ("V2-Distill", "V2-Raw"),
    ("V2-Causal", "V2-Distill"),
    ("V2-Seq", "V2-Distill"),
    ("V2-Seq", "C"),
    ("T-Unc", "V2-Distill"),
)


def _load_set(task, set_name):
    external = set_name == "external"
    index = labels = None
    pool = {scenario: defaultdict(list) for scenario in task.scenarios}
    meta = []
    methods = tuple(runner_v2.TRACKS)
    if task.name in postproc_v2.SEQ_TASKS:
        methods += ("V2-Causal", "V2-Seq")
    jobs = jobs_for(task.name)
    for seed in task.protocol.seeds:
        specs = [(t, f"f{f}_s{seed}.npz") for t, f, s in jobs if s == seed]
        with ExitStack() as stack:
            files = [stack.enter_context(np.load(RUNS_V2 / t / basename)) for t, basename in specs]
            frozen = [stack.enter_context(np.load(RUNS / t / basename)) for t, basename in specs]
            idx_key, y_key = f"{set_name}/index", f"{set_name}/y"
            if idx_key not in files[0].files and idx_key not in frozen[0].files:
                return None
            indices = [run[idx_key] for run in files]
            if external and any(not np.array_equal(indices[0], i) for i in indices[1:]):
                raise ValueError("external window indices differ between folds")
            for run, base in zip(files, frozen, strict=True):
                if not np.array_equal(run[idx_key], base[idx_key]) or not np.allclose(
                    run[y_key], base[y_key], equal_nan=True, rtol=1e-6, atol=1e-6
                ):
                    raise ValueError(f"{task.name} {set_name}: v1 and v2 evaluation windows or labels differ")
            idx = indices[0] if external else np.concatenate(indices)
            if len(np.unique(idx)) != len(idx):
                raise ValueError(f"{task.name} {set_name}: repeated evaluation window")
            order = np.argsort(idx, kind="stable")

            def aligned(values, order=order):
                return (np.mean(values, axis=0) if external else np.concatenate(values))[order]

            ys = aligned([run[y_key] for run in files])
            if index is None:
                index, labels = idx[order], ys
            elif not np.array_equal(index, idx[order]) or not np.allclose(labels, ys, equal_nan=True):
                raise ValueError(f"{task.name} {set_name}: seeds disagree on scored units or labels")
            meta.extend(json.loads(str(run["meta"])) for run in files)
            for scenario, entries in pool.items():
                key = f"{set_name}/{scenario}"
                for method in (*methods, "C"):
                    is_frozen = method == "C"
                    runs = frozen if is_frozen else files
                    p = aligned([run[f"{key}/{method}/pred"] for run in runs])
                    score_key = "conf" if is_frozen else "score"
                    s = aligned([run[f"{key}/{method}/{score_key}"] for run in runs])
                    lstd = None
                    if task.kind == "reg":
                        lstd = aligned([run[f"{key}/{method}/logstd"] for run in runs])
                    entries[method].append((p, s, lstd))
    return index, labels, pool, meta


def _ensemble(runs, slots, frozen=False):
    preds = np.stack([p for p, _, _ in runs])
    mean = preds.mean(0)
    if runs[0][2] is None:
        if frozen:
            return mean, mean.max(1), None
        defer = postproc_v2.DeferralV2("cls", 0.0)
        return mean, defer.score(mean, np.ones(len(mean))), None
    variance = np.exp(2 * np.stack([lstd for _, _, lstd in runs])).mean(0) + preds.var(0)
    lstd = 0.5 * np.log(variance)
    conf = -lstd[:, slots].mean(1)
    return mean, conf if frozen else np.exp(conf), lstd


def _resample(task, p, y, s, idx):
    values = aggregate._fast(task, p, y, s, idx)
    if task.kind == "cls":
        pred, target = p[idx].argmax(1), y[idx].astype(int)
        k = task.n_out
        matrix = np.bincount(k * target + pred, minlength=k * k).reshape(k, k)
        support = matrix.sum(1)
        present = support > 0
        hits = matrix.diagonal()
        values["bal_acc"] = float(np.mean(hits[present] / support[present]))
        total = support + matrix.sum(0)
        observed = total > 0
        values["macro_f1"] = float(np.mean(2 * hits[observed] / total[observed]))
    return values


def _mean_finite(values):
    good = [value for value in values if np.isfinite(value)]
    return float(np.mean(good)) if good else None


def _evaluate_set(task, td, set_name, resamples):
    loaded = _load_set(task, set_name)
    if loaded is None:
        return None
    index, labels, pool, meta = loaded
    subjects, reduce, first = aggregate._units(task, td, index)
    slots = np.flatnonzero(np.isfinite(labels).any(0)) if task.kind == "reg" else np.empty(0, int)
    y = labels[first] if task.kind == "cls" else labels[first][:, slots]
    names = [task.spec.slots[i] for i in slots]
    metric = aggregate._metric_fn(task, names)
    boot = stats.ClusterBootstrap(subjects, resamples, task.bootstrap_seed)
    result = {"units": len(y), "subjects": len(np.unique(subjects)), "scenarios": {}}
    for scenario, entries in pool.items():
        if len(task.protocol.seeds) > 1:
            entries["C-ens"] = [_ensemble(entries["C"], slots, frozen=True)]
            entries["T-Unc-Ens"] = [_ensemble(entries["T-Unc"], slots)]
            entries["V2-Ens"] = [_ensemble(entries["V2-Distill"], slots)]
        scores = {}
        reduced = {}
        for method, runs in entries.items():
            reduced[method] = [
                (reduce(p) if task.kind == "cls" else reduce(p)[:, slots], reduce(s)) for p, s, _ in runs
            ]
            values = [metric(p, y, s) for p, s in reduced[method]]
            scores[method] = {
                k: {
                    "mean": _mean_finite([v[k] for v in values]),
                    "seed_sd": float(np.std([v[k] for v in values]))
                    if all(np.isfinite(v[k]) for v in values)
                    else None,
                }
                for k in values[0]
            }

        boot_keys = (
            (*aggregate.BOOT_METRICS_CLS, "bal_acc", "macro_f1") if task.kind == "cls" else aggregate.BOOT_METRICS_REG
        )
        samples = {method: np.empty((resamples, len(boot_keys))) for method in reduced}
        for row, sample in enumerate(boot.indices()):
            for method, runs in reduced.items():
                values = [_resample(task, p, y, s, sample) for p, s in runs]
                samples[method][row] = np.mean([[v[k] for k in boot_keys] for v in values], axis=0)
        for method, values in samples.items():
            for j, key in enumerate(boot_keys):
                scores[method][key]["ci"] = list(stats.ci(values[:, j]))
        diffs = {}
        for a, b in PAIRS:
            if a not in scores or b not in scores:
                continue
            diffs[f"{a} - {b}"] = {
                key: {
                    "diff": scores[a][key]["mean"] - scores[b][key]["mean"],
                    "ci": list(stats.ci(samples[a][:, j] - samples[b][:, j])),
                }
                for j, key in enumerate(boot_keys)
            }
        cohort = td.dataset[index][first]
        per_dataset = {}
        for label in np.unique(cohort):
            selected = cohort == label
            per_dataset[str(label)] = {}
            for method, runs in reduced.items():
                values = [metric(p[selected], y[selected], s[selected]) for p, s in runs]
                per_dataset[str(label)][method] = {key: _mean_finite([v[key] for v in values]) for key in values[0]}
        result["scenarios"][scenario] = {"methods": scores, "comparisons": diffs, "per_dataset": per_dataset}
    return result, meta


def aggregate_task(task_name, resamples=None):
    td = data.load(task_name)
    task = td.task
    count = task.bootstrap_resamples if resamples is None else resamples
    if count < 1:
        raise ValueError("resamples must be positive")
    test, meta = _evaluate_set(task, td, "test", count)
    external = _evaluate_set(task, td, "external", count)
    unique_pretrain = {run["fold"]: run["pretrain"] for run in meta if "pretrain" in run}
    result = {
        "task": task_name,
        "kind": task.kind,
        "resamples": count,
        "test": test,
        "external": external[0] if external is not None else None,
        "training": {
            "jobs": len(meta),
            "fit_seconds": sum(fit["seconds"] for run in meta for fit in run.get("fits", {}).values()),
            "pretrain_seconds": sum(
                pretrain[track]["seconds"]
                for pretrain in unique_pretrain.values()
                for track in ("edge_info", "teacher_info")
            ),
            "parameters": {method: fit["params"] for method, fit in meta[0].get("fits", {}).items()},
        },
    }
    ensure(RESULTS_V2)
    (RESULTS_V2 / f"{task_name}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def aggregate_all(task_names):
    summary = {}
    for name in task_names:
        result = aggregate_task(name)
        summary[name] = {
            "kind": result["kind"],
            "units": result["test"]["units"],
            "full": result["test"]["scenarios"]["full"]["methods"],
            "training": result["training"],
        }
    path = RESULTS_V2 / "summary.json"
    existing = json.loads(path.read_text()) if path.exists() else {}
    existing.update(summary)
    path.write_text(json.dumps(existing, indent=2, allow_nan=False) + "\n")
    return summary
