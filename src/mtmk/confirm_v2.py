"""Post-hoc v2 comparisons on frozen CCD confirmation cohorts."""

from __future__ import annotations

import json
import logging
from collections import defaultdict

import numpy as np
import torch

from . import ccd2_real, ccd2_run, config, data, metrics, missingness, runner_v2, stats
from .aggregate_ccd2 import _units
from .paths import RESULTS_V2, ensure
from .runner import jobs_for

log = logging.getLogger(__name__)


def _score(task, dataset, cd, quant, scenario, net, meta):
    preds, scores = [], []
    # The frozen draws include the chunk offset in the seed.
    for start in range(0, len(cd.X), ccd2_run.EVAL_CHUNK):
        sl = slice(start, start + ccd2_run.EVAL_CHUNK)
        rng = missingness.rng_for("ccd2", task.name, dataset, scenario, start)
        x, m, _ = missingness.apply_any(task, scenario, cd.X[sl], cd.M[sl], quant, rng, units=cd.record[sl])
        pred, score, _, _ = runner_v2.predict(task, net, meta, x, m)
        preds.append(pred)
        scores.append(score)
    return np.concatenate(preds), np.concatenate(scores)


def _predict_cohort(task, dataset, cd, quant, scenarios, real=False):
    methods = {sc: defaultdict(list) for sc in scenarios}
    jobs = jobs_for(task.name)
    for seed in task.protocol.seeds:
        folds = [f for _, f, s in jobs if s == seed]
        per_fold = {sc: defaultdict(list) for sc in scenarios}
        for fold in folds:
            net, meta = runner_v2.load_model(task, fold, seed)
            path = (ccd2_real.out_path if real else ccd2_run.out_path)(task.name, fold, seed)
            with np.load(path) as frozen:
                if not real and not np.array_equal(frozen[f"{dataset}/index"], np.arange(len(cd.X))):
                    raise ValueError(f"{dataset}: frozen confirmation order differs")
                for scenario in scenarios:
                    key = dataset if real else f"{dataset}/{scenario}"
                    pred, score = _score(task, dataset, cd, quant, scenario, net, meta)
                    per_fold[scenario]["V2-Distill"].append((pred, score))
                    for method in ("C", "CCD2"):
                        p, s = frozen[f"{key}/{method}/pred"], frozen[f"{key}/{method}/score"]
                        if len(p) != len(cd.X) or len(s) != len(cd.X):
                            raise ValueError(f"{dataset}: frozen {method} size differs")
                        per_fold[scenario][method].append((p, s))
        for scenario, entries in per_fold.items():
            for method, runs in entries.items():
                methods[scenario][method].append(tuple(np.mean(part, axis=0) for part in zip(*runs, strict=True)))
    for entries in methods.values():
        if len(entries["V2-Distill"]) > 1:
            pred = np.mean([p for p, _ in entries["V2-Distill"]], axis=0)
            score = np.mean([s for _, s in entries["V2-Distill"]], axis=0)
            entries["V2-Ens"] = [(pred, score)]
    return methods


def _diagnostic(task, cd, dataset, methods):
    labels = data.load_confirmation_labels(task.name, dataset)
    groups, reduce, first = _units(task, cd.subject, cd.record)
    labels = labels[first]
    bootstrap = stats.ClusterBootstrap(groups, task.bootstrap_resamples, task.bootstrap_seed)
    result = {}
    for scenario, entries in methods.items():
        red = {
            method: [(reduce(pred).argmax(1) != labels, reduce(score)) for pred, score in runs]
            for method, runs in entries.items()
        }

        def measure(runs, idx):
            return np.mean(
                [(1.0 - loss[idx].mean(), metrics.aurc(score[idx], loss[idx])) for loss, score in runs], axis=0
            )

        idx = np.arange(len(labels))
        point = {method: measure(runs, idx) for method, runs in red.items()}
        draws = np.array([[measure(runs, j) for runs in red.values()] for j in bootstrap.indices()])
        comparisons = {}
        for a in (method for method in ("V2-Distill", "V2-Ens") if method in red):
            for b in ("C", "CCD2"):
                delta = draws[:, list(red).index(a)] - draws[:, list(red).index(b)]
                comparisons[f"{a} - {b}"] = {
                    name: {"diff": float(point[a][i] - point[b][i]), "ci": list(stats.ci(delta[:, i]))}
                    for i, name in enumerate(("acc", "aurc"))
                }
        result[scenario] = {
            "methods": {method: dict(zip(("acc", "aurc"), map(float, v), strict=True)) for method, v in point.items()},
            "comparisons": comparisons,
        }
    return result


def _real(task, dataset, spec, entries):
    units = ccd2_real.units(task.name, dataset, spec.get("grade_column"))
    rankings = {name: [-units.reduce(s) for _, s in runs] for name, runs in entries.items()}
    rankings["missing-fraction"] = [units.missing_frac]
    if "noisy" in task.classes:
        noisy = task.classes.index("noisy")
        for name in ("C", "V2-Distill"):
            rankings[f"{name}-P(noisy)"] = [units.reduce(p[:, noisy]) for p, _ in entries[name]]
    settings = ccd2_real.settings()
    result = {}
    for name, contrast in spec["contrasts"].items():
        idx, y = ccd2_real._contrast(units, contrast)
        for subset, selection in (("all", np.ones(len(idx), bool)), ("complete", units.complete[idx])):
            selected, labels = idx[selection], y[selection]
            row = {"positive": int(labels.sum()), "negative": int((~labels).sum())}
            if not row["positive"] or not row["negative"]:
                result[f"{name}/{subset}"] = row
                continue
            boot = stats.ClusterBootstrap(units.group[selected], settings["resamples"], settings["bootstrap_seed"])
            scores = {key: ccd2_real._mean_auroc(v, selected, labels) for key, v in rankings.items()}
            comparisons = {}
            for baseline in ("C", "CCD2"):
                draws = boot.run(
                    lambda j, selected=selected, labels=labels, baseline=baseline: (
                        ccd2_real._mean_auroc(rankings["V2-Distill"], selected[j], labels[j])
                        - ccd2_real._mean_auroc(rankings[baseline], selected[j], labels[j])
                    )
                )
                comparisons[baseline] = {"diff": scores["V2-Distill"] - scores[baseline], "ci": list(stats.ci(draws))}
            result[f"{name}/{subset}"] = {**row, "auroc": scores, "V2-Distill vs": comparisons}
    return result


def evaluate():
    torch.set_num_threads(1)
    result = {"study": "Post-hoc v2 benchmark on frozen CCD confirmation cohorts", "diagnostic": {}, "real_faults": {}}
    ensure(RESULTS_V2)
    destination = RESULTS_V2 / "confirmation.json"
    real_sets = ccd2_real.settings()["sets"]
    for task_name in ("ECG12", "ECG1"):
        # Avoid retaining the training waveform corpus alongside the larger confirmation sets.
        td = data.load(task_name)
        task, quant = td.task, td.quanta
        del td
        data.load.cache_clear()
        diagnostic = config.ccd2_settings()["confirmation"].get(task_name, ())
        for dataset in diagnostic:
            cd = data.load_confirmation(task_name, dataset)
            log.info("v2 confirmation scoring %s/%s", task_name, dataset)
            methods = _predict_cohort(task, dataset, cd, quant, ccd2_run.confirm_scenarios(task))
            result["diagnostic"][dataset] = _diagnostic(task, cd, dataset, methods)
            del cd
        for dataset, spec in real_sets[task_name].items():
            cd = data.load_confirmation(task_name, dataset)
            log.info("v2 real-fault scoring %s/%s", task_name, dataset)
            entries = _predict_cohort(task, dataset, cd, quant, ("full",), real=True)["full"]
            del cd
            result["real_faults"][dataset] = _real(task, dataset, spec, entries)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
