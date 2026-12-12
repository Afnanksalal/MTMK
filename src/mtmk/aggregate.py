"""Pool out-of-fold predictions, compute metrics per method and scenario, and attach
subject-level bootstrap confidence intervals and paired comparisons.

Methods (selective score in brackets):
  A, B, C        each model's own confidence (max probability; minus predicted log-std)
  C+TS           C after temperature scaling on validation subjects
  C-gate         C ranked by the fraction of channels present (ties by confidence)
  C-mcd          C with MC dropout (10 passes): mean prediction, its confidence
  C-ens          mean of C over seeds (deep ensemble; tasks with >= 2 seeds only)
  CCD-SN         SelectiveNet head trained jointly, conditioned on channel coverage
  CCD            C with the coverage-conditioned deferral model (ours)
External sets are scored by the mean of the fold models. Headline numbers are the mean
over seeds; 95 percent CIs for AURC, risk at 80 percent
coverage and accuracy (MAE for regression) come from a cluster bootstrap over subjects
on the seed-averaged metric, paired across methods (C-ens is one model, no seed average).
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict

import numpy as np

from . import config, metrics, stats
from .data import load
from .paths import RESULTS, ensure
from .runner import jobs_for, run_path

log = logging.getLogger(__name__)

CLS_METHODS = ("A", "B", "C", "C+TS", "C-gate", "C-mcd", "C-ens", "CCD-SN", "CCD")
REG_METHODS = ("A", "B", "C", "C-gate", "C-mcd", "C-ens", "CCD-SN", "CCD")
PAIRS = (
    ("CCD", "C"),
    ("CCD", "C-mcd"),
    ("CCD", "C-ens"),
    ("CCD", "C-gate"),
    ("CCD", "C+TS"),
    ("CCD-SN", "C"),
    ("C", "A"),
    ("C", "B"),
)
BOOT_METRICS_CLS = ("aurc", "risk@80", "acc")
BOOT_METRICS_REG = ("aurc", "risk@80", "mae")
MISSING_SCENARIOS = ("chan75", "chan50", "chan25", "block", "stale", "quant", "limb6", "leadI")


class Pooled:
    """Out-of-fold arrays for one evaluation set, per seed and method."""

    def __init__(self, task: config.TaskConfig, set_name: str):
        self.task = task
        self.set = set_name
        self.index: np.ndarray | None = None
        self.y: np.ndarray | None = None
        # per scenario -> method -> list over seeds of (pred, score)
        self.data: dict[str, dict[str, list[tuple[np.ndarray, np.ndarray]]]] = defaultdict(lambda: defaultdict(list))
        self.c_preds: dict[str, list[np.ndarray]] = defaultdict(list)
        self.c_lstd: dict[str, list[np.ndarray]] = defaultdict(list)


def _load_runs(task_name: str, set_name: str) -> Pooled:
    task = config.load(task_name)
    pooled = Pooled(task, set_name)
    by_seed: dict[int, list] = defaultdict(list)
    for t, f, s in jobs_for(task_name):
        p = run_path(t, f, s)
        if not p.exists():
            raise FileNotFoundError(f"missing run {p}; run `mtmk run {task_name}`")
        by_seed[s].append(np.load(p))
    seeds = sorted(by_seed)
    for s in seeds:
        files = by_seed[s]
        if f"{set_name}/index" not in files[0].files:
            return pooled
        external = set_name == "external"
        if external:
            # every fold model scores the same external units: average the fold models
            idx = files[0][f"{set_name}/index"]
            for d in files[1:]:
                if not np.array_equal(d[f"{set_name}/index"], idx):
                    raise AssertionError("external units differ between folds")
            order = np.argsort(idx, kind="stable")
            y = files[0][f"{set_name}/y"]
        else:
            idx = np.concatenate([d[f"{set_name}/index"] for d in files])
            y = np.concatenate([d[f"{set_name}/y"] for d in files])
            order = np.argsort(idx, kind="stable")
        if pooled.index is None:
            pooled.index, pooled.y = idx[order], y[order]
        elif not np.array_equal(pooled.index, idx[order]):
            raise AssertionError("seeds do not share the same evaluation units")

        def cat(key, files=files, order=order, external=external):
            if external:
                return np.mean([d[key] for d in files], axis=0)[order]
            return np.concatenate([d[key] for d in files])[order]

        for sc in task.scenarios:
            k = f"{set_name}/{sc}"
            cov = cat(f"{k}/coverage")
            for v in ("A", "B", "C"):
                pooled.data[sc][v].append((cat(f"{k}/{v}/pred"), cat(f"{k}/{v}/conf")))
            pc, cc = cat(f"{k}/C/pred"), cat(f"{k}/C/conf")
            pooled.data[sc]["C-gate"].append((pc, cov + 1e-3 * (cc - cc.min()) / (np.ptp(cc) + 1e-12)))
            pooled.data[sc]["CCD"].append((pc, cat(f"{k}/C/defer")))
            pooled.data[sc]["CCD-SN"].append((cat(f"{k}/CCD/pred"), cat(f"{k}/CCD/sel")))
            pooled.data[sc]["C-mcd"].append((cat(f"{k}/C/mcd_pred"), cat(f"{k}/C/mcd_conf")))
            if task.kind == "cls":
                pt = cat(f"{k}/C/pred_ts")
                pooled.data[sc]["C+TS"].append((pt, pt.max(1)))
            else:
                pooled.c_lstd[sc].append(cat(f"{k}/C/logstd"))
            pooled.c_preds[sc].append(pc)
    return pooled


def _ensemble(pooled: Pooled, sc: str, target_slots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    preds = np.stack(pooled.c_preds[sc])
    if pooled.task.kind == "cls":
        p = preds.mean(0)
        return p, p.max(1)
    var = np.exp(2 * np.stack(pooled.c_lstd[sc])).mean(0) + preds.var(0)
    return preds.mean(0), -0.5 * np.log(var[:, target_slots]).mean(1)


def _units(task: config.TaskConfig, td, index: np.ndarray):
    """Evaluation units: samples, or records for record-level tasks. Returns (groups, reducer)."""
    if task.aggregate == "record":
        rec = td.record[index]
        uniq, inv = np.unique(rec, return_inverse=True)

        def reduce(a: np.ndarray) -> np.ndarray:
            out = np.zeros((len(uniq), *a.shape[1:]), dtype=np.float64)
            np.add.at(out, inv, a)
            cnt = np.bincount(inv, minlength=len(uniq)).reshape(-1, *([1] * (a.ndim - 1)))
            return out / cnt

        first = np.unique(inv, return_index=True)[1]
        return td.subject[index][first], reduce, first
    return td.subject[index], (lambda a: a), np.arange(len(index))


def _metric_fn(task: config.TaskConfig, names):
    if task.kind == "cls":
        return lambda pred, y, score: metrics.classification(pred, y.astype(int), score)
    return lambda pred, y, score: metrics.regression(pred, y, score, names)


def _fast(task: config.TaskConfig, pred, y, score, idx) -> dict:
    p, yy, s = pred[idx], y[idx], score[idx]
    if task.kind == "cls":
        yy = yy.astype(int)
        loss = (p.argmax(1) != yy).astype(float)
        curve = metrics.risk_curve(s, loss)
        k = max(1, int(np.ceil(0.8 * len(loss))))
        return {"aurc": curve.mean(), "risk@80": curve[k - 1], "acc": 1 - loss.mean()}
    loss = metrics.regression_loss(p, yy)
    curve = metrics.risk_curve(s, loss)
    k = max(1, int(np.ceil(0.8 * len(loss))))
    return {"aurc": curve.mean(), "risk@80": curve[k - 1], "mae": loss.mean()}


def evaluate_set(task_name: str, set_name: str) -> dict | None:
    task = config.load(task_name)
    td = load(task_name)
    pooled = _load_runs(task_name, set_name)
    if pooled.index is None:
        return None
    groups, reduce, first = _units(task, td, pooled.index)
    y = pooled.y if task.aggregate == "none" else pooled.y[first]
    if task.kind == "reg":
        target_slots = np.flatnonzero(np.isfinite(pooled.y).any(0))
        names = [task.spec.slots[j] for j in target_slots]
        y_eval = y[:, target_slots]
    else:
        target_slots, names, y_eval = np.zeros(0, int), [], y
    methods = CLS_METHODS if task.kind == "cls" else REG_METHODS
    if len(task.protocol.seeds) < 2:
        methods = tuple(m for m in methods if m != "C-ens")
    full_fn = _metric_fn(task, names)
    boot = stats.ClusterBootstrap(groups, task.bootstrap_resamples, task.bootstrap_seed)
    boot_metrics = BOOT_METRICS_CLS if task.kind == "cls" else BOOT_METRICS_REG
    out = {
        "task": task_name,
        "set": set_name,
        "units": int(len(y)),
        "subjects": int(len(np.unique(groups))),
        "unit": "record" if task.aggregate == "record" else "window",
        "seeds": list(task.protocol.seeds),
        "scenarios": {},
    }
    if task.kind == "cls":
        out["class_counts"] = {task.classes[k]: int(np.sum(y == k)) for k in range(len(task.classes))}
    for sc in task.scenarios:
        per_method: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for m in methods:
            if m == "C-ens":
                p, s = _ensemble(pooled, sc, target_slots)
                runs = [(p, s)]
            else:
                runs = pooled.data[sc][m]
            red = []
            for p, s in runs:
                p = reduce(p)
                s = reduce(s)
                if task.kind == "reg":
                    p = p[:, target_slots]
                red.append((p, s))
            per_method[m] = red
        res: dict[str, dict] = {}
        for m, runs in per_method.items():
            vals = [full_fn(p, y_eval, s) for p, s in runs]
            res[m] = {
                k: {
                    "mean": float(np.mean([v[k] for v in vals])),
                    "seed_sd": float(np.std([v[k] for v in vals])) if len(vals) > 1 else 0.0,
                }
                for k in vals[0]
            }
        # bootstrap: seed-averaged metric per resample, paired across methods
        samples = {m: {k: [] for k in boot_metrics} for m in methods}
        for idx in boot.indices():
            for m, runs in per_method.items():
                acc = defaultdict(list)
                for p, s in runs:
                    f = _fast(task, p, y_eval, s, idx)
                    for k in boot_metrics:
                        acc[k].append(f[k])
                for k in boot_metrics:
                    samples[m][k].append(float(np.nanmean(acc[k])))
        for m in methods:
            for k in boot_metrics:
                lo, hi = stats.ci(np.array(samples[m][k]))
                res[m][k]["ci"] = [lo, hi]
        comps = {}
        for a, b in PAIRS:
            if a in samples and b in samples:
                comps[f"{a} - {b}"] = {}
                for k in ("aurc", "risk@80"):
                    d = np.array(samples[a][k]) - np.array(samples[b][k])
                    comps[f"{a} - {b}"][k] = {
                        "diff": res[a][k]["mean"] - res[b][k]["mean"],
                        "ci": list(stats.ci(d)),
                        "p": stats.p_two_sided(d),
                    }
        out["scenarios"][sc] = {"methods": res, "comparisons": comps}
    # per-dataset breakdown at full coverage and under every scenario, point estimates
    ds = td.dataset[pooled.index][first]
    if len(np.unique(ds)) > 1:
        out["per_dataset"] = {}
        for d in np.unique(ds):
            sel = ds == d
            out["per_dataset"][str(d)] = {}
            for sc in task.scenarios:
                out["per_dataset"][str(d)][sc] = {}
                for m in ("C", "CCD", "A"):
                    runs = [(reduce(p), reduce(s)) for p, s in pooled.data[sc][m]]
                    vals = []
                    for p, s in runs:
                        p2 = p[:, target_slots] if task.kind == "reg" else p
                        vals.append(full_fn(p2[sel], y_eval[sel], s[sel]))
                    out["per_dataset"][str(d)][sc][m] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
    return out


def primary_test(task_name: str, set_name: str = "test") -> dict:
    """CCD - C in AURC under each missingness scenario, with a larger paired cluster bootstrap
    (``primary_resamples``) so p-values can survive the Holm correction over the family."""
    task = config.load(task_name)
    td = load(task_name)
    pooled = _load_runs(task_name, set_name)
    groups, reduce, first = _units(task, td, pooled.index)
    y = pooled.y if task.aggregate == "none" else pooled.y[first]
    slots = np.flatnonzero(np.isfinite(pooled.y).any(0)) if task.kind == "reg" else None
    y_eval = y[:, slots] if task.kind == "reg" else y.astype(int)
    boot = stats.ClusterBootstrap(groups, task.primary_resamples, task.bootstrap_seed + 1)
    out = {}
    for sc in task.scenarios:
        if sc not in MISSING_SCENARIOS:
            continue
        losses = {}
        for m in ("C", "CCD"):
            runs = []
            for p, s in pooled.data[sc][m]:
                p, s = reduce(p), reduce(s)
                if task.kind == "cls":
                    loss = (p.argmax(1) != y_eval).astype(float)
                else:
                    loss = metrics.regression_loss(p[:, slots], y_eval)
                runs.append((s, loss))
            losses[m] = runs

        def aurc_mean(runs, idx):
            return float(np.mean([metrics.aurc(s[idx], loss[idx]) for s, loss in runs]))

        full = np.arange(len(y_eval))
        diff = aurc_mean(losses["CCD"], full) - aurc_mean(losses["C"], full)
        d = np.array([aurc_mean(losses["CCD"], i) - aurc_mean(losses["C"], i) for i in boot.indices()])
        out[sc] = {
            "diff": diff,
            "ci": list(stats.ci(d)),
            "p": stats.p_two_sided(d),
            "resamples": task.primary_resamples,
        }
    return out


def update_primary(task_name: str) -> None:
    path = RESULTS / f"{task_name}.json"
    res = json.loads(path.read_text())
    res["primary"] = primary_test(task_name)
    path.write_text(json.dumps(res, indent=1))
    log.info("primary test written for %s", task_name)


def training_summary(task_name: str) -> dict:
    fits = defaultdict(list)
    temps = []
    fallbacks = 0
    for t, f, s in jobs_for(task_name):
        meta = json.loads(str(np.load(run_path(t, f, s))["meta"]))
        for fi in meta["fits"]:
            fits[fi["variant"]].append(fi)
        temps.append(meta["temperature"])
        fallbacks += int(meta["deferral"]["fallback"])
    return {
        "params": {v: fits[v][0]["params"] for v in fits},
        "epochs_median": {v: float(np.median([x["best_epoch"] for x in fits[v]])) for v in fits},
        "train_seconds_total": float(sum(x["seconds"] for v in fits for x in fits[v])),
        "temperature_median": float(np.nanmedian(temps)) if np.isfinite(temps).any() else None,
        "deferral_fallbacks": fallbacks,
        "jobs": len(jobs_for(task_name)),
    }


def aggregate(task_name: str) -> dict:
    task = config.load(task_name)
    res = {
        "task": task_name,
        "description": task.description,
        "input": task.input,
        "kind": task.kind,
        "classes": list(task.classes),
        "datasets": list(task.datasets),
        "external_datasets": list(task.external),
        "protocol": {"kind": task.protocol.kind, "folds": task.protocol.folds, "seeds": list(task.protocol.seeds)},
        "training": training_summary(task_name),
        "test": evaluate_set(task_name, "test"),
    }
    res["primary"] = primary_test(task_name)
    ext = evaluate_set(task_name, "external") if task.external else None
    if ext:
        res["external_set"] = ext
    ensure(RESULTS)
    (RESULTS / f"{task_name}.json").write_text(json.dumps(res, indent=1))
    log.info("wrote results/%s.json", task_name)
    return res


def primary_family(task_names: list[str]) -> dict:
    """Holm-adjusted p-values for the primary hypothesis: CCD lowers AURC versus C under
    missingness, over every task and missingness scenario (test sets)."""
    pv = {}
    rows = {}
    for t in task_names:
        r = json.loads((RESULTS / f"{t}.json").read_text())
        for sc, c in r["primary"].items():
            key = f"{t}/{sc}"
            pv[key] = c["p"]
            rows[key] = c
    adj = stats.holm(pv)
    out = {k: {**rows[k], "p_holm": adj[k]} for k in pv}
    (RESULTS / "primary_family.json").write_text(json.dumps(out, indent=1))
    return out
