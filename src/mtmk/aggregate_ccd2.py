"""Evaluate the CCD v2 study (docs/PREREGISTRATION_CCD2.md).

Confirmation labels are joined here, after every score file exists and its hash has been
recorded (``mtmk ccd2-hash``). Methods: A, C, C-mcd, C-ens (tasks with >= 2 seeds), CCD-v1,
C-TTME, C+FM, CCD2-noroute, CCD2. Per set and scenario: metrics (mean over seeds), 95%
subject-cluster bootstrap CIs, paired differences against C, flag rates, and for the
mixtures the risk at 80 percent coverage per assigned regime and the share of each regime
deferred. The primary family (four tests) uses 10,000 resamples, Holm correction and the
pre-registered minimum effect.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import defaultdict

import numpy as np

from . import config, data, metrics, stats
from .ccd2_run import OUT, out_path
from .paths import RESULTS, ensure
from .runner import jobs_for

log = logging.getLogger(__name__)
BASE = ("A", "C", "C-mcd", "CCD-v1", "C-TTME", "C+FM", "CCD2-noroute", "CCD2")
BOOT = ("aurc", "e_aurc", "risk@80", "acc")
BOOT_REG = ("aurc", "e_aurc", "risk@80")
COVER = 0.8
RESULT_DIR = RESULTS / "ccd2"


def score_hashes(task_names: list[str]) -> dict:
    """SHA-256 of every score file, written before any confirmation label is joined."""
    out = {}
    for t in task_names:
        for task, f, s in jobs_for(t):
            p = out_path(task, f, s)
            out[str(p.relative_to(OUT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    ensure(RESULT_DIR)
    (RESULT_DIR / "score_hashes.json").write_text(json.dumps(out, indent=1))
    return out


def _files(task_name):
    by_seed = defaultdict(list)
    for t, f, s in jobs_for(task_name):
        by_seed[s].append(np.load(out_path(t, f, s)))
    return by_seed


def _sets(files) -> list[str]:
    return sorted({k.split("/")[0] for k in files[0].files if k.endswith("/index")})


def _collect(task, by_seed, set_name):
    """-> index, per scenario: {method: [(pred, score) per seed]}, assigned, flags."""
    pooled = defaultdict(lambda: defaultdict(list))
    assigned, flags, index, ydev = {}, defaultdict(dict), None, None
    for s in sorted(by_seed):
        files = by_seed[s]
        is_dev = set_name == "dev"
        if is_dev:
            idx = np.concatenate([d["dev/index"] for d in files])
            order = np.argsort(idx, kind="stable")
            yd = np.concatenate([d["dev/y"] for d in files])[order]
        else:
            idx = files[0][f"{set_name}/index"]
            order = np.argsort(idx, kind="stable")
            yd = None
        if index is None:
            index, ydev = idx[order], yd
        elif not np.array_equal(index, idx[order]):
            raise AssertionError("seeds disagree on evaluation units")
        scen = sorted({k.split("/")[1] for k in files[0].files if k.startswith(f"{set_name}/") and k.count("/") >= 2})

        def get(key, files=files, order=order, is_dev=is_dev):
            if is_dev:
                return np.concatenate([d[key] for d in files])[order]
            return np.mean([d[key] for d in files], axis=0)[order]

        for sc in scen:
            k = f"{set_name}/{sc}"
            for m in BASE:
                if f"{k}/{m}/pred" in files[0].files:
                    pooled[sc][m].append((get(f"{k}/{m}/pred"), get(f"{k}/{m}/score")))
            if sc not in assigned:
                a = (
                    files[0][f"{k}/assigned"]
                    if is_dev is False
                    else np.concatenate([d[f"{k}/assigned"] for d in files])[order]
                )
                assigned[sc] = a
                for fl in ("fault", "unsupported"):
                    flags[sc][fl] = get(f"{k}/flag/{fl}").astype(float)
    if len(by_seed) >= 2 and config.load(task.name).kind == "cls":
        for sc in pooled:
            preds = np.mean([p for p, _ in pooled[sc]["C"]], axis=0)
            pooled[sc]["C-ens"] = [(preds, preds.max(1))]
    return index, ydev, pooled, assigned, flags


def _units(task, groups, records):
    if task.aggregate == "record":
        uniq, inv = np.unique(records, return_inverse=True)

        def reduce(a):
            out = np.zeros((len(uniq), *a.shape[1:]))
            np.add.at(out, inv, a)
            return out / np.bincount(inv, minlength=len(uniq)).reshape(-1, *([1] * (a.ndim - 1)))

        first = np.unique(inv, return_index=True)[1]
        return groups[first], reduce, first
    return groups, (lambda a: a), np.arange(len(groups))


def _loss(task, pred, y, slots):
    if task.kind == "cls":
        return (pred.argmax(1) != y).astype(float)
    return metrics.regression_loss(pred[:, slots], y[:, slots])


def _fast(task, pred, score, y, slots, idx):
    loss = _loss(task, pred[idx], y[idx], slots)
    curve = metrics.risk_curve(score[idx], loss)
    oracle = metrics.risk_curve(-loss, loss).mean()
    k = max(1, int(np.ceil(COVER * len(loss))))
    out = {"aurc": curve.mean(), "e_aurc": curve.mean() - oracle, "risk@80": curve[k - 1]}
    if task.kind == "cls":
        out["acc"] = 1 - loss.mean()
    return out


def evaluate(task_name: str, resamples: int | None = None) -> dict:
    task = config.load(task_name)
    td = data.load(task_name)
    by_seed = _files(task_name)
    out = {"task": task_name, "seeds": sorted(by_seed), "sets": {}}
    for set_name in _sets(by_seed[min(by_seed)]):
        index, ydev, pooled, assigned, flags = _collect(task, by_seed, set_name)
        if set_name == "dev":
            y, groups, records = ydev, td.subject[index], td.record[index]
        else:
            cd = data.load_confirmation(task_name, set_name)
            y = data.load_confirmation_labels(task_name, set_name)[index]
            groups, records = cd.subject[index], cd.record[index]
        groups, reduce, first = _units(task, groups, records)
        y = y if task.aggregate == "none" else y[first]
        slots = np.flatnonzero(np.isfinite(ydev).any(0)) if task.kind == "reg" else np.zeros(0, int)
        boot = stats.ClusterBootstrap(groups, resamples or task.bootstrap_resamples, task.bootstrap_seed)
        sres = {"units": len(y), "subjects": len(np.unique(groups)), "scenarios": {}}
        for sc, methods in pooled.items():
            red = {m: [(reduce(p), reduce(s)) for p, s in runs] for m, runs in methods.items()}
            res = {}
            for m, runs in red.items():
                if task.kind == "cls":
                    vals = [metrics.classification(p, y.astype(int), s) for p, s in runs]
                else:
                    vals = [
                        metrics.regression(p[:, slots], y[:, slots], s, [task.spec.slots[j] for j in slots])
                        for p, s in runs
                    ]
                res[m] = {k: {"mean": float(np.mean([v[k] for v in vals]))} for k in vals[0]}
            keys = BOOT if task.kind == "cls" else BOOT_REG
            samples = {m: {k: [] for k in keys} for m in red}
            for idx in boot.indices():
                for m, runs in red.items():
                    per = [_fast(task, p, s, y, slots, idx) for p, s in runs]
                    for k in keys:
                        samples[m][k].append(float(np.mean([q[k] for q in per])))
            comps = {}
            for m in red:
                for k in keys:
                    res[m][k]["ci"] = list(stats.ci(np.array(samples[m][k])))
                if m != "C":
                    d = np.array(samples[m]["aurc"]) - np.array(samples["C"]["aurc"])
                    comps[f"{m} - C"] = {
                        "diff": res[m]["aurc"]["mean"] - res["C"]["aurc"]["mean"],
                        "ci": list(stats.ci(d)),
                        "p": stats.p_two_sided(d),
                    }
            entry = {
                "methods": res,
                "vs_C_aurc": comps,
                "flag_rate": {k: float(reduce(v).mean()) for k, v in flags[sc].items()},
            }
            if sc in ("mix", "heldout_mix"):
                regime = assigned[sc] if task.aggregate == "none" else assigned[sc][first]
                entry["regimes"] = _regimes(task, red, y, slots, regime)
            sres["scenarios"][sc] = entry
        out["sets"][set_name] = sres
        log.info("ccd2 %s/%s evaluated", task_name, set_name)
    ensure(RESULT_DIR)
    (RESULT_DIR / f"{task_name}.json").write_text(json.dumps(out, indent=1))
    return out


def _regimes(task, red, y, slots, regime) -> dict:
    """Per assigned regime: risk of the kept units at 80 percent overall coverage, and the
    share of that regime's units deferred."""
    out = {}
    for m, runs in red.items():
        per = defaultdict(lambda: {"risk_kept": [], "deferred": []})
        for p, s in runs:
            loss = _loss(task, p, y, slots)
            keep = np.zeros(len(loss), bool)
            k = max(1, int(np.ceil(COVER * len(loss))))
            keep[np.argsort(-s, kind="stable")[:k]] = True
            for r in np.unique(regime):
                sel = regime == r
                per[r]["deferred"].append(float(1 - keep[sel].mean()))
                per[r]["risk_kept"].append(float(loss[sel & keep].mean()) if (sel & keep).any() else float("nan"))
        out[m] = {r: {k: float(np.nanmean(v)) for k, v in d.items()} for r, d in per.items()}
    return out


def primary() -> dict:
    st = config.ccd2_settings()
    method, comp, min_eff = st["method"], st["comparator"], float(st["primary_min_effect"])
    pv, rows = {}, {}
    for task_name, set_name, sc in st["primary"]:
        task = config.load(task_name)
        by_seed = _files(task_name)
        index, _, pooled, _, _ = _collect(task, by_seed, set_name)
        cd = data.load_confirmation(task_name, set_name)
        y = data.load_confirmation_labels(task_name, set_name)[index].astype(int)
        groups = cd.subject[index]
        boot = stats.ClusterBootstrap(groups, task.primary_resamples, task.bootstrap_seed + 1)

        def aurc(runs, idx, y=y):
            return float(np.mean([metrics.aurc(s[idx], (p[idx].argmax(1) != y[idx]).astype(float)) for p, s in runs]))

        full = np.arange(len(y))
        a, b = pooled[sc][comp], pooled[sc][method]
        gain = aurc(a, full) - aurc(b, full)
        d = np.array([aurc(a, i) - aurc(b, i) for i in boot.indices()])
        key = f"{task_name}/{set_name}/{sc}"
        pv[key] = stats.p_two_sided(d)
        rows[key] = {
            "aurc_C": aurc(a, full),
            "aurc_CCD2": aurc(b, full),
            "gain": gain,
            "ci": list(stats.ci(d)),
            "p": pv[key],
            "resamples": task.primary_resamples,
        }
    adj = stats.holm(pv)
    for k in rows:
        rows[k]["p_holm"] = adj[k]
        rows[k]["success"] = bool(adj[k] < 0.05 and rows[k]["gain"] >= min_eff)
    res = {
        "method": method,
        "comparator": comp,
        "min_effect": min_eff,
        "tests": rows,
        "all_success": all(r["success"] for r in rows.values()),
        "any_success": any(r["success"] for r in rows.values()),
    }
    ensure(RESULT_DIR)
    (RESULT_DIR / "primary.json").write_text(json.dumps(res, indent=1))
    return res
