"""Does pooling new datasets into training help the original ones?

For each (base task, pooled task) pair in ``configs/tasks.json`` key ``pooling``, the
windows of every dataset that both tasks hold are matched by content hash (the build
manifest's ``sha1`` of input and label), so the comparison is on identical inputs. For each
shared dataset and test scenario: accuracy and AURC of methods C and CCD under the base
models and under the pooled models (metric per seed on the out-of-fold predictions, mean over
seeds), and the paired difference pooled - base with a subject-cluster bootstrap CI.

Datasets only in the pooled task are reported on their own (no base to compare against).
External datasets of the pooled task are reported from its external set.
Output: ``results/pooling.json``.
"""

from __future__ import annotations

import csv
import json
import logging
from collections import defaultdict

import numpy as np

from . import config, metrics, stats
from .paths import PROCESSED, RESULTS, ensure
from .runner import jobs_for, run_path

log = logging.getLogger(__name__)
METHODS = ("C", "CCD")
RESAMPLES = 2000
BOOT_SEED = 11


def pairs() -> list[tuple[str, str]]:
    return [tuple(p) for p in config._raw().get("pooling", [])]


def _manifest(task_name: str) -> dict[str, np.ndarray]:
    with (PROCESSED / f"manifest_{task_name}.csv").open() as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([r[k] for r in rows]) for k in ("subject", "dataset", "sha1", "role")}


def _predictions(task_name: str, set_name: str = "test"):
    """-> manifest, scenario -> method -> {seed: (prob [N, K], conf [N])} indexed like the build
    arrays, and y [N]. External units are scored by every fold model of a seed; their
    predictions are averaged over the folds, as in ``aggregate``."""
    man = _manifest(task_name)
    n = len(man["sha1"])
    acc: dict = defaultdict(lambda: defaultdict(dict))
    y = np.full(n, -1, dtype=np.int64)
    for t, f, s in jobs_for(task_name):
        z = np.load(run_path(t, f, s))
        if f"{set_name}/index" not in z.files:
            continue
        idx = z[f"{set_name}/index"]
        y[idx] = z[f"{set_name}/y"]
        scen = sorted({k.split("/")[1] for k in z.files if k.startswith(f"{set_name}/") and k.count("/") >= 3})
        for sc in scen:
            for m in METHODS:
                key = f"{set_name}/{sc}/{m}"
                if f"{key}/pred" not in z.files:
                    continue
                p, c = z[f"{key}/pred"], z[f"{key}/conf"]
                if s not in acc[sc][m]:
                    acc[sc][m][s] = [np.zeros((n, p.shape[1])), np.zeros(n), np.zeros(n)]
                a = acc[sc][m][s]
                a[0][idx] += p
                a[1][idx] += c
                a[2][idx] += 1
    out: dict = defaultdict(dict)
    for sc, per_m in acc.items():
        for m, per_s in per_m.items():
            out[sc][m] = {}
            for s, (ps, cs, k) in per_s.items():
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[sc][m][s] = (ps / k[:, None], cs / k)
    return man, out, y


def _metric(prob, conf, y, idx):
    pred = prob[idx].argmax(1)
    loss = (pred != y[idx]).astype(float)
    return np.array([1 - loss.mean(), metrics.aurc(conf[idx], loss)])


def _seed_mean(per_seed: dict, y, idx):
    return np.mean([_metric(p, c, y, idx) for p, c in per_seed.values()], axis=0)


def compare(base: str, pooled: str) -> dict:
    if config.load(base).kind != "cls" or config.load(pooled).kind != "cls":
        raise ValueError("pooling comparison is defined for classification tasks")
    mb, pb, yb = _predictions(base)
    mp, pp, yp = _predictions(pooled)
    pos_b = {h: i for i, h in enumerate(mb["sha1"])}
    res: dict = {"base": base, "pooled": pooled, "shared": {}, "pooled_only": {}, "external": {}}
    shared = sorted(set(config.load(base).datasets) & set(config.load(pooled).datasets))
    for ds in shared:
        ip = np.flatnonzero((mp["dataset"] == ds) & (mp["role"] == "cv"))
        keep = np.array([h in pos_b for h in mp["sha1"][ip]])
        ip = ip[keep]
        ib = np.array([pos_b[h] for h in mp["sha1"][ip]], dtype=int)
        if not np.array_equal(yb[ib], yp[ip]):
            raise AssertionError(f"{ds}: matched windows disagree on labels")
        row = {"windows": int(len(ip)), "unmatched_pooled_windows": int((~keep).sum()), "scenarios": {}}
        boot = stats.ClusterBootstrap(mp["subject"][ip], RESAMPLES, BOOT_SEED)
        for sc in sorted(set(pb) & set(pp)):
            cell = {}
            for m in METHODS:
                if m not in pb[sc] or m not in pp[sc]:
                    continue
                vb = _seed_mean(pb[sc][m], yb, ib)
                vp = _seed_mean(pp[sc][m], yp, ip)
                d = boot.run(
                    lambda b, m=m, sc=sc, ip=ip, ib=ib: (
                        _seed_mean(pp[sc][m], yp, ip[b]) - _seed_mean(pb[sc][m], yb, ib[b])
                    )
                )
                cell[m] = {
                    "base": {"acc": vb[0], "aurc": vb[1]},
                    "pooled": {"acc": vp[0], "aurc": vp[1]},
                    "diff_acc": {
                        "value": vp[0] - vb[0],
                        "ci": list(stats.ci(d[:, 0])),
                        "p": stats.p_two_sided(d[:, 0]),
                    },
                    "diff_aurc": {
                        "value": vp[1] - vb[1],
                        "ci": list(stats.ci(d[:, 1])),
                        "p": stats.p_two_sided(d[:, 1]),
                    },
                }
            row["scenarios"][sc] = cell
        res["shared"][ds] = row
    for ds in sorted(set(config.load(pooled).datasets) - set(shared)):
        ip = np.flatnonzero((mp["dataset"] == ds) & (mp["role"] == "cv"))
        res["pooled_only"][ds] = _alone(pp, yp, ip, mp["subject"])
    if config.load(pooled).external:
        me, pe, ye = _predictions(pooled, "external")
        for ds in config.load(pooled).external:
            ie = np.flatnonzero(me["dataset"] == ds)
            res["external"][ds] = _alone(pe, ye, ie, me["subject"])
    return res


def _alone(pred, y, idx, subject) -> dict:
    row = {"windows": int(len(idx)), "subjects": int(len(set(subject[idx]))), "scenarios": {}}
    boot = stats.ClusterBootstrap(subject[idx], RESAMPLES, BOOT_SEED)
    for sc in sorted(pred):
        cell = {}
        for m, per_seed in pred[sc].items():
            v = _seed_mean(per_seed, y, idx)
            d = boot.run(lambda b, per_seed=per_seed: _seed_mean(per_seed, y, idx[b]))
            cell[m] = {"acc": v[0], "acc_ci": list(stats.ci(d[:, 0])), "aurc": v[1], "aurc_ci": list(stats.ci(d[:, 1]))}
        row["scenarios"][sc] = cell
    return row


def run(selected: list[tuple[str, str]] | None = None) -> dict:
    """Compare the given pairs (default: all configured) and merge into results/pooling.json."""
    path = RESULTS / "pooling.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for b, p in selected or pairs():
        out[f"{b}->{p}"] = compare(b, p)
    ensure(RESULTS)
    (RESULTS / "pooling.json").write_text(json.dumps(out, indent=1))
    return out
