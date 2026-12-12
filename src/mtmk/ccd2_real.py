"""CCD v2 on real sensor faults (docs/PREREGISTRATION_CCD2_REAL.md).

The models and the CCD v2 method are unchanged from the ``ccd2-prereg`` study. What is new is
the data: recordings whose faults were graded by people, not simulated. No simulated fault is
added (scenario ``full``); the grade is the outcome, the method's deferral score is the
predictor.

Steps, each its own CLI command so the blind order is enforced by files on disk:

1. ``build``: confirmation inputs and grades into separate files (``build.build_confirmation``).
2. ``run``: every saved (task, fold, seed) model pair scores the inputs. Grades are not read.
3. ``hash``: SHA-256 of every score file, written to ``results/ccd2_real/score_hashes.json``.
4. ``evaluate``: refuses to run unless every score file still matches its recorded hash, then
   joins the grades and computes the pre-registered family.

Endpoint: for a contrast (faulty grade vs clean grade), AUROC of the deferral ranking, i.e. of
minus each method's confidence score, with the faulty grade as the positive class. Per seed the
scores of the fold models are averaged (as in the CCD v2 study), units are records, AUROC is
computed per seed and averaged over seeds. Cluster bootstrap over subjects (patients for Noise
Holter, recordings for CinC 2011).
"""

from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing as mp
import os
import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import rankdata

from . import config, data, stats
from .ccd2 import CCD2
from .ccd2_run import EVAL_CHUNK, _load_models, _score_chunk
from .paths import ARTIFACTS, RESULTS, ensure
from .runner import jobs_for
from .train import fill_values

log = logging.getLogger(__name__)
OUT = ARTIFACTS / "ccd2_real"
RESULT_DIR = RESULTS / "ccd2_real"
SCENARIO = "full"
METHODS = ("A", "C", "C-mcd", "CCD-v1", "C-TTME", "C+FM", "CCD2-noroute", "CCD2")


def settings() -> dict:
    """The frozen real-fault study settings (configs/tasks.json, key 'ccd2_real')."""
    return dict(config._raw()["ccd2_real"])


def out_path(task: str, fold: int, seed: int):
    return OUT / task / f"f{fold}_s{seed}.npz"


def jobs() -> list[tuple[str, int, int]]:
    return [j for t in settings()["sets"] for j in jobs_for(t)]


# ------------------------------------------------------------------ build


def build(workers: int = 4) -> list[dict]:
    from .build import build_confirmation

    return [build_confirmation(t, ds, workers=workers) for t, sets in settings()["sets"].items() for ds in sets]


# ------------------------------------------------------------------ score


def run_job(task_name: str, fold: int, seed: int, threads: int = 1) -> str:
    torch.set_num_threads(threads)
    path = out_path(task_name, fold, seed)
    if path.exists():
        return f"skip {task_name} {path.name}"
    ensure(path.parent)
    lock = path.with_suffix(".lock")
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        return f"busy {task_name} {path.name}"
    try:
        return _run_job(task_name, fold, seed, path)
    finally:
        lock.unlink(missing_ok=True)


def _run_job(task_name, fold, seed, path) -> str:
    t0 = time.time()
    task = config.load(task_name)
    st = config.ccd2_settings()
    td = data.load(task_name)
    fi = data.fold_index(td, fold)
    nets, scaler, meta = _load_models(task, fold, seed)
    slots = np.array(meta["target_slots"], dtype=int)
    fills = {v: fill_values(v, scaler.median, scaler.iqr) for v in ("A", "C")}
    # Fitted exactly as in ccd2_run: same data, same seed, so the method is the frozen one.
    model = CCD2.fit(
        task,
        nets["A"],
        nets["C"],
        scaler,
        td.X,
        td.M,
        td.quanta,
        fi.train,
        fi.val,
        slots,
        fills,
        seed=1000 * fold + seed,
    )
    arrays: dict[str, np.ndarray] = {}
    sizes = {}
    for ds in settings()["sets"][task_name]:
        cd = data.load_confirmation(task_name, ds)
        sizes[ds] = len(cd.X)
        parts: dict[str, list[np.ndarray]] = defaultdict(list)
        for start in range(0, len(cd.X), EVAL_CHUNK):
            sl = slice(start, start + EVAL_CHUNK)
            out = _score_chunk(
                task, st, model, nets, scaler, fills, slots, meta, td.quanta, ds, SCENARIO, start,
                cd.X[sl], cd.M[sl], cd.record[sl],
            )  # fmt: skip
            for k, v in out.items():
                parts[k].append(v)
        for k, v in parts.items():
            arrays[f"{ds}/{k}"] = np.concatenate(v)
    info = {"task": task_name, "fold": fold, "seed": seed, "ccd2": model.to_dict(), "sets": sizes}
    info["seconds"] = round(time.time() - t0, 1)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, meta=np.array(json.dumps(info)), **arrays)
    tmp.rename(path)
    return f"done {task_name} f{fold} s{seed} in {info['seconds']}s"


def _job(args):
    from . import log as logsetup

    logsetup.setup()
    try:
        return run_job(*args)
    except Exception as exc:
        log.exception("ccd2_real job %s failed", args)
        return f"FAILED {args}: {type(exc).__name__}: {exc}"


def run_all(workers: int = 2, threads: int = 1) -> list[str]:
    todo = [(*j, threads) for j in jobs() if not out_path(*j).exists()]
    log.info("ccd2_real: %d jobs, %d to run", len(jobs()), len(todo))
    results = []
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=2) as pool:
        for r in pool.imap_unordered(_job, todo):
            log.info(r)
            results.append(r)
    failed = [r for r in results if r.startswith("FAILED")]
    if failed:
        raise RuntimeError(f"{len(failed)} ccd2_real jobs failed: {failed[:3]}")
    return results


# ------------------------------------------------------------------ hash


def _hash(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score_hashes() -> dict:
    """SHA-256 of every score file, written before any grade is joined."""
    missing = [out_path(*j) for j in jobs() if not out_path(*j).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} score files missing, first {missing[0]}")
    out = {str(out_path(*j).relative_to(OUT)): _hash(out_path(*j)) for j in jobs()}
    ensure(RESULT_DIR)
    (RESULT_DIR / "score_hashes.json").write_text(json.dumps(out, indent=1))
    return out


def verify_hashes() -> None:
    p = RESULT_DIR / "score_hashes.json"
    if not p.exists():
        raise RuntimeError("no score_hashes.json: run the hash step before joining grades")
    recorded = json.loads(p.read_text())
    for j in jobs():
        rel = str(out_path(*j).relative_to(OUT))
        if recorded.get(rel) != _hash(out_path(*j)):
            raise RuntimeError(f"score file {rel} changed after its hash was recorded")


# ------------------------------------------------------------------ evaluate


def auroc(pos_score: np.ndarray, y: np.ndarray) -> float:
    """AUROC of ``pos_score`` for y == 1 (Mann-Whitney, ties count one half)."""
    y = np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(pos_score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@dataclass
class Units:
    """Record-level evaluation units of one confirmation set."""

    group: np.ndarray  # cluster per unit (bootstrap)
    grade: np.ndarray  # grade code per unit
    complete: np.ndarray  # True when no input value of the unit is missing
    missing_frac: np.ndarray  # share of missing input values (reference baseline)
    reduce: object  # window array -> unit array (mean over a record's windows)


def units(task_name: str, ds: str, grade_column: int | None) -> Units:
    task = config.load(task_name)
    cd = data.load_confirmation(task_name, ds)
    y = data.load_confirmation_labels(task_name, ds)
    grade = y[:, grade_column] if grade_column is not None else y
    key = cd.record if task.aggregate == "record" else np.arange(len(cd.X)).astype(str)
    uniq, inv = np.unique(key, return_inverse=True)
    count = np.bincount(inv, minlength=len(uniq)).astype(float)

    def reduce(a):
        a = np.asarray(a, float)
        out = np.zeros((len(uniq), *a.shape[1:]))
        np.add.at(out, inv, a)
        return out / count.reshape(-1, *([1] * (a.ndim - 1)))

    first = np.unique(inv, return_index=True)[1]
    g = grade[first]
    if not np.all(reduce(grade.astype(float)) == g):
        raise AssertionError(f"{ds}: grade varies within a record")
    miss = (~cd.M).reshape(len(cd.M), -1).mean(1)
    return Units(cd.subject[first], g.astype(int), reduce(miss) == 0, reduce(miss), reduce)


def _scores(task_name: str, ds: str, u: Units) -> dict[str, list[np.ndarray]]:
    """method -> per seed: unit-level deferral ranking (higher = defer first)."""
    by_seed = defaultdict(list)
    for t, f, s in jobs_for(task_name):
        by_seed[s].append(np.load(out_path(t, f, s)))
    task = config.load(task_name)
    out: dict[str, list[np.ndarray]] = defaultdict(list)
    for s in sorted(by_seed):
        files = by_seed[s]

        def mean(key, files=files):
            return np.mean([d[f"{ds}/{key}"] for d in files], axis=0)

        for m in METHODS:
            if f"{ds}/{m}/score" in files[0].files:
                out[m].append(-u.reduce(mean(f"{m}/score")))
        for fl in ("fault", "unsupported"):
            out[f"flag/{fl}"].append(u.reduce(mean(f"flag/{fl}").astype(float)))
        if "noisy" in task.classes:
            k = task.classes.index("noisy")
            out["C-P(noisy)"].append(u.reduce(mean("C/pred")[:, k]))
    return out


def _contrast(u: Units, contrast: dict) -> tuple[np.ndarray, np.ndarray]:
    """-> (unit index of the contrast, binary target: 1 = faulty grade)."""
    pos, neg = set(contrast["positive"]), set(contrast["negative"])
    idx = np.flatnonzero(np.isin(u.grade, list(pos | neg)))
    return idx, np.isin(u.grade[idx], list(pos)).astype(int)


def _mean_auroc(per_seed: list[np.ndarray], idx: np.ndarray, t: np.ndarray) -> float:
    return float(np.mean([auroc(s[idx], t) for s in per_seed]))


def evaluate(resamples: int | None = None) -> dict:
    verify_hashes()
    st = settings()
    n_boot = int(resamples or st["resamples"])
    results: dict = {"settings": st, "sets": {}}
    tests: dict[str, dict] = {}
    for task_name, sets in st["sets"].items():
        for ds, spec in sets.items():
            u = units(task_name, ds, spec.get("grade_column"))
            sc = _scores(task_name, ds, u)
            res = {
                "units": int(len(u.grade)),
                "grades": {str(k): int(v) for k, v in zip(*np.unique(u.grade, return_counts=True), strict=True)},
            }
            res["complete_units"] = int(u.complete.sum())
            res["contrasts"] = {}
            for cname, contrast in spec["contrasts"].items():
                for subset in ("all", "complete"):
                    idx, t = _contrast(u, contrast)
                    if subset == "complete":
                        keep = u.complete[idx]
                        idx, t = idx[keep], t[keep]
                    row = {"n_positive": int(t.sum()), "n_negative": int(len(t) - t.sum())}
                    row["auroc"] = {m: _mean_auroc(v, idx, t) for m, v in sc.items()}
                    row["auroc"]["missing-fraction"] = auroc(u.missing_frac[idx], t)
                    row["flag_rate"] = {
                        fl: {"positive": float(np.mean([v[idx][t == 1].mean() for v in sc[f"flag/{fl}"]])),
                             "negative": float(np.mean([v[idx][t == 0].mean() for v in sc[f"flag/{fl}"]]))}
                        for fl in ("fault", "unsupported")
                    }  # fmt: skip
                    boot = stats.ClusterBootstrap(u.group[idx], n_boot, int(st["bootstrap_seed"]))
                    diffs = {}
                    for m in [k for k in sc if not k.startswith("flag/")]:
                        if m == st["comparator"]:
                            continue
                        d = boot.run(
                            lambda b, m=m, idx=idx, t=t, sc=sc: (
                                _mean_auroc(sc[m], idx[b], t[b]) - _mean_auroc(sc[st["comparator"]], idx[b], t[b])
                            )
                        )
                        point = row["auroc"][m] - row["auroc"][st["comparator"]]
                        lo, hi = stats.ci(d)
                        diffs[m] = {"diff": point, "ci": [lo, hi], "p": stats.p_two_sided(d)}
                    row[f"vs_{st['comparator']}"] = diffs
                    res["contrasts"][f"{cname}/{subset}"] = row
                    key = f"{task_name}/{ds}/{cname}/{subset}"
                    if [task_name, ds, cname, subset] in [list(p) for p in st["primary"]]:
                        tests[key] = diffs[st["method"]]
            results["sets"][f"{task_name}/{ds}"] = res
    adj = stats.holm({k: v["p"] for k, v in tests.items()})
    family = {}
    for k, v in tests.items():
        ok = bool(adj[k] < 0.05 and v["diff"] >= float(st["primary_min_effect"]))
        family[k] = {**v, "p_holm": adj[k], "success": ok}
    results["primary"] = {
        "tests": family,
        "supported": bool(family) and all(f["success"] for f in family.values()),
        "rule": "every test needs Holm p < 0.05 and AUROC gain >= primary_min_effect",
    }
    ensure(RESULT_DIR)
    (RESULT_DIR / "evaluation.json").write_text(json.dumps(results, indent=1))
    (RESULT_DIR / "primary.json").write_text(json.dumps(results["primary"], indent=1))
    return results


__all__ = ["auroc", "build", "evaluate", "run_all", "score_hashes", "verify_hashes"]
