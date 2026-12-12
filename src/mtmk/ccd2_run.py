"""Score the CCD v2 study for one trained (task, fold, seed) model pair (A and C).

No model is retrained. CCD v2's components are fitted on the job's training subjects
(fault thresholds, layout support) and on unlabelled validation windows (SIRC constants).
Sets: 'dev' = the job's held-out test fold (development data since v1); each confirmation
dataset of the task (inputs only; labels live in a separate file and are not read here).
Scenario draws depend on (task, set, scenario) only, so every method, fold and seed sees
the same inputs. Output: artifacts/ccd2/<task>/f<fold>_s<seed>.npz.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import time

import numpy as np
import torch

from . import config, data, missingness, selective
from .ccd2 import CCD2, _run
from .models import for_task
from .paths import ARTIFACTS, MODELS, ensure
from .runner import jobs_for
from .scaling import RobustScaler
from .train import fill_values, make_input, predict

log = logging.getLogger(__name__)
OUT = ARTIFACTS / "ccd2"


def out_path(task: str, fold: int, seed: int):
    return OUT / task / f"f{fold}_s{seed}.npz"


def dev_scenarios(task: config.TaskConfig) -> list[str]:
    return [*task.scenarios, "mix", "heldout_mix", *missingness.faults_for(task)]


def confirm_scenarios(task: config.TaskConfig) -> list[str]:
    base = list(config.ccd2_settings()["confirm_scenarios"])
    return base + (["leadI"] if "leadI" in task.named_keep else [])


def _load_models(task, fold, seed):
    d = MODELS / task.name / f"f{fold}_s{seed}"
    meta = json.loads((d / "meta.json").read_text())
    nets = {}
    for v in ("A", "C"):
        net = for_task(v, task)
        net.load_state_dict(torch.load(d / f"{v}.pt", map_location="cpu", weights_only=True))
        nets[v] = net.eval()
    sc = meta["scaler"]
    scaler = RobustScaler(
        np.array(sc["median"], np.float32), np.array(sc["iqr"], np.float32), np.array(sc["observed"], bool)
    )
    return nets, scaler, meta


def _mcd(net, Z, M, fill, task, slots, passes, seed):
    torch.manual_seed(seed)
    outs = [predict(net, make_input(Z, M, fill), M, dropout=True)[0] for _ in range(passes)]
    if task.kind == "cls":
        p = np.mean([selective.softmax(o) for o in outs], axis=0)
        return p, p.max(1)
    return None, None


def _v1_score(meta, task, pred_c, conf_c, M):
    d = meta["deferral"]
    dm = selective.DeferralModel(
        d["kind"], np.array(d["mean"]), np.array(d["scale"]), np.array(d["coef"]), d["intercept"], d["fallback"]
    )
    cov = selective.coverage_features(M)
    feats = (
        np.column_stack([selective.output_features_cls(pred_c), cov])
        if task.kind == "cls"
        else np.column_stack([-conf_c, cov])
    )
    return dm.score(feats)


EVAL_CHUNK = 4096


def _score_chunk(task, st, model, nets, scaler, fills, slots, meta, quanta, set_name, sc, start, X, M, units):
    """All methods on one chunk. Randomness depends on (task, set, scenario, chunk start) only."""
    rng = missingness.rng_for("ccd2", task.name, set_name, sc, start)
    Xs, Ms, assigned = missingness.apply_any(task, sc, X, M, quanta, rng, units=units)
    Zs = scaler.transform(Xs)
    res = model.score(
        nets["A"], nets["C"], Zs, Xs, Ms, fills, missingness.rng_for("ccd2-ttme", task.name, set_name, sc, start)
    )
    out = {k: (v.astype(np.float32) if v.dtype.kind == "f" else v) for k, v in res.items()}
    out["assigned"] = assigned.astype(str)
    out["CCD-v1/pred"] = res["C/pred"].astype(np.float32)
    out["CCD-v1/score"] = _v1_score(meta, task, res["C/pred"], res["C/score"], Ms).astype(np.float32)
    if task.kind == "cls":
        seed = int(missingness.rng_for("ccd2-mcd", task.name, set_name, sc, start).randint(0, 2**31 - 1))
        p, c = _mcd(nets["C"], Zs, Ms, fills["C"], task, slots, int(st["mcd_passes"]), seed)
        out["C-mcd/pred"], out["C-mcd/score"] = p.astype(np.float32), c.astype(np.float32)
    return out


def run_job(task_name: str, fold: int, seed: int, threads: int = 1) -> str:
    torch.set_num_threads(threads)
    path = out_path(task_name, fold, seed)
    if path.exists():
        return f"skip {path.name}"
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
    sets = {"dev": (td.X[fi.test], td.M[fi.test], td.record[fi.test], fi.test, dev_scenarios(task))}
    for ds in st["confirmation"].get(task_name, []):
        cd = data.load_confirmation(task_name, ds)
        sets[ds] = (cd.X, cd.M, cd.record, np.arange(len(cd.X)), confirm_scenarios(task))
    for set_name, (X, M, units, index, scenarios) in sets.items():
        arrays[f"{set_name}/index"] = index
        if set_name == "dev":
            y_dev = td.y[fi.test]
            if task.kind == "reg":  # targets in the robust-z units the model predicts (deviation 3)
                y_dev = ((y_dev - scaler.median) / scaler.iqr).astype(np.float32)
            arrays["dev/y"] = y_dev
        for sc in scenarios:
            parts: dict[str, list[np.ndarray]] = {}
            for start in range(0, len(X), EVAL_CHUNK):
                sl = slice(start, start + EVAL_CHUNK)
                for k, v in _score_chunk(
                    task,
                    st,
                    model,
                    nets,
                    scaler,
                    fills,
                    slots,
                    meta,
                    td.quanta,
                    set_name,
                    sc,
                    start,
                    X[sl],
                    M[sl],
                    units[sl],
                ).items():
                    parts.setdefault(k, []).append(v)
            for k, v in parts.items():
                arrays[f"{set_name}/{sc}/{k}"] = np.concatenate(v)
    info = {
        "task": task_name,
        "fold": fold,
        "seed": seed,
        "ccd2": model.to_dict(),
        "sets": {k: int(len(v[0])) for k, v in sets.items()},
        "seconds": round(time.time() - t0, 1),
    }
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
        log.exception("ccd2 job %s failed", args)
        return f"FAILED {args}: {type(exc).__name__}: {exc}"


def run_all(task_names: list[str], workers: int = 4, threads: int = 1) -> list[str]:
    jobs = [(*j, threads) for t in task_names for j in jobs_for(t)]
    todo = [j for j in jobs if not out_path(j[0], j[1], j[2]).exists()]
    log.info("ccd2: %d jobs, %d to run", len(jobs), len(todo))
    results = []
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=2) as pool:
        for r in pool.imap_unordered(_job, todo):
            log.info(r)
            results.append(r)
    failed = [r for r in results if r.startswith("FAILED")]
    if failed:
        raise RuntimeError(f"{len(failed)} ccd2 jobs failed: {failed[:3]}")
    return results


__all__ = ["_run", "run_all", "run_job"]
