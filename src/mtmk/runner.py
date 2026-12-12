"""One job = one (task, fold, seed): train A, B, C, CCD-SN, fit temperature scaling and the
CCD deferral model on validation subjects, then score the held-out fold (and any external
set) under every scenario. Scenario draws depend on (task, fold, set, scenario) only, so
all methods and seeds see identical inputs and every comparison is paired.

Outputs: artifacts/runs/<task>/f<fold>_s<seed>.npz and the models in
artifacts/models/<task>/f<fold>_s<seed>/.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from . import config, data, missingness, selective
from .models import VARIANTS, split_reg
from .paths import MODELS, RUNS, ensure
from .scaling import RobustScaler
from .train import fill_values, fit, make_input, predict

log = logging.getLogger(__name__)


def run_path(task: str, fold: int, seed: int):
    return RUNS / task / f"f{fold}_s{seed}.npz"


def _targets(td: data.TaskData, scaler: RobustScaler) -> np.ndarray:
    if td.task.kind == "cls":
        return td.y.astype(np.int64)
    return ((td.y - scaler.median) / scaler.iqr).astype(np.float32)


def _summarise_out(kind: str, out: np.ndarray, n_out: int, target_slots: np.ndarray):
    """-> (prediction, per-model confidence, log-std or None). cls: probabilities, max prob.
    reg: mean, minus the mean predicted log-std over target slots, per-slot log-std."""
    if kind == "cls":
        p = selective.softmax(out)
        return p, p.max(1), None
    mean, logvar = split_reg(torch.from_numpy(out), n_out)
    lstd = 0.5 * logvar.numpy()
    return mean.numpy(), -lstd[:, target_slots].mean(1), lstd


def _deferral_features(kind: str, pred_conf: np.ndarray, pred: np.ndarray, M: np.ndarray) -> np.ndarray:
    cov = selective.coverage_features(M)
    if kind == "cls":
        return np.column_stack([selective.output_features_cls(pred), cov])
    return np.column_stack([-pred_conf, cov])


MC_PASSES = 10


def _mc_dropout(net, x, m, task, target_slots, seed) -> tuple[np.ndarray, np.ndarray]:
    """MC dropout (Gal and Ghahramani 2016): mean of stochastic passes; confidence = max mean
    probability, or minus the log of the total predictive variance for regression."""
    torch.manual_seed(int(seed.randint(0, 2**31 - 1)))
    outs = [predict(net, x, m, dropout=True)[0] for _ in range(MC_PASSES)]
    if task.kind == "cls":
        p = np.mean([selective.softmax(o) for o in outs], axis=0)
        return p, p.max(1)
    means, lstds = zip(
        *[
            (
                _summarise_out("reg", o, task.n_out, target_slots)[0],
                _summarise_out("reg", o, task.n_out, target_slots)[2],
            )
            for o in outs
        ],
        strict=True,
    )
    means, lstds = np.stack(means), np.stack(lstds)
    var = np.exp(2 * lstds).mean(0) + means.var(0)
    return means.mean(0), -0.5 * np.log(var[:, target_slots]).mean(1)


def run_job(task_name: str, fold: int, seed: int, threads: int = 1) -> str:
    torch.set_num_threads(threads)
    out_path = run_path(task_name, fold, seed)
    if out_path.exists():
        return f"skip {out_path.name}"
    ensure(out_path.parent)
    lock = out_path.with_suffix(".lock")
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        return f"busy {out_path.name} (another runner holds {lock.name}; delete it if no runner is active)"
    try:
        return _run_job(task_name, fold, seed, out_path)
    finally:
        lock.unlink(missing_ok=True)


def _run_job(task_name: str, fold: int, seed: int, out_path) -> str:
    t0 = time.time()
    td = data.load(task_name)
    task = td.task
    fi = data.fold_index(td, fold)
    scaler = RobustScaler.fit(td.X[fi.train])
    Z = scaler.transform(td.X)
    y = _targets(td, scaler)
    target_slots = np.flatnonzero(np.isfinite(td.y[fi.train]).any(0)) if task.kind == "reg" else np.zeros(0, dtype=int)
    tag = f"f{fold}"
    groups = td.record if task.aggregate == "record" else None
    nets, infos = {}, []
    for v in VARIANTS:
        nets[v], info = fit(
            task, v, Z, td.M, y, fill_values(v, scaler.median, scaler.iqr), fi.train, fi.val, seed, tag, groups=groups
        )
        infos.append(asdict(info))

    # validation draws for temperature scaling and the deferral model (model C)
    feats, tgt, val_logits, val_y = [], [], [], []
    fillC = fill_values("C", scaler.median, scaler.iqr)
    for r in range(task.meta_draws):
        Mv = missingness.mixed(task, td.M[fi.val], missingness.rng_for(task.name, fold, "meta", r))
        o, _ = predict(nets["C"], make_input(Z[fi.val], Mv, fillC), Mv)
        pred, conf, _ = _summarise_out(task.kind, o, task.n_out, target_slots)
        feats.append(_deferral_features(task.kind, conf, pred, Mv))
        if task.kind == "cls":
            tgt.append((pred.argmax(1) == y[fi.val]).astype(int))
            val_logits.append(o)
            val_y.append(y[fi.val])
        else:
            err = np.nanmean(np.where(np.isfinite(y[fi.val]), np.abs(pred - y[fi.val]), np.nan)[:, target_slots], 1)
            tgt.append(np.log(err + 1e-3))
    defer = selective.fit_deferral(task.kind, np.concatenate(feats), np.concatenate(tgt))
    temperature = (
        selective.fit_temperature(np.concatenate(val_logits), np.concatenate(val_y))
        if task.kind == "cls"
        else float("nan")
    )

    arrays: dict[str, np.ndarray] = {}
    sets = {"test": fi.test}
    if len(fi.external):
        sets["external"] = fi.external
    for set_name, idx in sets.items():
        arrays[f"{set_name}/index"] = idx
        arrays[f"{set_name}/y"] = y[idx]
        for sc in task.scenarios:
            rng = missingness.rng_for(task.name, fold, set_name, sc)
            Xs, Ms = missingness.apply(task, sc, td.X[idx], td.M[idx], td.quanta, rng)
            Zs = scaler.transform(Xs)
            key = f"{set_name}/{sc}"
            arrays[f"{key}/coverage"] = selective.coverage_features(Ms)[:, -1].astype(np.float32)
            for v in VARIANTS:
                o, s = predict(nets[v], make_input(Zs, Ms, fill_values(v, scaler.median, scaler.iqr)), Ms)
                pred, conf, lstd = _summarise_out(task.kind, o, task.n_out, target_slots)
                arrays[f"{key}/{v}/pred"] = pred.astype(np.float32)
                arrays[f"{key}/{v}/conf"] = conf.astype(np.float32)
                if lstd is not None:
                    arrays[f"{key}/{v}/logstd"] = lstd.astype(np.float32)
                if v == "CCD":
                    arrays[f"{key}/CCD/sel"] = s.astype(np.float32)
                if v == "C":
                    arrays[f"{key}/C/defer"] = defer.score(_deferral_features(task.kind, conf, pred, Ms)).astype(
                        np.float32
                    )
                    if task.kind == "cls":
                        arrays[f"{key}/C/pred_ts"] = selective.softmax(o, temperature).astype(np.float32)
                    mp_pred, mp_conf = _mc_dropout(
                        nets["C"],
                        make_input(Zs, Ms, fillC),
                        Ms,
                        task,
                        target_slots,
                        seed=missingness.rng_for(task.name, fold, set_name, sc, "mcd"),
                    )
                    arrays[f"{key}/C/mcd_pred"] = mp_pred.astype(np.float32)
                    arrays[f"{key}/C/mcd_conf"] = mp_conf.astype(np.float32)
    meta = {
        "task": task_name,
        "fold": fold,
        "seed": seed,
        "fits": infos,
        "temperature": temperature,
        "deferral": defer.to_dict(),
        "scaler": scaler.to_dict(),
        "target_slots": target_slots.tolist(),
        "n_train": int(len(fi.train)),
        "n_val": int(len(fi.val)),
        "n_test": int(len(fi.test)),
        "n_external": int(len(fi.external)),
        "seconds": round(time.time() - t0, 1),
    }
    ensure(out_path.parent)
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez(tmp, meta=np.array(json.dumps(meta)), **arrays)
    mdir = MODELS / task_name / f"f{fold}_s{seed}"
    ensure(mdir)
    for v, net in nets.items():
        torch.save(net.state_dict(), mdir / f"{v}.pt")
    (mdir / "meta.json").write_text(json.dumps(meta, indent=1))
    tmp.rename(out_path)
    return f"done {task_name} f{fold} s{seed} in {meta['seconds']}s"


def _job(args):
    from . import log as logsetup

    logsetup.setup()
    try:
        return run_job(*args)
    except Exception as exc:
        log.exception("job %s failed", args)
        return f"FAILED {args}: {type(exc).__name__}: {exc}"


def jobs_for(task_name: str) -> list[tuple[str, int, int]]:
    td_task = config.load(task_name)
    folds = range(td_task.protocol.folds) if td_task.protocol.kind == "cv" else [0]
    return [(task_name, f, s) for s in td_task.protocol.seeds for f in folds]


def run_all(task_names: list[str], workers: int = 4, threads: int = 1) -> list[str]:
    jobs = [(*j, threads) for t in task_names for j in jobs_for(t)]
    todo = [j for j in jobs if not run_path(j[0], j[1], j[2]).exists()]
    log.info("%d jobs, %d to run, %d workers x %d threads", len(jobs), len(todo), workers, threads)
    ctx = mp.get_context("spawn")
    results = []
    with ctx.Pool(workers, maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(_job, todo):
            log.info(r)
            results.append(r)
    failed = [r for r in results if r.startswith("FAILED")]
    if failed:
        raise RuntimeError(f"{len(failed)} jobs failed: {failed[:3]}")
    return results
