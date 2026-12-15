"""Train and score v2 models on the frozen folds and missingness draws."""

from __future__ import annotations

import fcntl
import json
import logging
import multiprocessing as mp
import time

import numpy as np
import torch

from . import data, missingness, models_v2, postproc_v2, pretrain_v2, train_v2
from .models import split_reg
from .paths import MODELS_V2, RUNS_V2, ensure
from .runner import _targets, jobs_for
from .scaling import RobustScaler

log = logging.getLogger(__name__)

TRACKS = {"T-Unc": "teacher", "V2-Raw": "edge", "V2-Distill": "edge"}


def prediction(task, out, calibration):
    if task.kind == "cls":
        return calibration.probs(out), None
    mean, logvar = split_reg(torch.from_numpy(out), task.n_out)
    return mean.numpy(), 0.5 * logvar.numpy()


def load_model(task, fold, seed, method="V2-Distill"):
    checkpoint = run_path(task.name, fold, seed)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"{checkpoint} missing; run `mtmk v2-run {task.name}` first")
    directory = MODELS_V2 / task.name / f"f{fold}_s{seed}"
    meta = json.loads((directory / "meta.json").read_text())
    scaler = {name: np.asarray(value) for name, value in meta["scaler"].items()}
    net = models_v2.for_task_v2(TRACKS[method], task, **scaler, flat_win=meta["flat_win"])
    net.load_state_dict(torch.load(directory / f"{method}.pt", map_location="cpu", weights_only=True))
    return net.eval(), {
        **meta,
        **meta["scoring"][method],
    }


def predict(task, net, meta, X, M):
    cal = train_v2.CalibrationV2(**meta["calibration"]) if meta["calibration"] is not None else None
    out, coverage = train_v2.predict_v2(net, X, M, batch=128 if task.input.startswith("ECG") else 512)
    pred, lstd = prediction(task, out, cal)
    defer = postproc_v2.DeferralV2(**meta["deferral"])
    return pred, defer.score(pred if lstd is None else lstd, coverage), lstd, coverage


def run_path(task, fold, seed):
    return RUNS_V2 / task / f"f{fold}_s{seed}.npz"


def run_job(task_name, fold, seed, threads=1, max_epochs=None, pretrain_epochs=None):
    if any(value is not None and value < 1 for value in (max_epochs, pretrain_epochs)):
        raise ValueError("epoch overrides must be positive")
    torch.set_num_threads(threads)
    path = run_path(task_name, fold, seed)
    if max_epochs is not None or pretrain_epochs is not None:
        path = path.with_name(f"{path.stem}_e{max_epochs}_p{pretrain_epochs}.npz")
    ensure(path.parent)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            return f"skip {path.name}"
        return _run_job(task_name, fold, seed, path, max_epochs, pretrain_epochs)


def _net(task, track, scaler, flat_win, seed, state):
    torch.manual_seed(seed)
    net = models_v2.for_task_v2(track, task, scaler.median, scaler.iqr, scaler.observed, flat_win)
    net.load_backbone_state_dict(state)
    return net


def _teacher_ensemble(td, fi, fold, seed, y, scaler, flat_win, pretrained, max_epochs, pretrain_epochs):
    task = td.task
    suffix = "" if max_epochs is None and pretrain_epochs is None else f"_e{max_epochs}_p{pretrain_epochs}"
    directory = MODELS_V2 / task.name / f"teachers_f{fold}{suffix}"
    ensure(directory)
    members = []
    with (directory / "ensemble.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for member_seed in task.protocol.seeds:
            path = directory / f"s{member_seed}.pt"
            if not path.exists():
                net = _net(task, "teacher", scaler, flat_win, member_seed, pretrained)
                net, info = train_v2.fit_v2(
                    task,
                    "teacher",
                    net,
                    td.X,
                    td.M,
                    y,
                    fi.train,
                    fi.val,
                    member_seed,
                    groups=td.record if task.aggregate == "record" else None,
                    tag=f"f{fold}",
                    max_epochs=max_epochs,
                )
                full = np.concatenate(
                    [
                        train_v2.predict_v2(net, td.X[idx], td.M[idx], batch=128)[0]
                        for idx in np.array_split(fi.train, (len(fi.train) + 1023) // 1024)
                    ]
                )
                tmp = path.with_suffix(".tmp")
                torch.save({"weights": net.state_dict(), "info": info, "full": torch.from_numpy(full)}, tmp)
                tmp.replace(path)
            members.append(torch.load(path, weights_only=True, map_location="cpu"))
    member = members[task.protocol.seeds.index(seed)]
    teacher = _net(task, "teacher", scaler, flat_win, seed, pretrained)
    teacher.load_state_dict(member["weights"])
    raw = np.stack([entry["full"].numpy() for entry in members])
    if len(members) == 1:
        targets = raw[0]
    elif task.kind == "cls":
        temperature = train_v2.KD_TEMPERATURE
        probability = np.mean([train_v2.softmax_np(out / temperature) for out in raw], axis=0)
        targets = temperature * np.log(np.maximum(probability, 1e-12))
    else:
        mean, logvar = np.split(raw, 2, axis=2)
        variance = np.exp(np.clip(logvar, -8.0, 8.0)).mean(0) + mean.var(0)
        targets = np.concatenate([mean.mean(0), np.log(variance)], axis=1)
    return teacher.eval(), member["info"], targets.astype(np.float32, copy=False)


def _run_job(task_name, fold, seed, path, max_epochs, pretrain_epochs):
    started = time.monotonic()
    td = data.load(task_name)
    task = td.task
    fi = data.fold_index(td, fold)
    heldout = set(td.subject[np.r_[fi.val, fi.test, fi.external]])
    pretrain_v2.assert_corpus_clean(task_name, td.subject[fi.train], td.dataset[fi.train], heldout)
    scaler = RobustScaler.fit(td.X[fi.train])
    flat_win = 96
    if task.input.startswith("ECG"):
        sample = fi.train[np.linspace(0, len(fi.train) - 1, min(4096, len(fi.train)), dtype=int)]
        flat_win = models_v2.fit_flatline_window(td.X[sample], td.M[sample], td.quanta)
    y = _targets(td, scaler)
    slots = np.flatnonzero(np.isfinite(y[fi.train]).any(0)) if task.kind == "reg" else np.empty(0, int)
    prior = np.bincount(y[fi.train], minlength=task.n_out) / len(fi.train) if task.kind == "cls" else None
    pre = pretrain_v2.load_or_pretrain_fold(task_name, fold, td, fi.train, heldout, flat_win, epochs=pretrain_epochs)
    model_dir = MODELS_V2 / task_name / path.stem
    ensure(model_dir)
    arrays = {}
    sets = {"test": fi.test}
    if len(fi.external):
        sets["external"] = fi.external
    for name, idx in sets.items():
        arrays[f"{name}/index"], arrays[f"{name}/y"] = idx, y[idx]
    meta = {
        "task": task_name,
        "fold": fold,
        "seed": seed,
        "scaler": scaler.to_dict(),
        "target_slots": slots.tolist(),
        "flat_win": flat_win,
        "n_train": len(fi.train),
        "pretrain": {key: pre[key] for key in ("corpus", "edge_info", "teacher_info")},
        "fits": {},
        "scoring": {},
    }
    teacher, teacher_info, teacher_out = _teacher_ensemble(
        td, fi, fold, seed, y, scaler, flat_win, pre["teacher"], max_epochs, pretrain_epochs
    )
    meta["teacher_seeds"] = list(task.protocol.seeds)
    for method, track in TRACKS.items():
        if method == "T-Unc":
            net, info = teacher, teacher_info
        else:
            net = _net(task, track, scaler, flat_win, seed, pre[track])
            net, info = train_v2.fit_v2(
                task,
                track,
                net,
                td.X,
                td.M,
                y,
                fi.train,
                fi.val,
                seed,
                teacher_out_train=teacher_out if method == "V2-Distill" else None,
                groups=td.record if task.aggregate == "record" else None,
                tag=f"f{fold}",
                max_epochs=max_epochs,
            )
        xv, mv = train_v2.curriculum_batch(
            task, td.X[fi.val], td.M[fi.val], missingness.rng_for("v2_meta", task_name, fold), mode="student"
        )
        out, coverage = train_v2.predict_v2(net, xv, mv, batch=128)
        cal = train_v2.fit_calibration_v2(out, y[fi.val], prior) if prior is not None else None
        pred, lstd = prediction(task, out, cal)
        defer = postproc_v2.fit_deferral_v2(task.kind, pred, lstd, coverage, y[fi.val], slots)
        seq = None
        if method == "V2-Distill" and task_name in postproc_v2.SEQ_TASKS:
            seq = postproc_v2.SeqPostProcessor.fit(
                td.record[fi.train],
                td.start[fi.train],
                y[fi.train],
                task.n_out,
                postproc_v2.step_dt_for(task),
                td.record[fi.val],
                td.start[fi.val],
                pred,
                coverage,
                y[fi.val],
                defer,
            )
        scoring = {
            "calibration": cal.to_dict() if cal is not None else None,
            "deferral": defer.to_dict(),
            "sequence": seq.to_dict() if seq is not None else None,
        }
        meta["scoring"][method] = scoring
        meta["fits"][method] = info
        torch.save(net.state_dict(), model_dir / f"{method}.pt")
        for name, idx in sets.items():
            x, m = td.X[idx], td.M[idx]
            for scenario in task.scenarios:
                xs, ms = missingness.apply(
                    task, scenario, x, m, td.quanta, missingness.rng_for(task_name, fold, name, scenario)
                )
                pred, score, lstd, cov = predict(task, net, scoring, xs, ms)
                key = f"{name}/{scenario}"
                arrays[f"{key}/{method}/pred"] = pred
                arrays[f"{key}/{method}/score"] = score
                if lstd is not None:
                    arrays[f"{key}/{method}/logstd"] = lstd
                if seq is not None:
                    for label, process in (("V2-Causal", seq.filter_causal), ("V2-Seq", seq.smooth_fb)):
                        probs = process(td.record[idx], td.start[idx], pred)
                        arrays[f"{key}/{label}/pred"] = probs
                        arrays[f"{key}/{label}/score"] = defer.score(probs, cov)
            del x, m, xs, ms
    meta["seconds"] = round(time.monotonic() - started, 1)
    (model_dir / "meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, meta=np.array(json.dumps(meta, allow_nan=False)), **arrays)
    tmp.replace(path)
    return f"done {task_name} f{fold} s{seed} in {meta['seconds']}s"


def _worker(jobs):
    from . import log as logsetup

    logsetup.setup()
    results = []
    for job in jobs:
        msg = run_job(*job)
        log.info(msg)
        results.append(msg)
    return results


def run_all(task_names, workers=4, threads=1):
    by_fold = {}
    for task in task_names:
        for job in jobs_for(task):
            if not run_path(*job).exists():
                by_fold.setdefault(job[:2], []).append((*job, threads))
    if not by_fold:
        return []
    log.info("%d v2 jobs in %d folds", sum(map(len, by_fold.values())), len(by_fold))
    results = []
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=2) as pool:
        for messages in pool.imap_unordered(_worker, by_fold.values()):
            results.extend(messages)
    return results
