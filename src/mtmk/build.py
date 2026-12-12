"""Build a task's sample file from its adapters: artifacts/processed/<task>.npz.

Arrays: X [N,T,C] float32 (NaN = missing; the mask is ~isnan(X)), y, subject, dataset,
record, start, role ('cv', 'external', 'train', 'val', 'test') and fold (CV fold or -1).
A manifest CSV with one content hash per sample and a JSON build log sit next to it.
A failure in any subject stops the build; known data defects are handled in adapters.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import multiprocessing as mp
import time
from collections import Counter

import numpy as np

from . import adapters, config, splits
from .paths import PROCESSED, ensure

log = logging.getLogger(__name__)


class BuildError(RuntimeError):
    pass


def _work(args):
    task_name, dataset, subject = args
    task = config.load(task_name)
    try:
        return dataset, subject, adapters.get(dataset).samples(task, subject), None
    except Exception as exc:  # surfaced to the parent with context
        return dataset, subject, [], f"{type(exc).__name__}: {exc}"


def _subject_label(task, dataset, subject):
    fn = getattr(adapters.get(dataset), "subject_label", None)
    return None if fn is None else fn(task, subject)


def build(task_name: str, workers: int = 4) -> dict:
    task = config.load(task_name)
    t0 = time.time()
    jobs = []
    for ds in (*task.datasets, *task.external):
        jobs.extend((task_name, ds, s) for s in adapters.get(ds).subjects())
    log.info("%s: %d subjects from %s", task_name, len(jobs), ", ".join((*task.datasets, *task.external)))
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        results = pool.map(_work, jobs, chunksize=1)
    errors = [(d, s, e) for d, s, _, e in results if e]
    if errors:
        for d, s, e in errors[:20]:
            log.error("%s/%s: %s", d, s, e)
        raise BuildError(f"{task_name}: {len(errors)} subjects failed, first: {errors[0]}")
    rows = [(d, s, smp) for d, s, ss, _ in results for smp in ss]
    if not rows:
        raise BuildError(f"{task_name}: no samples")
    empty = Counter(d for d, s, ss, _ in results if not ss)
    ext = set(task.external)
    uid = np.array([f"{d}:{s}" for d, s, _ in rows])
    dataset = np.array([d for d, _, _ in rows])
    role = np.array(["external" if d in ext else "cv" for d in dataset], dtype=object)
    fold = np.full(len(rows), -1, dtype=np.int64)
    if task.protocol.kind == "cv":
        cv = role == "cv"
        subj_cv = sorted(set(uid[cv]))
        strata = []
        for u in subj_cv:
            d, s = u.split(":", 1)
            lab = _subject_label(task, d, s) if task.stratify_label else None
            strata.append(d if lab is None else f"{d}|{lab}")
        fmap = splits.assign_folds(subj_cv, strata, task.protocol.folds, task.protocol.split_seed)
        fold[cv] = [fmap[u] for u in uid[cv]]
    else:
        for i, (d, s, _) in enumerate(rows):
            role[i] = adapters.get(d).split_of(s)
    X = np.stack([smp.x for _, _, smp in rows]).astype(np.float32)
    y = np.stack([np.asarray(smp.y) for _, _, smp in rows])
    record = np.array([f"{d}:{smp.record or s}" for d, s, smp in rows])
    start = np.array([smp.start for _, _, smp in rows], dtype=np.float64)
    ensure(PROCESSED)
    np.savez(
        PROCESSED / f"{task_name}.npz",
        X=X,
        y=y,
        subject=uid,
        dataset=dataset,
        record=record,
        start=start,
        role=role.astype(str),
        fold=fold,
    )
    with open(PROCESSED / f"manifest_{task_name}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["subject", "dataset", "record", "input", "window_end", "label", "role", "fold", "sha1"])
        for i in range(len(rows)):
            h = hashlib.sha1(X[i].tobytes() + np.ascontiguousarray(y[i]).tobytes()).hexdigest()[:16]
            w.writerow(
                [
                    uid[i],
                    dataset[i],
                    record[i],
                    task.input,
                    start[i],
                    json.dumps(np.asarray(y[i]).tolist()),
                    role[i],
                    fold[i],
                    h,
                ]
            )
    summary = {
        "task": task_name,
        "input": task.input,
        "samples": len(rows),
        "seconds": round(time.time() - t0, 1),
        "shape": list(X.shape),
        "subjects": {d: int(len(set(uid[dataset == d]))) for d in sorted(set(dataset))},
        "subjects_without_samples": dict(empty),
        "samples_per_dataset": {d: int((dataset == d).sum()) for d in sorted(set(dataset))},
        "observed_fraction_per_slot": dict(
            zip(task.spec.slots, np.isfinite(X).mean((0, 1)).round(4).tolist(), strict=True)
        ),
        "roles": dict(Counter(role.astype(str).tolist())),
    }
    if task.kind == "cls":
        summary["labels"] = {d: dict(Counter(y[dataset == d].astype(int).tolist())) for d in sorted(set(dataset))}
    if task.protocol.kind == "cv":
        summary["folds"] = {int(f): int(len(set(uid[fold == f]))) for f in range(task.protocol.folds)}
    (PROCESSED / f"build_{task_name}.json").write_text(json.dumps(summary, indent=1))
    log.info("%s: %d samples %s in %.0fs", task_name, len(rows), X.shape, time.time() - t0)
    return summary


def build_confirmation(task_name: str, dataset: str, workers: int = 4) -> dict:
    """Build an untouched confirmation set for CCD v2. Inputs and labels go to separate
    files so scoring never reads labels: confirm_<task>_<dataset>.npz (X, subject, record)
    and confirm_<task>_<dataset>.labels.npz (y). The log records counts and shapes only."""
    config.load(task_name)  # validates the task name
    t0 = time.time()
    jobs = [(task_name, dataset, s) for s in adapters.get(dataset).subjects()]
    with mp.get_context("fork").Pool(workers) as pool:
        results = pool.map(_work, jobs, chunksize=4)
    errors = [(d, s, e) for d, s, _, e in results if e]
    if errors:
        for d, s, e in errors[:20]:
            log.error("%s/%s: %s", d, s, e)
        raise BuildError(f"{task_name}/{dataset}: {len(errors)} subjects failed, first: {errors[0]}")
    rows = [(s, smp) for _, s, ss, _ in results for smp in ss]
    if not rows:
        raise BuildError(f"{task_name}/{dataset}: no samples")
    X = np.stack([smp.x for _, smp in rows]).astype(np.float32)
    ensure(PROCESSED)
    stem = PROCESSED / f"confirm_{task_name}_{dataset}"
    np.savez(
        f"{stem}.npz",
        X=X,
        subject=np.array([f"{dataset}:{s}" for s, _ in rows]),
        record=np.array([f"{dataset}:{smp.record or s}" for s, smp in rows]),
    )
    np.savez(f"{stem}.labels.npz", y=np.stack([np.asarray(smp.y) for _, smp in rows]))
    summary = {
        "task": task_name,
        "dataset": dataset,
        "samples": len(rows),
        "shape": list(X.shape),
        "subjects_listed": len(jobs),
        "subjects_with_samples": len({s for s, _ in rows}),
        "seconds": round(time.time() - t0, 1),
    }
    (PROCESSED / f"build_confirm_{task_name}_{dataset}.json").write_text(json.dumps(summary, indent=1))
    log.info("confirmation %s/%s: %d samples", task_name, dataset, len(rows))
    return summary
