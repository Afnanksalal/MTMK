#!/usr/bin/env python3
"""Build per-task window files in data/processed/ and a frozen manifest per task.

Tasks: E1 (SleepAccel), E2 (WESAD stress vs baseline), E2act (PPG-DaLiA dynamic vs
static), E3 (NHANES HbA1c group), E4 (NHANES next-day baselines).
Output .npz holds X [N,T,C] with NaN for missing (mask = ~isnan), y, subject,
dataset, start, split. Nothing is imputed here.
"""
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from mtmk import splits  # noqa: E402
from mtmk.adapters import e4state, nhanes, sleepaccel  # noqa: E402
from mtmk.schema import PROCESSED, ROOT, SEED  # noqa: E402


def finish(task, head, rows):
    """rows: list of (subject, dataset, x, y, start). Assign splits per dataset and write."""
    by_ds = {}
    for r in rows:
        by_ds.setdefault(r[1], []).append(r)
    split_of = {}
    for ds, rs in by_ds.items():
        subj_label = {}
        for s, _, _, y, _ in rs:
            if np.ndim(y) == 0:
                subj_label.setdefault(s, int(y))
        # stratify only when every subject carries a single label (E3)
        single = all(len({int(r[3]) for r in rs if r[0] == s}) == 1 for s in subj_label) if rs and np.ndim(rs[0][3]) == 0 else False
        strat = subj_label if (single and task == "E3") else None
        for s, sp in splits.assign([r[0] for r in rs], strat).items():
            split_of[(ds, s)] = sp
    X = np.stack([r[2] for r in rows]).astype(np.float32)
    y = np.stack([np.asarray(r[3]) for r in rows])
    subj = np.array([r[0] for r in rows])
    ds = np.array([r[1] for r in rows])
    start = np.array([r[4] for r in rows])
    sp = np.array([split_of[(r[1], r[0])] for r in rows])
    os.makedirs(PROCESSED, exist_ok=True)
    np.savez_compressed(f"{PROCESSED}/{task}.npz", X=X, y=y, subject=subj, dataset=ds, start=start, split=sp)
    with open(f"{PROCESSED}/manifest_{task}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "dataset", "head", "window_start", "label", "split", "sha1"])
        for i in range(len(rows)):
            h = hashlib.sha1(X[i].tobytes() + np.asarray(y[i]).tobytes()).hexdigest()[:16]
            w.writerow([subj[i], ds[i], head, start[i], json.dumps(np.asarray(y[i]).tolist()), sp[i], h])
    summ = {s: int((sp == s).sum()) for s in splits.NAMES}
    nsub = {s: int(len(set(subj[sp == s]))) for s in splits.NAMES}
    print(f"{task}: windows {len(rows)} {summ} subjects {nsub} X{X.shape}", flush=True)
    return {"task": task, "windows": len(rows), "per_split": summ, "subjects_per_split": nsub}


def main(only):
    log = []
    t0 = time.time()
    if "E1" in only:
        rows = []
        for sid in sleepaccel.subjects():
            for x, y, st in sleepaccel.windows(sid):
                rows.append((sid, "sleepaccel", x, y, st))
        log.append(finish("E1", "E1", rows))
    if "E2" in only:
        rows = []
        for sid in e4state.wesad_subjects():
            for x, y, st in e4state.wesad_windows(sid):
                rows.append((sid, "wesad", x, y, st))
        log.append(finish("E2", "E2", rows))
    if "E2act" in only:
        rows = []
        for sid in e4state.dalia_subjects():
            for x, y, st in e4state.dalia_windows(sid):
                rows.append((sid, "ppg-dalia", x, y, st))
            print("dalia", sid, len(rows), round(time.time() - t0), "s", flush=True)
        log.append(finish("E2act", "E2", rows))
    if "E3" in only:
        rows = []
        for c, name in nhanes.CYCLES.items():
            for seqn, x, y, _ in nhanes.e3_samples(c):
                rows.append((str(seqn), name, x, y, 0))
        log.append(finish("E3", "E3", rows))
    if "E4" in only:
        rows = []
        for c, name in nhanes.CYCLES.items():
            for seqn, x, y in nhanes.e4_samples(c):
                rows.append((str(seqn), name, x, y, 0))
        log.append(finish("E4", "E4", rows))
    json.dump({"seed": SEED, "tasks": log}, open(f"{PROCESSED}/build_log.json", "w"), indent=1)
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main(sys.argv[1:] or ["E1", "E2", "E3", "E4", "E2act"])
