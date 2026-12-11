#!/usr/bin/env python3
"""Run baselines A, B, C and CCD (classification) or A, B, C (E4 regression).

Usage: run_experiments.py TASK [TASK ...]   tasks: E1 E2 E2act E3 E4
Writes results/<task>.json (per seed and mean/std). Seeds 0,1,2.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from mtmk import experiment as X  # noqa: E402
from mtmk.missingness import SCENARIOS  # noqa: E402
from mtmk.schema import ROOT  # noqa: E402

CFG = {
    "E1": ("cls", "E1"), "E2": ("cls", "E2"), "E2act": ("cls", "E2"),
    "E3": ("cls", "E3"), "E4": ("reg", "E4"),
}
SEEDS = [0, 1, 2]
CCD_TARGETS = [0.5, 0.8, 0.95]


def agg(runs):
    out = {}
    for sc in runs[0]:
        out[sc] = {}
        for meth in runs[0][sc]:
            out[sc][meth] = {}
            for k in runs[0][sc][meth]:
                v = np.array([r[sc][meth][k] for r in runs], dtype=float)
                out[sc][meth][k] = {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v))}
    return out


def main(tasks):
    os.makedirs(f"{ROOT}/results", exist_ok=True)
    for task in tasks:
        kind, head = CFG[task]
        P = X.Prepared(task, kind, head)
        sc_list = SCENARIOS
        n_avail = int(P.scaler.observed.sum())
        if n_avail == 1:
            sc_list = ["full", "block"]       # chan levels collapse to full with one channel
        runs, info = [], []
        t0 = time.time()
        for seed in SEEDS:
            nets = {}
            for v in (("A", "B", "C", "CCD") if kind == "cls" else ("A", "B", "C")):
                if v == "CCD":
                    # target selective coverage chosen on validation AURC, never on test
                    cands = []
                    for c0 in CCD_TARGETS:
                        net, inf = X.train(P, v, seed, target_cov=c0)
                        info.append({"seed": seed, "variant": f"CCD@{c0}", **inf})
                        cands.append((inf["val_aurc"], c0, net, inf))
                        print(task, "seed", seed, "CCD", c0, inf, round(time.time() - t0), "s", flush=True)
                    best = min(cands, key=lambda c: c[0])
                    nets[v] = best[2]
                    info.append({"seed": seed, "variant": "CCD", "chosen_target_cov": best[1]})
                    continue
                nets[v], inf = X.train(P, v, seed)
                info.append({"seed": seed, "variant": v, **inf})
                print(task, "seed", seed, v, inf, round(time.time() - t0), "s", flush=True)
            runs.append(X.evaluate_cls(P, nets, sc_list) if kind == "cls" else X.evaluate_reg(P, nets, sc_list))
        out = {
            "task": task, "kind": kind, "seeds": SEEDS, "scenarios": sc_list,
            "n_windows": {s: int(len(P.idx[s])) for s in P.idx},
            "available_channels": [P.slots[i] for i in np.flatnonzero(P.scaler.observed)],
            "train": info, "per_seed": runs, "summary": agg(runs),
        }
        json.dump(out, open(f"{ROOT}/results/{task}.json", "w"), indent=1)
        print("saved", task, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
