#!/usr/bin/env python3
"""Render results/*.json into docs/RESULTS.md tables (mean +- std over seeds)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from mtmk.schema import ROOT  # noqa: E402

R = f"{ROOT}/results"
LABEL = {"majority": "majority class", "A": "A zero-fill", "B": "B median-fill", "C": "C mask-aware",
         "C_ts": "C + temperature scaling", "C_gate": "C ranked by channel presence", "CCD": "CCD (ours)"}
TASKS = {"E1": "E1 sleep (SleepAccel, 4 stages)", "E2": "E2 stress vs baseline (WESAD)",
         "E2act": "E2 dynamic vs static activity (PPG-DaLiA)", "E3": "E3 HbA1c group (NHANES)"}


def f(d, k, p=3):
    v = d[k]
    return f"{v['mean']:.{p}f} ± {v['std']:.{p}f}"


out = []
for task, title in TASKS.items():
    p = f"{R}/{task}.json"
    if not os.path.exists(p):
        continue
    r = json.load(open(p))
    out.append(f"### {title}\n")
    out.append(f"Windows train/val/test: {r['n_windows']['train']}/{r['n_windows']['val']}/{r['n_windows']['test']}. "
               f"Channels present in data: {', '.join(r['available_channels'])}. Seeds: {len(r['seeds'])}.\n")
    ch = [x for x in r["train"] if x["variant"] == "CCD" and "chosen_target_cov" in x]
    if ch:
        out.append("CCD target coverage chosen on validation AURC per seed: " + ", ".join(str(x["chosen_target_cov"]) for x in ch) + ".\n")
    for sc in r["scenarios"]:
        out.append(f"**{sc}**\n")
        out.append("| method | acc | AUROC | AURC (lower better) | sel. acc @80% | sel. acc @50% | ECE |")
        out.append("|---|---|---|---|---|---|---|")
        for m, v in r["summary"][sc].items():
            out.append(f"| {LABEL.get(m, m)} | {f(v,'acc')} | {f(v,'auroc')} | {f(v,'aurc')} | {f(v,'sel_acc_80')} | {f(v,'sel_acc_50')} | {f(v,'ece')} |")
        out.append("")
p = f"{R}/E4.json"
if os.path.exists(p):
    r = json.load(open(p))
    out.append("### E4 next-day baselines (NHANES, regression, MAE in robust-z units, lower is better)\n")
    for sc in r["scenarios"]:
        out.append(f"**{sc}**\n")
        chans = sorted({c for m in r["summary"][sc].values() for c in m})
        out.append("| method | " + " | ".join(chans) + " |")
        out.append("|---|" + "---|" * len(chans))
        for m, v in r["summary"][sc].items():
            out.append(f"| {m} | " + " | ".join(f(v, c) if c in v else "n/a" for c in chans) + " |")
        out.append("")
mc = f"{R}/mask_control.json"
ctl = ""
if os.path.exists(mc):
    ctl = json.dumps(json.load(open(mc)))
open(f"{ROOT}/docs/RESULTS_TABLES.md", "w").write("\n".join(out) + (f"\n\nMask-only control: `{ctl}`\n" if ctl else ""))
print("wrote docs/RESULTS_TABLES.md")
