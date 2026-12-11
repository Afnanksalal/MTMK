#!/usr/bin/env python3
"""Leakage control: can the label be predicted from the mask pattern alone?

Features: leading all-NaN steps, observed fraction per channel. Logistic regression,
fit on train, AUROC on test. A value near 0.5 means the NaN layout carries no label
information. Writes results/mask_control.json.
"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from mtmk.experiment import load  # noqa: E402
from mtmk.schema import ROOT  # noqa: E402


def feats(X):
    M = np.isfinite(X)
    anyobs = M.any(axis=2)
    lead = np.array([np.argmax(r) if r.any() else len(r) for r in anyobs])
    return np.column_stack([lead, M.mean(axis=1)])


out = {}
for task in ("E1", "E2", "E2act", "E3"):
    d = load(task)
    f = feats(d["X"])
    tr, te = d["split"] == "train", d["split"] == "test"
    y = d["y"]
    if task == "E1":      # one-vs-rest REM, deep, light, wake, report macro over present classes
        aucs = []
        for c in np.unique(y[te]):
            m = LogisticRegression(max_iter=1000).fit(f[tr], y[tr] == c)
            aucs.append(roc_auc_score(y[te] == c, m.predict_proba(f[te])[:, 1]))
        out[task] = {"mask_only_auroc_macro": float(np.mean(aucs))}
    else:
        m = LogisticRegression(max_iter=1000).fit(f[tr], y[tr])
        out[task] = {"mask_only_auroc": float(roc_auc_score(y[te], m.predict_proba(f[te])[:, 1]))}
    print(task, out[task], flush=True)
os.makedirs(f"{ROOT}/results", exist_ok=True)
json.dump(out, open(f"{ROOT}/results/mask_control.json", "w"), indent=1)
