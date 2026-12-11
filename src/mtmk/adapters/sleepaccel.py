"""SleepAccel -> E1 windows [120, 8], 5-min steps, label = stage at the window's last step.

Channels written: rhr (mean HR per bin), activity (mean |norm(a) - 1|, g),
movement_var (variance of norm(a), g^2). rmssd, sdnn, skin_temp, resp_proxy are
absent in this dataset. tod_sin stays NaN: timestamps are relative to PSG start,
there is no clock time.
"""
import glob
import os

import numpy as np
import pandas as pd

from ..binning import bin_mean, bin_var
from ..schema import DATA, HEADS, SCHEMA, blank, in_range, put

STEP = 300.0
T = HEADS["E1"]["shape"][0]
MAP = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3}  # wake, light, deep, rem
MIN_NIGHT_H = 4.0
# Leakage control: with left padding that depends on how far into the night a window
# ends, the NaN layout alone predicts the stage (mask-only macro AUROC 0.71). Every
# window therefore carries the same fixed context (48 bins = 4 h) and identical
# padding; windows start only once 4 h of recording exist.
CONTEXT_STEPS = 48
STRIDE = 3               # 15 min


def subjects():
    return sorted(os.path.basename(f).split("_")[0] for f in glob.glob(f"{DATA}/sleepaccel/labels/*_labeled_sleep.txt"))


def load_night(sid):
    base = f"{DATA}/sleepaccel"
    lab = pd.read_csv(f"{base}/labels/{sid}_labeled_sleep.txt", sep=" ", header=None, names=["t", "l"])
    hr = pd.read_csv(f"{base}/heart_rate/{sid}_heartrate.txt", header=None, names=["t", "hr"])
    acc = pd.read_csv(f"{base}/motion/{sid}_acceleration.txt", sep=" ", header=None, names=["t", "x", "y", "z"])
    return lab, hr, acc


def build_subject(sid):
    lab, hr, acc = load_night(sid)
    lab = lab[lab.l.isin(MAP)]
    if len(lab) * 30 / 3600 < MIN_NIGHT_H:
        return None
    t_end = float(lab.t.max()) + 30.0
    nb = int(np.ceil(t_end / STEP))
    hr = hr[(hr.t >= 0) & (hr.hr >= 30) & (hr.hr <= 220)]
    acc = acc[acc.t >= 0]
    mag = np.sqrt(acc.x.values ** 2 + acc.y.values ** 2 + acc.z.values ** 2)
    rhr = in_range("rhr", bin_mean(hr.t.values, hr.hr.values, 0.0, STEP, nb, min_count=10))
    act = in_range("activity", bin_mean(acc.t.values, np.abs(mag - 1.0), 0.0, STEP, nb, min_count=7500))
    mvar = bin_var(acc.t.values, mag, 0.0, STEP, nb, min_count=7500)
    series = blank("E1", nb)
    put(series, "E1", "rhr", rhr)
    put(series, "E1", "activity", act)
    put(series, "E1", "movement_var", mvar)
    # per-bin label: majority of valid 30 s epochs, needs >= 6 of 10 epochs agreeing
    ylab = np.full(nb, -1, dtype=np.int64)
    bins = (lab.t.values // STEP).astype(int)
    cls = np.array([MAP[int(v)] for v in lab.l.values])
    for b in np.unique(bins):
        c = cls[bins == b]
        vals, cnt = np.unique(c, return_counts=True)
        if cnt.max() >= 6:
            ylab[b] = vals[cnt.argmax()]
    return series, ylab


def windows(sid):
    r = build_subject(sid)
    if r is None:
        return []
    series, ylab = r
    nb = len(ylab)
    pad = np.full((T - 1, series.shape[1]), np.nan, dtype=np.float32)
    ext = np.vstack([pad, series])
    out = []
    for e in range(CONTEXT_STEPS - 1, nb, STRIDE):
        if ylab[e] < 0:
            continue
        x = ext[e: e + T].copy()     # bins e-T+1 .. e
        x[:T - CONTEXT_STEPS] = np.nan   # same context length for every window
        if np.isnan(x).all():
            continue
        out.append((x, int(ylab[e]), e * int(STEP)))
    return out
