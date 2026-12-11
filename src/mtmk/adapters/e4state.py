"""WESAD and PPG-DaLiA -> E2 windows [24, 7], 5-min bins, windows end every minute.

Channels written: rmssd, rhr (from E4 IBI), skin_temp (wrist TEMP), activity
(wrist ACC in g, mean |norm(a) - 1|). spo2, circadian and sleep_duration are not
measured and stay NaN. Circadian is not rebuilt from the E4 start timestamp
because the local time zone is not stated in the data.

Wrist ACC units: WESAD pkl is raw E4 counts (g = counts / 64). The PPG-DaLiA pkl
is already in g. The converted median magnitude must be within 0.9 to 1.1 g.
"""
import io
import os
import pickle
import zipfile

import numpy as np

from ..binning import bin_mean
from ..schema import DATA, HEADS, blank, in_range, put

T = HEADS["E2"]["shape"][0]
BIN_MIN = 5
MIN_BEATS = 10
MIN_CONTEXT_MIN = 10

# Leakage control. WESAD sessions (~90 min) are shorter than the 2 h window, so left
# padding would encode time since session start, and the protocol order (baseline
# before stress) would then leak the label through the mask. Every WESAD window
# therefore carries the same fixed context (3 bins = 15 min), identical NaN padding
# for all labels. PPG-DaLiA uses the same fixed 15 min context: with a full 2 h
# requirement almost every window falls in the late, mostly static part of the session
# and one class is left.
WESAD_CONTEXT_BINS = 3
DALIA_CONTEXT_BINS = 3


def _ibi(zip_path):
    z = zipfile.ZipFile(zip_path)
    lines = z.read("IBI.csv").decode().splitlines()[1:]
    a = np.array([[float(v) for v in ln.split(",")] for ln in lines if ln.strip()])
    return a[:, 0], a[:, 1]


def _clean_ibi(t, ibi):
    ok = (ibi >= 0.3) & (ibi <= 2.0)
    return t[ok], ibi[ok]


def _minute_series(sig, fs, nmin, fn):
    n = int(fs * 60)
    out = np.full(nmin, np.nan)
    for m in range(nmin):
        seg = sig[m * n:(m + 1) * n]
        if len(seg) >= 0.5 * n:
            out[m] = fn(seg)
    return out


def _hrv_bins(bt, bibi, end_min):
    """rmssd (ms), sdnn (ms), mean hr (bpm) for the 5-min bin ending at minute end_min (exclusive)."""
    lo, hi = (end_min - BIN_MIN) * 60.0, end_min * 60.0
    i0, i1 = np.searchsorted(bt, lo), np.searchsorted(bt, hi)
    t, x = bt[i0:i1], bibi[i0:i1]
    if len(x) < MIN_BEATS:
        return np.nan, np.nan, np.nan
    gap_ok = np.diff(t) <= 2.0
    d = np.diff(x)[gap_ok]
    if len(d) < MIN_BEATS - 1:
        return np.nan, np.nan, np.nan
    return float(np.sqrt(np.mean(d ** 2)) * 1000), float(np.std(x) * 1000), float(60.0 / np.mean(x))


def build_series(acc_g, temp, ibi_t, ibi, minute_label, n_min):
    """Per-minute temp and activity and the beat arrays; bins are assembled per window."""
    act_min = _minute_series(acc_g, 32, n_min, lambda s: float(np.mean(np.abs(np.linalg.norm(s, axis=1) - 1.0))))
    tmp_min = _minute_series(temp[:, 0], 4, n_min, lambda s: float(np.mean(s)))
    # warm-up spike rule: >0.5 C change between consecutive minutes invalidates the minute
    spike = np.zeros(n_min, bool)
    d = np.abs(np.diff(tmp_min))
    spike[1:] = d > 0.5
    tmp_min[spike] = np.nan
    return act_min, tmp_min


def windows_from(acc_g, temp, ibi_t, ibi, minute_label, pos_classes, neg_classes, context_bins):
    """Yield (x [24,7], y, end_minute). Label rule: >= 4 of the last 5 minutes in one valid class."""
    n_min = len(minute_label)
    bt, bibi = _clean_ibi(ibi_t, ibi)
    act_min, tmp_min = build_series(acc_g, temp, bt, bibi, minute_label, n_min)
    out = []
    for end in range(context_bins * BIN_MIN, n_min + 1):
        last = minute_label[end - 5:end]
        pos, neg = np.sum(np.isin(last, pos_classes)), np.sum(np.isin(last, neg_classes))
        if pos >= 4:
            y = 1
        elif neg >= 4:
            y = 0
        else:
            continue
        x = blank("E2", T)
        for k in range(T):
            if T - 1 - k >= context_bins:
                continue
            e = end - (T - 1 - k) * BIN_MIN
            s = e - BIN_MIN
            if s < 0:
                continue
            rm, sd, hr = _hrv_bins(bt, bibi, e)
            x[k, 0] = in_range("rmssd", [rm])[0]
            x[k, 1] = in_range("rhr", [hr])[0]
            tm = tmp_min[s:e]
            if np.sum(np.isfinite(tm)) >= 3:
                x[k, 2] = in_range("skin_temp", [np.nanmean(tm)])[0]
            am = act_min[s:e]
            if np.sum(np.isfinite(am)) >= 3:
                x[k, 4] = in_range("activity", [np.nanmean(am)])[0]
        if np.isnan(x).all():
            continue
        out.append((x, y, end * 60))
    return out


def _check_g(acc_g, name):
    med = float(np.median(np.linalg.norm(acc_g, axis=1)))
    if not 0.9 <= med <= 1.1:
        raise ValueError(f"{name}: wrist ACC median magnitude {med:.3f} g outside 0.9 to 1.1 g")


def wesad_subjects():
    return sorted(d for d in os.listdir(f"{DATA}/wesad") if d.startswith("S"))


def wesad_windows(sid):
    base = f"{DATA}/wesad/{sid}"
    d = pickle.load(open(f"{base}/{sid}.pkl", "rb"), encoding="latin1")
    acc = d["signal"]["wrist"]["ACC"].astype(np.float64) / 64.0
    _check_g(acc, f"wesad {sid}")
    temp = d["signal"]["wrist"]["TEMP"]
    lab = d["label"].astype(int)
    n_min = len(lab) // (700 * 60)
    mlab = np.array([np.bincount(lab[m * 42000:(m + 1) * 42000], minlength=8).argmax() for m in range(n_min)])
    ibi_t, ibi = _ibi(f"{base}/{sid}_E4_Data.zip")
    # baseline (1) is the negative class, stress (2) the positive class
    return windows_from(acc, temp, ibi_t, ibi, mlab, [2], [1], WESAD_CONTEXT_BINS)


DALIA_DYNAMIC = [2, 4, 7]       # stairs, cycling, walking
DALIA_STATIC = [1, 5, 6, 8]     # sitting, driving, lunch, working (table soccer 3 and transients 0 ignored)


def dalia_subjects():
    return sorted((d for d in os.listdir(f"{DATA}/ppg-dalia") if d.startswith("S")), key=lambda s: int(s[1:]))


def dalia_windows(sid):
    base = f"{DATA}/ppg-dalia/{sid}"
    d = pickle.load(open(f"{base}/{sid}.pkl", "rb"), encoding="latin1")
    acc = d["signal"]["wrist"]["ACC"].astype(np.float64)   # already in g
    _check_g(acc, f"ppg-dalia {sid}")
    temp = d["signal"]["wrist"]["TEMP"]
    act = d["activity"].reshape(-1).astype(int)             # 4 Hz
    n_min = len(act) // (4 * 60)
    mlab = np.array([np.bincount(act[m * 240:(m + 1) * 240], minlength=9).argmax() for m in range(n_min)])
    z = zipfile.ZipFile(f"{base}/{sid}_E4.zip")
    lines = z.read("IBI.csv").decode().splitlines()[1:]
    a = np.array([[float(v) for v in ln.split(",")] for ln in lines if ln.strip()])
    return windows_from(acc, temp, a[:, 0], a[:, 1], mlab, DALIA_DYNAMIC, DALIA_STATIC, DALIA_CONTEXT_BINS)
