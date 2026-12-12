"""Signal-pipeline validation against reference annotations.

* MIT-BIH Arrhythmia: R-peak detector sensitivity and positive predictivity, 150 ms
  tolerance (ANSI/AAMI EC57 convention), all 48 records and the 44 non-paced ones.
* BIDMC: (a) ECG vs PPG inter-beat agreement (HR, RMSSD) per 1-min window,
  (b) respiratory-rate error of ECG-derived respiration and of the impedance channel
  against manual breath annotations per 1-min window,
  (c) RMSSD error under simulated random beat loss (2, 5, 10 percent) with all cleaning
  rules, without the adjacency rule, and without any cleaning.

Breath reference: the mean of the two independent annotators' breath counts.
"""

from __future__ import annotations

import itertools
import logging
import warnings
from pathlib import Path

import numpy as np
import wfdb

from .paths import DATA
from .signal import ecg, hrv, ppg, resp
from .signal.filters import bandpass

log = logging.getLogger(__name__)

BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")
PACED = {"102", "104", "107", "217"}
TOL_S = 0.15


def _read_record(path: Path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return wfdb.rdrecord(str(path))


def _read_ann(path: Path, ext: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return wfdb.rdann(str(path), ext)


def match_beats(ref: np.ndarray, det: np.ndarray, tol: int) -> tuple[int, int, int]:
    """Greedy one-to-one matching inside +-tol samples. Returns (TP, FN, FP)."""
    ref = np.sort(ref)
    det = np.sort(det)
    used = np.zeros(len(det), dtype=bool)
    tp = 0
    j0 = 0
    for r in ref:
        while j0 < len(det) and det[j0] < r - tol:
            j0 += 1
        j = j0
        best, best_d = -1, tol + 1
        while j < len(det) and det[j] <= r + tol:
            if not used[j] and abs(int(det[j]) - int(r)) < best_d:
                best, best_d = j, abs(int(det[j]) - int(r))
            j += 1
        if best >= 0:
            used[best] = True
            tp += 1
    return tp, len(ref) - tp, int((~used).sum())


def _in_flutter(det: np.ndarray, ann) -> np.ndarray:
    """EC57: detections inside ventricular flutter/fibrillation episodes ('[' to ']') are not scored."""
    out = np.zeros(len(det), dtype=bool)
    start = None
    for s, sym in zip(ann.sample, ann.symbol):
        if sym == "[":
            start = s
        elif sym == "]" and start is not None:
            out |= (det >= start) & (det <= s)
            start = None
    return out


def mitdb(root: Path | None = None) -> dict:
    root = root or DATA / "mitdb"
    records = [ln.strip() for ln in (root / "RECORDS").read_text().split() if ln.strip()]
    rows = []
    for rec in records:
        r = _read_record(root / rec)
        a = _read_ann(root / rec, "atr")
        fs = float(r.fs)
        ref = np.array([s for s, sym in zip(a.sample, a.symbol) if sym in BEAT_SYMBOLS])
        det = ecg.detect_r_peaks(r.p_signal[:, 0], fs)
        det = det[~_in_flutter(det, a)]
        tp, fn, fp = match_beats(ref, det, int(TOL_S * fs))
        rows.append(
            {
                "record": rec,
                "beats": len(ref),
                "tp": tp,
                "fn": fn,
                "fp": fp,
                "se": tp / max(1, tp + fn),
                "ppv": tp / max(1, tp + fp),
            }
        )

    def gross(sel):
        tp = sum(x["tp"] for x in sel)
        fn = sum(x["fn"] for x in sel)
        fp = sum(x["fp"] for x in sel)
        return {
            "records": len(sel),
            "beats": tp + fn,
            "se": tp / (tp + fn),
            "ppv": tp / (tp + fp),
            "f1": 2 * tp / (2 * tp + fn + fp),
        }

    return {
        "all": gross(rows),
        "non_paced": gross([x for x in rows if x["record"] not in PACED]),
        "per_record": rows,
        "tolerance_s": TOL_S,
        "note": "detector threshold was tuned on this database; numbers are in-sample",
    }


def _bland_altman(a: np.ndarray, b: np.ndarray) -> dict:
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    if len(d) < 3:
        return {"n": int(len(d))}
    sd = float(np.std(d, ddof=1))
    return {
        "n": int(len(d)),
        "bias": float(d.mean()),
        "loa_low": float(d.mean() - 1.96 * sd),
        "loa_high": float(d.mean() + 1.96 * sd),
        "mae": float(np.abs(d).mean()),
        "pearson_r": float(np.corrcoef(a[ok], b[ok])[0, 1]),
    }


def _drop_beats(peaks: np.ndarray, frac: float, rng: np.random.RandomState) -> np.ndarray:
    keep = rng.rand(len(peaks)) >= frac
    return peaks[keep]


def bidmc(root: Path | None = None, window_s: float = 60.0, seed: int = 0) -> dict:
    root = root or DATA / "bidmc"
    recs = sorted(p.stem for p in root.glob("bidmc[0-9][0-9].hea"))
    hr_e, hr_p, rm_e, rm_p = [], [], [], []
    rr_ref, rr_edr, rr_imp = [], [], []
    loss = {f: {"all_rules": [], "no_adjacency": [], "no_cleaning": []} for f in (0.02, 0.05, 0.10)}
    rng = np.random.RandomState(seed)
    for rec in recs:
        r = _read_record(root / rec)
        fs = float(r.fs)
        names = [n.strip().rstrip(",") for n in r.sig_name]
        sig = {n: r.p_signal[:, i] for i, n in enumerate(names)}
        ecg_names = [n for n in names if n not in ("RESP", "PLETH")]
        if not ecg_names:
            log.warning("bidmc %s: no ECG lead, skipped", rec)
            continue
        ecg_lead = sig["II"] if "II" in sig else sig[ecg_names[0]]
        dur = len(ecg_lead) / fs
        edges = np.arange(0, dur - window_s + 1e-9, window_s)
        edges = np.append(edges, edges[-1] + window_s) if len(edges) else np.array([0.0, window_s])
        pk_e = ecg.detect_r_peaks(ecg_lead, fs)
        pk_p = ppg.detect_peaks(sig["PLETH"], fs)
        se = hrv.window_stats(hrv.from_peaks(pk_e, fs), edges, min_beats=20)
        sp = hrv.window_stats(hrv.from_peaks(pk_p, fs), edges, min_beats=20)
        hr_e.append(se[:, 0])
        hr_p.append(sp[:, 0])
        rm_e.append(se[:, 1])
        rm_p.append(sp[:, 1])
        ann = _read_ann(root / rec, "breath")
        per_annotator = []
        for who in sorted(set(ann.aux_note)):
            t = ann.sample[np.array(ann.aux_note) == who] / fs
            per_annotator.append(
                [np.sum((t >= lo) & (t < hi)) * 60.0 / window_s for lo, hi in itertools.pairwise(edges)]
            )
        ref = np.mean(np.array(per_annotator, dtype=float), axis=0)
        rr_ref.append(ref)
        f = bandpass(ecg_lead, fs, 5.0, 15.0)
        rr_edr.append(resp.rate_from_rpeaks(f, pk_e, fs, edges))
        rr_imp.append(resp.rate_from_signal(sig["RESP"], fs, edges))
        full = hrv.window_stats(hrv.from_peaks(pk_e, fs), edges, min_beats=20)[:, 1]
        for frac in loss:
            dropped = _drop_beats(pk_e, frac, rng)
            s = hrv.from_peaks(dropped, fs)
            variants = {
                "all_rules": s,
                "no_adjacency": hrv.IBISeries(s.t, s.ibi, s.valid, np.ones_like(s.adjacent)),
                "no_cleaning": hrv.IBISeries(s.t, s.ibi, np.isfinite(s.ibi), np.ones_like(s.adjacent)),
            }
            for name, v in variants.items():
                loss[frac][name].append(hrv.window_stats(v, edges, min_beats=20)[:, 1] - full)
    cat = np.concatenate
    out = {
        "records": len(recs),
        "window_s": window_s,
        "hr_ecg_vs_ppg_bpm": _bland_altman(cat(hr_p), cat(hr_e)),
        "rmssd_ecg_vs_ppg_ms": _bland_altman(cat(rm_p), cat(rm_e)),
        "resp_rate_edr_vs_annotation_brpm": _bland_altman(cat(rr_edr), cat(rr_ref)),
        "resp_rate_impedance_vs_annotation_brpm": _bland_altman(cat(rr_imp), cat(rr_ref)),
        "edr_coverage": float(np.isfinite(cat(rr_edr)).mean()),
        "rmssd_bias_under_beat_loss_ms": {},
    }
    for frac, d in loss.items():
        out["rmssd_bias_under_beat_loss_ms"][str(frac)] = {
            name: {"median_abs_error": float(np.nanmedian(np.abs(cat(v)))), "mean_error": float(np.nanmean(cat(v)))}
            for name, v in d.items()
        }
    return out
