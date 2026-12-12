"""Metrics for full-coverage and selective evaluation.

Selective prediction: rank units by a confidence score (higher = keep), keep the top
fraction c, and report the risk (mean loss) of the kept units. AURC is the mean risk over
all coverages 1/N..1 (Geifman et al. 2019); E-AURC subtracts the AURC of an oracle that
ranks by the true loss. Loss = 0/1 error for classification, mean absolute error (in
robust-z units) for regression.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

COVERAGES = (0.5, 0.8)


def auroc_binary(score: np.ndarray, pos: np.ndarray) -> float:
    pos = np.asarray(pos, bool)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc(prob: np.ndarray, y: np.ndarray) -> float:
    """Binary AUROC, or the macro one-vs-rest mean over classes present."""
    K = prob.shape[1]
    if K == 2:
        return auroc_binary(prob[:, 1], y == 1)
    vals = [auroc_binary(prob[:, k], y == k) for k in range(K)]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def ece(prob: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, pred = prob.max(1), prob.argmax(1)
    idx = np.clip((conf * bins).astype(int), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def nll(prob: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(prob[np.arange(len(y)), y], 1e-12, 1.0))))


def balanced_accuracy(pred: np.ndarray, y: np.ndarray, K: int) -> float:
    recalls = [np.mean(pred[y == k] == k) for k in range(K) if np.any(y == k)]
    return float(np.mean(recalls))


def macro_f1(pred: np.ndarray, y: np.ndarray, K: int) -> float:
    f = []
    for k in range(K):
        tp = np.sum((pred == k) & (y == k))
        fp = np.sum((pred == k) & (y != k))
        fn = np.sum((pred != k) & (y == k))
        if tp + fp + fn:
            f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def risk_curve(score: np.ndarray, loss: np.ndarray) -> np.ndarray:
    order = np.argsort(-np.asarray(score), kind="stable")
    return np.cumsum(np.asarray(loss, float)[order]) / np.arange(1, len(loss) + 1)


def aurc(score: np.ndarray, loss: np.ndarray) -> float:
    return float(risk_curve(score, loss).mean())


def e_aurc(score: np.ndarray, loss: np.ndarray) -> float:
    return aurc(score, loss) - aurc(-np.asarray(loss, float), loss)


def risk_at(score: np.ndarray, loss: np.ndarray, coverage: float) -> float:
    curve = risk_curve(score, loss)
    k = max(1, int(np.ceil(coverage * len(loss))))
    return float(curve[k - 1])


def classification(prob: np.ndarray, y: np.ndarray, score: np.ndarray) -> dict:
    K = prob.shape[1]
    pred = prob.argmax(1)
    loss = (pred != y).astype(float)
    out = {
        "acc": float(1 - loss.mean()),
        "bal_acc": balanced_accuracy(pred, y, K),
        "macro_f1": macro_f1(pred, y, K),
        "auroc": auroc(prob, y),
        "ece": ece(prob, y),
        "nll": nll(prob, y),
        "aurc": aurc(score, loss),
        "e_aurc": e_aurc(score, loss),
    }
    for c in COVERAGES:
        out[f"risk@{int(c * 100)}"] = risk_at(score, loss, c)
    return out


def regression_loss(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    ok = np.isfinite(y)
    err = np.where(ok, np.abs(pred - np.where(ok, y, 0.0)), 0.0)
    return err.sum(1) / np.maximum(ok.sum(1), 1)


def regression(pred: np.ndarray, y: np.ndarray, score: np.ndarray, names: list[str]) -> dict:
    loss = regression_loss(pred, y)
    out = {"mae": float(loss.mean()), "aurc": aurc(score, loss), "e_aurc": e_aurc(score, loss)}
    for c in COVERAGES:
        out[f"risk@{int(c * 100)}"] = risk_at(score, loss, c)
    for j, n in enumerate(names):
        ok = np.isfinite(y[:, j])
        if ok.any():
            out[f"mae_{n}"] = float(np.abs(pred[ok, j] - y[ok, j]).mean())
    return out
