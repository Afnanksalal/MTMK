import numpy as np
from sklearn.metrics import roc_auc_score


def ece(prob, y, bins=15):
    conf, pred = prob.max(1), prob.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def auroc(prob, y):
    try:
        if prob.shape[1] == 2:
            return float(roc_auc_score(y, prob[:, 1]))
        present = np.unique(y)
        if len(present) < 2:
            return float("nan")
        p = prob[:, present]
        p = p / p.sum(1, keepdims=True)
        yy = np.searchsorted(present, y)
        return float(roc_auc_score(yy, p, multi_class="ovr", average="macro"))
    except ValueError:
        return float("nan")


def risk_coverage(score, correct):
    """Order by score descending. Returns risk at each coverage k/N and AURC."""
    order = np.argsort(-score, kind="stable")
    err = 1.0 - correct[order].astype(float)
    k = np.arange(1, len(err) + 1)
    risk = np.cumsum(err) / k
    return risk, float(risk.mean())


def selective_acc(score, correct, cov):
    risk, _ = risk_coverage(score, correct)
    k = max(1, int(np.ceil(cov * len(correct))))
    return float(1.0 - risk[k - 1])


def summarise(prob, y, score):
    pred = prob.argmax(1)
    correct = pred == y
    _, aurc = risk_coverage(score, correct)
    return {
        "acc": float(correct.mean()),
        "auroc": auroc(prob, y),
        "ece": ece(prob, y),
        "aurc": aurc,
        "sel_acc_80": selective_acc(score, correct, 0.8),
        "sel_acc_50": selective_acc(score, correct, 0.5),
    }
