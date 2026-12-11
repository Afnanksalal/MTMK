"""Train and evaluate A, B, C, CCD (classification) and A, B, C (E4 regression)."""
import copy
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import metrics, missingness
from .models import MAX_PARAMS, Net, n_params, selective_loss
from .schema import HEADS, PROCESSED

torch.set_num_threads(4)
EVAL_SEED = 2024


def load(task):
    d = np.load(f"{PROCESSED}/{task}.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}


class Scaler:
    """Robust z-score fit on train only. NaN stays NaN."""

    def __init__(self, X):
        C = X.shape[2]
        self.med, self.iqr = np.zeros(C, np.float32), np.ones(C, np.float32)
        for c in range(C):
            v = X[:, :, c]
            v = v[np.isfinite(v)]
            if len(v) >= 20:
                q1, med, q3 = np.percentile(v, [25, 50, 75])
                self.med[c], self.iqr[c] = med, max(q3 - q1, 1e-6)
        self.observed = np.array([np.isfinite(X[:, :, c]).any() for c in range(C)])

    def __call__(self, X):
        return (X - self.med) / self.iqr


class Prepared:
    def __init__(self, task, y_kind, head):
        d = load(task)
        self.d, self.kind = d, y_kind
        self.slots = HEADS[head]["slots"]
        tr = d["split"] == "train"
        self.scaler = Scaler(d["X"][tr])
        self.Z = self.scaler(d["X"]).astype(np.float32)
        self.M = np.isfinite(d["X"])
        self.y = d["y"]
        self.idx = {s: np.flatnonzero(d["split"] == s) for s in ("train", "val", "test")}
        self.C = d["X"].shape[2]
        self.n_cls = int(self.y.max()) + 1 if y_kind == "cls" else self.y.shape[1]
        self.fill_A = (-self.scaler.med / self.scaler.iqr).astype(np.float32)


def tensors(P, idx, M, variant):
    Z = P.Z[idx]
    Mi = M
    fill = P.fill_A if variant == "A" else np.zeros(P.C, np.float32)
    x = np.where(Mi, np.nan_to_num(Z), fill).astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(Mi.astype(np.float32))


def _loss(P, variant, out, y, target_cov=0.8):
    logits, s = out
    if P.kind == "cls":
        if variant == "CCD":
            return selective_loss(logits, s, y, target_cov=target_cov)
        return F.cross_entropy(logits, y)
    ok = torch.isfinite(y)
    return F.mse_loss(logits[ok], y[ok])


def _targets(P, idx):
    y = P.y[idx]
    if P.kind == "cls":
        return torch.from_numpy(y.astype(np.int64))
    ys = (y - P.scaler.med) / P.scaler.iqr   # target channels share the input channel order
    return torch.from_numpy(ys.astype(np.float32))


def predict(net, P, idx, M, variant, bs=512):
    net.eval()
    outs, sels = [], []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]
            x, m = tensors(P, j, M[i:i + bs], variant)
            lg, s = net(x, m)
            outs.append(lg)
            if s is not None:
                sels.append(s)
    lg = torch.cat(outs)
    return lg, (torch.cat(sels) if sels else None)


def train(P, variant, seed, epochs=40, lr=2e-3, bs=64, hidden=32, target_cov=0.8):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    net = Net(variant, P.C, P.n_cls, hidden=hidden)
    assert n_params(net) < MAX_PARAMS, n_params(net)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    tr, va = P.idx["train"], P.idx["val"]
    val_rng = np.random.RandomState(EVAL_SEED)
    Mval = missingness.mixed(P.M[va], val_rng)
    yva = _targets(P, va)
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(tr))
        for i in range(0, len(perm), bs):
            j = tr[perm[i:i + bs]]
            if len(j) < 4:
                continue
            Mb = missingness.mixed(P.M[j], rng)
            x, m = tensors(P, j, Mb, variant)
            y = _targets(P, j)
            opt.zero_grad()
            loss = _loss(P, variant, net(x, m), y, target_cov)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        lg, s = predict(net, P, va, Mval, variant)
        if P.kind == "cls":
            vl = float(F.cross_entropy(lg, yva))
        else:
            ok = torch.isfinite(yva)
            vl = float(F.mse_loss(lg[ok], yva[ok]))
        if vl < best - 1e-4:
            best, best_state, bad = vl, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= 8:
                break
    net.load_state_dict(best_state)
    info = {"val_loss": best, "epochs": ep + 1, "params": n_params(net)}
    if variant == "CCD":
        lg, s = predict(net, P, va, Mval, variant)
        p = torch.softmax(lg, 1).numpy()
        yv = P.y[va]
        _, info["val_aurc"] = metrics.risk_coverage(s.numpy(), p.argmax(1) == yv)
        info["target_cov"] = target_cov
    return net, info


def temperature(lg, y):
    """Post-hoc temperature scaling fit on validation logits."""
    T = torch.ones(1, requires_grad=True)
    opt = torch.optim.LBFGS([T], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        l = F.cross_entropy(lg / T.clamp(min=0.05), y)
        l.backward()
        return l
    opt.step(closure)
    return float(T.detach().clamp(min=0.05))


def evaluate_cls(P, nets, scenarios):
    """nets: dict variant -> trained net. Returns scenario -> method -> metrics."""
    te, va = P.idx["test"], P.idx["val"]
    y = P.y[te]
    res = {}
    # temperature for C on the mixed validation set
    Mval = missingness.mixed(P.M[va], np.random.RandomState(EVAL_SEED))
    lgv, _ = predict(nets["C"], P, va, Mval, "C")
    Tc = temperature(lgv, torch.from_numpy(P.y[va].astype(np.int64)))
    for sc in scenarios:
        M = missingness.apply(P.M[te], sc, np.random.RandomState(EVAL_SEED))
        pres = M.any(axis=1).sum(1) / np.maximum(P.M[te].any(axis=1).sum(1), 1)
        row = {}
        maj = np.bincount(P.y[P.idx["train"]]).argmax()
        pm = np.full((len(y), P.n_cls), 1e-6)
        pm[:, maj] = 1.0
        pm /= pm.sum(1, keepdims=True)
        row["majority"] = metrics.summarise(pm, y, np.ones(len(y)))
        for v in ("A", "B", "C"):
            lg, _ = predict(nets[v], P, te, M, v)
            p = torch.softmax(lg, 1).numpy()
            row[v] = metrics.summarise(p, y, p.max(1))
            if v == "C":
                pt = torch.softmax(lg / Tc, 1).numpy()
                row["C_ts"] = metrics.summarise(pt, y, pt.max(1))
                row["C_gate"] = metrics.summarise(p, y, pres + 1e-3 * p.max(1))
        lg, s = predict(nets["CCD"], P, te, M, "CCD")
        p = torch.softmax(lg, 1).numpy()
        row["CCD"] = metrics.summarise(p, y, s.numpy())
        row["CCD"]["mean_selection"] = float(torch.sigmoid(s).mean())
        res[sc] = row
    return res


def evaluate_reg(P, nets, scenarios):
    te = P.idx["test"]
    y = (P.y[te] - P.scaler.med) / P.scaler.iqr
    ok = np.isfinite(y)
    res = {}
    last = np.nanmean(P.Z[te][:, -24:, :], axis=1)          # persistence: mean of the last observed day
    glob_ = np.nanmedian(P.Z[P.idx["train"]], axis=(0, 1))
    for sc in scenarios:
        M = missingness.apply(P.M[te], sc, np.random.RandomState(EVAL_SEED))
        row = {}
        for v in ("A", "B", "C"):
            lg, _ = predict(nets[v], P, te, M, v)
            err = np.abs(lg.numpy() - y)
            row[v] = {P_name: float(np.nanmean(np.where(ok[:, c], err[:, c], np.nan)))
                      for c, P_name in enumerate(P.slots) if ok[:, c].any()}
        pers = np.where(M[:, -24:, :].any(axis=1), np.nanmean(np.where(M[:, -24:, :], P.Z[te][:, -24:, :], np.nan), axis=1), glob_)
        row["persistence"] = {P_name: float(np.nanmean(np.where(ok[:, c], np.abs(pers[:, c] - y[:, c]), np.nan)))
                              for c, P_name in enumerate(P.slots) if ok[:, c].any()}
        res[sc] = row
    return res
