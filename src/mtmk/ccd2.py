"""CCD v2: a shift-aware deferral score with no parameter fitted to error labels.

Pre-registered in docs/PREREGISTRATION_CCD2.md. Components, in order of application:

1. Fault-to-mask front end. For each channel, the longest run of identical consecutive
   observed values, as a fraction of the channel's observed samples, is compared with a
   threshold set on clean and quantised *training* windows: max(RUN_FLOOR, 99th
   percentile). Positions in longer runs are re-labelled missing.
2. Layout support. The set of channel-presence patterns seen in training windows, clean
   and under LAYOUT_DRAWS draws of the training scenarios. A window whose pattern (after
   step 1) is outside that set is "unsupported".
3. Test-time masking ensemble (TTME). The mask-aware model C is run TTME_PASSES times:
   once on the input, then with an extra mask drawn from the training scenarios on top;
   class probabilities are averaged (regression: mixture mean and variance).
4. SIRC score (Xia and Bouganis 2022). S1 = max averaged probability (regression: the
   empirical CDF, on validation windows, of minus the predictive log-std). S2 = minus the
   disagreement between zero-fill model A and the TTME of C (total variation distance;
   regression: absolute mean difference over the predictive std). With a = mean(S2) - 3
   SD(S2) and b = 1 / SD(S2), both measured on *unlabelled* validation windows under the
   training scenarios, score = -(1 - S1) (1 + exp(-b (S2 - a))).
5. Routing. Unsupported windows take A's prediction on the fault-masked input and are
   ranked after every supported window (ordered among themselves by A's confidence).

No error label is used anywhere; validation subjects provide only unlabelled statistics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import missingness, selective
from .config import TaskConfig
from .models import split_reg
from .train import make_input, predict

TTME_PASSES = 8
LAYOUT_DRAWS = 4
SIRC_DRAWS = 4
SIRC_K = 3.0
RUN_FLOOR = 0.10
RUN_PCTL = 99.0
CHUNK = 512
EXP_CLIP = 50.0


# ---------------------------------------------------------------- fault-to-mask


def repeat_runs(X: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per position, the length of its run of identical consecutive observed values, and per
    (window, channel) the number of observed values. Shapes [N, T, C] and [N, C]."""
    N, T, C = X.shape
    Xt = np.moveaxis(X, 2, 1).reshape(N * C, T)
    Mt = np.moveaxis(M, 2, 1).reshape(N * C, T)
    eq = np.zeros_like(Mt)
    eq[:, 1:] = Mt[:, 1:] & Mt[:, :-1] & (Xt[:, 1:] == Xt[:, :-1])
    run_id = np.cumsum(~eq, axis=1)
    gid = np.arange(N * C)[:, None] * (T + 1) + run_id
    counts = np.bincount(gid[Mt], minlength=N * C * (T + 1))
    length = np.where(Mt, counts[gid], 0)
    obs = Mt.sum(1)
    return np.moveaxis(length.reshape(N, C, T), 1, 2), obs.reshape(N, C)


def longest_repeat_fraction(X: np.ndarray, M: np.ndarray) -> np.ndarray:
    """[N, C]: longest identical run / observed count (NaN with fewer than 2 observed)."""
    out = []
    for i in range(0, len(X), CHUNK):
        length, obs = repeat_runs(X[i : i + CHUNK], M[i : i + CHUNK])
        with np.errstate(invalid="ignore", divide="ignore"):
            f = length.max(axis=1) / obs
        f[obs < 2] = np.nan
        out.append(f)
    return np.concatenate(out)


@dataclass(frozen=True)
class FaultMask:
    threshold: np.ndarray  # [C] fraction above which a run is a fault

    @classmethod
    def fit(cls, task: TaskConfig, X: np.ndarray, M: np.ndarray, quanta: np.ndarray, seed: int) -> FaultMask:
        clean = longest_repeat_fraction(X, M)
        Xq = missingness.quantise(X, quanta)
        quant = longest_repeat_fraction(Xq, M)
        both = np.concatenate([clean, quant])
        thr = np.full(X.shape[2], 1.0)
        for c in range(X.shape[2]):
            v = both[:, c]
            v = v[np.isfinite(v)]
            if len(v):
                thr[c] = max(RUN_FLOOR, float(np.percentile(v, RUN_PCTL)))
        return cls(thr)

    def apply(self, X: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (mask with fault runs removed, per-window flag that anything was removed)."""
        M2 = M.copy()
        for i in range(0, len(X), CHUNK):
            length, obs = repeat_runs(X[i : i + CHUNK], M[i : i + CHUNK])
            with np.errstate(invalid="ignore", divide="ignore"):
                frac = length / np.maximum(obs, 1)[:, None, :]
            bad = (length >= 2) & (frac > self.threshold[None, None, :]) & (obs[:, None, :] >= 2)
            M2[i : i + CHUNK] &= ~bad
        return M2, (M2 != M).any(axis=(1, 2))


# ---------------------------------------------------------------- layout support


def presence_code(M: np.ndarray) -> np.ndarray:
    present = M.any(axis=1)
    weights = 1 << np.arange(present.shape[1], dtype=np.int64)
    return present.astype(np.int64) @ weights


@dataclass(frozen=True)
class LayoutSupport:
    codes: frozenset

    @classmethod
    def fit(cls, task: TaskConfig, M: np.ndarray, seed: int) -> LayoutSupport:
        seen = set(presence_code(M).tolist())
        for r in range(LAYOUT_DRAWS):
            seen |= set(presence_code(missingness.mixed(task, M, missingness.rng_for("layout", seed, r))).tolist())
        return cls(frozenset(seen))

    def unsupported(self, M: np.ndarray) -> np.ndarray:
        codes = presence_code(M)
        return ~np.isin(codes, np.fromiter(self.codes, dtype=np.int64))


# ---------------------------------------------------------------- model passes


@dataclass
class Pass:
    pred: np.ndarray  # probabilities [N, K] or mean [N, D]
    conf: np.ndarray  # max probability, or minus mean log-std over target slots
    lstd: np.ndarray | None = None


def _run(net, Z, M, fill, task, slots) -> Pass:
    out, _ = predict(net, make_input(Z, M, fill), M)
    if task.kind == "cls":
        p = selective.softmax(out)
        return Pass(p, p.max(1))
    mean, logvar = split_reg(torch.from_numpy(out), task.n_out)
    lstd = 0.5 * logvar.numpy()
    return Pass(mean.numpy(), -lstd[:, slots].mean(1), lstd)


def ttme(net, Z, M, fill, task, slots, rng) -> Pass:
    passes = [_run(net, Z, M, fill, task, slots)]
    for _ in range(TTME_PASSES - 1):
        passes.append(_run(net, Z, missingness.mixed(task, M, rng), fill, task, slots))
    if task.kind == "cls":
        p = np.mean([q.pred for q in passes], axis=0)
        return Pass(p, p.max(1))
    means = np.stack([q.pred for q in passes])
    var = np.exp(2 * np.stack([q.lstd for q in passes])).mean(0) + means.var(0)
    lstd = 0.5 * np.log(var)
    return Pass(means.mean(0), -lstd[:, slots].mean(1), lstd)


def disagreement(a: Pass, c: Pass, kind: str, slots: np.ndarray) -> np.ndarray:
    if kind == "cls":
        return 0.5 * np.abs(a.pred - c.pred).sum(1)
    sd = np.exp(c.lstd[:, slots])
    return (np.abs(a.pred[:, slots] - c.pred[:, slots]) / np.maximum(sd, 1e-6)).mean(1)


# ---------------------------------------------------------------- score


@dataclass(frozen=True)
class Sirc:
    a: float
    b: float
    conf_ref: np.ndarray | None  # regression: sorted validation confidences for the ECDF

    def s1(self, conf: np.ndarray, kind: str) -> np.ndarray:
        if kind == "cls":
            return conf
        return np.searchsorted(self.conf_ref, conf, side="right") / max(1, len(self.conf_ref))

    def score(self, s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
        z = np.clip(-self.b * (s2 - self.a), -EXP_CLIP, EXP_CLIP)
        return -(1.0 - s1) * (1.0 + np.exp(z))


def ordered(supported_score: np.ndarray, unsupported: np.ndarray, fallback_conf: np.ndarray) -> np.ndarray:
    """Map supported SIRC scores to (0, 1] and unsupported windows to [-1, -0.5], so every
    supported window ranks above every unsupported one."""
    sup = 1.0 / (1.0 - supported_score)
    fb = -1.0 + 0.5 * np.clip(fallback_conf, 0.0, 1.0)
    return np.where(unsupported, fb, sup)


@dataclass
class CCD2:
    task: TaskConfig
    fault: FaultMask
    layouts: LayoutSupport
    sirc: Sirc
    slots: np.ndarray

    @classmethod
    def fit(cls, task, net_a, net_c, scaler, X, M, quanta, train_idx, val_idx, slots, fills, seed) -> CCD2:
        fault = FaultMask.fit(task, X[train_idx], M[train_idx], quanta, seed)
        Mtr, _ = fault.apply(X[train_idx], M[train_idx])
        layouts = LayoutSupport.fit(task, Mtr, seed)
        s2s, confs = [], []
        for r in range(SIRC_DRAWS):
            rng = missingness.rng_for("sirc", task.name, seed, r)
            Mv = missingness.mixed(task, M[val_idx], rng)
            Mv, _ = fault.apply(X[val_idx], Mv)
            Zv = scaler.transform(X[val_idx])
            pa = _run(net_a, Zv, Mv, fills["A"], task, slots)
            pc = ttme(net_c, Zv, Mv, fills["C"], task, slots, rng)
            s2s.append(-disagreement(pa, pc, task.kind, slots))
            confs.append(pc.conf)
        s2 = np.concatenate(s2s)
        sd = float(np.std(s2)) or 1e-6
        ref = np.sort(np.concatenate(confs)) if task.kind == "reg" else None
        return cls(task, fault, layouts, Sirc(float(np.mean(s2)) - SIRC_K * sd, 1.0 / sd, ref), slots)

    def score(self, net_a, net_c, Z, X, M, fills, rng) -> dict[str, np.ndarray]:
        """Every method of the v2 study on one batch. Keys: <method>/pred, <method>/score,
        plus flags. Z must be the scaled version of X."""
        task, slots = self.task, self.slots
        out: dict[str, np.ndarray] = {}
        a_raw = _run(net_a, Z, M, fills["A"], task, slots)
        c_raw = _run(net_c, Z, M, fills["C"], task, slots)
        out["A/pred"], out["A/score"] = a_raw.pred, a_raw.conf
        out["C/pred"], out["C/score"] = c_raw.pred, c_raw.conf
        c_tt = ttme(net_c, Z, M, fills["C"], task, slots, rng)
        out["C-TTME/pred"], out["C-TTME/score"] = c_tt.pred, c_tt.conf
        Mf, flagged = self.fault.apply(X, M)
        c_fm = _run(net_c, Z, Mf, fills["C"], task, slots)
        out["C+FM/pred"], out["C+FM/score"] = c_fm.pred, c_fm.conf
        a_fm = _run(net_a, Z, Mf, fills["A"], task, slots)
        c_fm_tt = ttme(net_c, Z, Mf, fills["C"], task, slots, rng)
        s1 = self.sirc.s1(c_fm_tt.conf, task.kind)
        s2 = -disagreement(a_fm, c_fm_tt, task.kind, slots)
        sirc = self.sirc.score(s1, s2)
        never = np.zeros(len(X), dtype=bool)
        out["CCD2-noroute/pred"] = c_fm_tt.pred
        out["CCD2-noroute/score"] = ordered(sirc, never, a_fm.conf)
        unsup = self.layouts.unsupported(Mf)
        a_s1 = self.sirc.s1(a_fm.conf, task.kind)
        route = unsup[:, None] if c_fm_tt.pred.ndim == 2 else unsup
        out["CCD2/pred"] = np.where(route, a_fm.pred, c_fm_tt.pred)
        out["CCD2/score"] = ordered(sirc, unsup, a_s1)
        out["flag/fault"] = flagged
        out["flag/unsupported"] = unsup
        return out

    def to_dict(self) -> dict:
        return {
            "fault_threshold": self.fault.threshold.tolist(),
            "n_layouts": len(self.layouts.codes),
            "sirc_a": self.sirc.a,
            "sirc_b": self.sirc.b,
            "ttme_passes": TTME_PASSES,
            "layout_draws": LAYOUT_DRAWS,
            "sirc_draws": SIRC_DRAWS,
            "sirc_k": SIRC_K,
            "run_floor": RUN_FLOOR,
            "run_percentile": RUN_PCTL,
        }
