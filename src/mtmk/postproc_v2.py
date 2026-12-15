"""Time-gap-aware hybrid DNN-HMM sequence post-processing (causal forward filter and
forward-backward marginal smoother) and strictly positive shift-aware DeferralV2."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import metrics
from .config import TaskConfig

SEQ_TASKS = ("E1", "E1eeg", "E1multi", "E2cap")
MAX_GAP_STEPS = 20


def step_dt_for(task: TaskConfig) -> float:
    if task.spec.step_s is not None and "stride_bins" in task.window:
        return float(task.spec.step_s * int(task.window["stride_bins"]))
    if "stride_min" in task.window:
        return float(int(task.window["stride_min"]) * 60.0)
    if task.spec.step_s is not None:
        return float(task.spec.step_s)
    return 1.0


@dataclass(frozen=True)
class DeferralV2:
    """Strictly positive deferral score compatible with single-graph TFLite export."""

    kind: str
    lambda_cov: float
    target_slots: tuple[int, ...] = ()

    def score(self, prob_or_lstd: np.ndarray, obs_frac: np.ndarray) -> np.ndarray:
        obs = np.clip(np.asarray(obs_frac, dtype=np.float64), 1e-4, 1.0)
        if self.kind == "cls":
            p = np.clip(np.asarray(prob_or_lstd, dtype=np.float64), 1e-12, 1.0)
            p = p / p.sum(axis=1, keepdims=True)
            k = p.shape[1]
            ent = -(p * np.log(p)).sum(axis=1) / np.log(k)
            base = 0.5 * p.max(axis=1) + 0.5 * (1.0 - ent)
        else:
            lstd = np.asarray(prob_or_lstd, dtype=np.float64)
            slots = list(self.target_slots) if len(self.target_slots) else list(range(lstd.shape[1]))
            base = np.exp(-np.clip(lstd[:, slots].mean(axis=1), -10.0, 10.0))
        out = base * (obs**self.lambda_cov) if self.lambda_cov > 0.0 else base
        return out.astype(np.float32)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "lambda_cov": float(self.lambda_cov),
            "target_slots": list(self.target_slots),
        }


def fit_deferral_v2(
    kind: str,
    val_pred: np.ndarray,
    val_lstd: np.ndarray | None,
    val_obs_frac: np.ndarray,
    val_y: np.ndarray,
    target_slots: np.ndarray,
) -> DeferralV2:
    slots = tuple(int(s) for s in target_slots)
    if kind == "cls":
        loss = (val_pred.argmax(1) != val_y.astype(int)).astype(float)
        inp = val_pred
    else:
        if val_lstd is None:
            raise ValueError("regression fit_deferral_v2 requires val_lstd")
        sl = list(slots) if len(slots) else list(range(val_pred.shape[1]))
        loss = metrics.regression_loss(val_pred[:, sl], val_y[:, sl])
        inp = val_lstd

    best = DeferralV2(kind=kind, lambda_cov=0.0, target_slots=slots)
    best_aurc = metrics.aurc(best.score(inp, val_obs_frac), loss)
    for lam in (0.15, 0.30):
        cand = DeferralV2(kind=kind, lambda_cov=lam, target_slots=slots)
        a = metrics.aurc(cand.score(inp, val_obs_frac), loss)
        if a < best_aurc - 1e-4:
            best_aurc = a
            best = cand
    return best


def _group_records(records: np.ndarray, starts: np.ndarray) -> list[np.ndarray]:
    """Return index arrays sorted by ``starts`` for each unique record."""
    rec_str = np.asarray(records, dtype=str)
    st = np.asarray(starts, dtype=np.float64)
    # Lexsort by (record, start) in O(N log N)
    order = np.lexsort((st, rec_str))
    sorted_rec = rec_str[order]
    change = np.r_[0, np.flatnonzero(sorted_rec[1:] != sorted_rec[:-1]) + 1, len(order)]
    return [order[change[i] : change[i + 1]] for i in range(len(change) - 1)]


def _estimate_markov(
    records: np.ndarray, starts: np.ndarray, y: np.ndarray, K: int, step_dt: float, laplace: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    counts = np.full((K, K), laplace, dtype=np.float64)
    yi = np.asarray(y, dtype=np.int64)
    st = np.asarray(starts, dtype=np.float64)
    dt_ref = max(float(step_dt), 1.0)
    for idx in _group_records(records, st):
        if len(idx) < 2:
            continue
        dt = np.diff(st[idx])
        steps = np.rint(dt / dt_ref).astype(int)
        adj = steps == 1
        if adj.any():
            a = yi[idx[:-1]][adj]
            b = yi[idx[1:]][adj]
            np.add.at(counts, (a, b), 1.0)
    A = counts / counts.sum(axis=1, keepdims=True)
    pi_counts = np.bincount(yi, minlength=K).astype(np.float64) + laplace
    pi = pi_counts / pi_counts.sum()
    return A, pi


@dataclass(frozen=True)
class SeqPostProcessor:
    """Scaled-likelihood gap-aware HMM post-processor with stationary initial prior."""

    transition: np.ndarray  # [K, K]
    prior: np.ndarray  # [K]
    step_dt: float
    gamma: float
    beta: float

    def _powers(self) -> dict[int, np.ndarray]:
        pows = {1: self.transition}
        for m in range(2, MAX_GAP_STEPS + 1):
            pows[m] = pows[m - 1] @ self.transition
        return pows

    def _emissions(self, p_seq: np.ndarray) -> np.ndarray:
        log_p = np.log(np.clip(p_seq.astype(np.float64), 1e-12, 1.0))
        log_pi = np.log(np.clip(self.prior, 1e-6, 1.0))[None, :]
        z = self.gamma * log_p - self.beta * log_pi
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def filter_causal(self, records: np.ndarray, starts: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """Real-time forward HMM filter using only past and current windows within each record."""
        out = np.asarray(probs, dtype=np.float32).copy()
        if self.gamma <= 0.0 or len(out) == 0:
            return out
        pows = self._powers()
        st = np.asarray(starts, dtype=np.float64)
        dt_ref = max(float(self.step_dt), 1.0)
        for idx in _group_records(records, st):
            if len(idx) < 2:
                continue
            e = self._emissions(out[idx])
            m_steps = np.clip(np.rint(np.diff(st[idx]) / dt_ref).astype(int), 1, MAX_GAP_STEPS)
            alpha = np.empty_like(e)
            a0 = self.prior * e[0]
            alpha[0] = a0 / max(a0.sum(), 1e-12)
            for t in range(1, len(idx)):
                pred = alpha[t - 1] @ pows[int(m_steps[t - 1])]
                at = pred * e[t]
                alpha[t] = at / max(at.sum(), 1e-12)
            out[idx] = alpha.astype(np.float32)
        return out

    def smooth_fb(self, records: np.ndarray, starts: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """Offline forward-backward marginal posterior smoother across each record."""
        out = np.asarray(probs, dtype=np.float32).copy()
        if self.gamma <= 0.0 or len(out) == 0:
            return out
        pows = self._powers()
        st = np.asarray(starts, dtype=np.float64)
        dt_ref = max(float(self.step_dt), 1.0)
        K = out.shape[1]
        for idx in _group_records(records, st):
            L = len(idx)
            if L < 2:
                continue
            e = self._emissions(out[idx])
            m_steps = np.clip(np.rint(np.diff(st[idx]) / dt_ref).astype(int), 1, MAX_GAP_STEPS)
            alpha = np.empty_like(e)
            a0 = self.prior * e[0]
            alpha[0] = a0 / max(a0.sum(), 1e-12)
            for t in range(1, L):
                pred = alpha[t - 1] @ pows[int(m_steps[t - 1])]
                at = pred * e[t]
                alpha[t] = at / max(at.sum(), 1e-12)

            beta_b = np.empty_like(e)
            beta_b[L - 1] = np.full(K, 1.0 / K, dtype=np.float64)
            for t in range(L - 2, -1, -1):
                bt = pows[int(m_steps[t])] @ (e[t + 1] * beta_b[t + 1])
                beta_b[t] = bt / max(bt.sum(), 1e-12)

            post = alpha * beta_b
            post = post / np.maximum(post.sum(axis=1, keepdims=True), 1e-12)
            out[idx] = post.astype(np.float32)
        return out

    @classmethod
    def fit(
        cls,
        records_train: np.ndarray,
        starts_train: np.ndarray,
        y_train: np.ndarray,
        K: int,
        step_dt: float,
        val_records: np.ndarray,
        val_starts: np.ndarray,
        val_probs: np.ndarray,
        val_obs_frac: np.ndarray,
        val_y: np.ndarray,
        deferral: DeferralV2,
    ) -> SeqPostProcessor:
        A, pi = _estimate_markov(records_train, starts_train, y_train, K, step_dt)
        yv = np.asarray(val_y, dtype=int)
        best = cls(transition=A, prior=pi, step_dt=step_dt, gamma=0.0, beta=0.0)
        loss0 = (val_probs.argmax(1) != yv).astype(float)
        best_obj = float(1.0 - loss0.mean()) - 0.5 * metrics.aurc(deferral.score(val_probs, val_obs_frac), loss0)

        grid = ((0.5, 0.25), (0.75, 0.25), (0.75, 0.50), (1.0, 0.50), (1.0, 0.75), (1.25, 0.75))
        for g, b in grid:
            cand = cls(transition=A, prior=pi, step_dt=step_dt, gamma=g, beta=b)
            ps = cand.smooth_fb(val_records, val_starts, val_probs)
            loss_s = (ps.argmax(1) != yv).astype(float)
            obj = float(1.0 - loss_s.mean()) - 0.5 * metrics.aurc(deferral.score(ps, val_obs_frac), loss_s)
            if obj > best_obj + 1e-4:
                best_obj = obj
                best = cand
        return best

    def to_dict(self) -> dict:
        return {
            "transition": self.transition.tolist(),
            "prior": self.prior.tolist(),
            "step_dt": float(self.step_dt),
            "gamma": float(self.gamma),
            "beta": float(self.beta),
        }
