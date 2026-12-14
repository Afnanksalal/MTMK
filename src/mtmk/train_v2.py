"""Dual-Track supervised training, full-spectrum 1..C + freeze curriculum, privileged
full-to-masked knowledge distillation, Cosine+EMA optimization, and validation-gated
calibration for MTMK v2."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import metrics, missingness, selective
from .config import TaskConfig
from .models import n_params, per_sample_loss, split_reg
from .models_v2 import NetV2
from .train import epoch_order

KD_TEMPERATURE = 2.0


def _random_k_channels(M: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Keep k ~ Uniform(1, n_avail) channels per window, explicitly covering single-channel layouts."""
    av = M.any(axis=1)
    n_av = av.sum(axis=1)
    k = np.array([rng.randint(1, int(n) + 1) if n >= 1 else 0 for n in n_av])
    score = np.where(av, rng.rand(*av.shape), -1.0)
    order = np.argsort(-score, axis=1)
    rank = np.empty_like(order)
    rank[np.arange(len(M))[:, None], order] = np.arange(M.shape[2])[None, :]
    keep = av & (rank < k[:, None])
    return M & keep[:, None, :]


def curriculum_batch(
    task: TaskConfig, X: np.ndarray, M: np.ndarray, rng: np.random.RandomState, mode: str = "student"
) -> tuple[np.ndarray, np.ndarray]:
    """Generate training inputs ``(X_aug, M_aug)`` under Teacher (mild) or Student (1..C + freeze) curriculum."""
    n = len(X)
    Xo = X.copy()
    Mo = M.copy()
    multi = task.spec.n_channels > 1

    if mode == "teacher":
        # 50% full, 50% mild missingness so teacher representations are accurate and calibrated
        choices = ("full", "full", "chan75", "block") if multi else ("full", "full", "block")
        pick = rng.randint(0, len(choices), size=n)
        for idx_c, name in enumerate(choices):
            sel = np.flatnonzero(pick == idx_c)
            if len(sel) and name != "full":
                Xo[sel], Mo[sel] = missingness.apply(task, name, X[sel], M[sel], np.full(M.shape[2], np.nan), rng)
        return Xo, Mo

    if multi:
        # 0: full (20%), 1: chan75/50/25 (25%), 2: rand_k 1..C (25%), 3: block (20%), 4: stale_aug (10%)
        probs = np.array([0.20, 0.25, 0.25, 0.20, 0.10])
        pick = rng.choice(5, size=n, p=probs)
        sel1 = np.flatnonzero(pick == 1)
        if len(sel1):
            Mo[sel1] = missingness.mixed(task, M[sel1], rng)
        sel2 = np.flatnonzero(pick == 2)
        if len(sel2):
            Mo[sel2] = _random_k_channels(M[sel2], rng)
        sel3 = np.flatnonzero(pick == 3)
        if len(sel3):
            Mo[sel3] = missingness.block(M[sel3], task.block_frac, rng)
        sel4 = np.flatnonzero(pick == 4)
        if len(sel4):
            Xo[sel4], Mo[sel4] = missingness.stale(X[sel4], M[sel4], 0.35, rng)
        return Xo, Mo

    # Single-channel student curriculum: 45% full, 40% block, 15% stale_aug
    pick = rng.choice(3, size=n, p=np.array([0.45, 0.40, 0.15]))
    sel1 = np.flatnonzero(pick == 1)
    if len(sel1):
        Mo[sel1] = missingness.block(M[sel1], task.block_frac, rng)
    sel2 = np.flatnonzero(pick == 2)
    if len(sel2):
        Xo[sel2], Mo[sel2] = missingness.stale(X[sel2], M[sel2], 0.35, rng)
    return Xo, Mo


def task_loss_v2(kind: str, out: torch.Tensor, y: torch.Tensor, n_out: int, label_smooth: float = 0.02) -> torch.Tensor:
    if kind == "cls":
        return F.cross_entropy(out, y, reduction="none", label_smoothing=label_smooth)
    gnll = per_sample_loss("reg", out, y, n_out)
    mean, _ = split_reg(out, n_out)
    ok = torch.isfinite(y)
    yy = torch.where(ok, y, torch.zeros_like(y))
    huber = torch.where(ok, F.smooth_l1_loss(mean, yy, reduction="none"), torch.zeros_like(mean))
    huber_row = huber.sum(1) / ok.sum(1).clamp(min=1)
    return gnll + 0.20 * huber_row


def distill_loss(
    kind: str,
    student_out: torch.Tensor,
    teacher_out: torch.Tensor,
    y: torch.Tensor,
    n_out: int,
    alpha: float = 0.5,
    temp_kd: float = KD_TEMPERATURE,
    label_smooth: float = 0.02,
) -> torch.Tensor:
    """Privileged full-to-masked distillation objective for classification and heteroscedastic regression."""
    l_task = task_loss_v2(kind, student_out, y, n_out, label_smooth=label_smooth).mean()
    if kind == "cls":
        log_ps = F.log_softmax(student_out / temp_kd, dim=-1)
        pt = F.softmax(teacher_out.detach() / temp_kd, dim=-1)
        l_kd = F.kl_div(log_ps, pt, reduction="batchmean") * (temp_kd**2)
        return (1.0 - alpha) * l_task + alpha * l_kd

    ms, lvs = split_reg(student_out, n_out)
    mt, lvt = split_reg(teacher_out.detach(), n_out)
    ok = torch.isfinite(y)
    if not ok.any():
        return l_task
    vs = lvs.exp()
    vt = lvt.exp()
    kl = 0.5 * (lvs - lvt + (vt + (mt - ms) ** 2) / torch.clamp(vs, min=1e-6) - 1.0)
    kl_masked = torch.where(ok, kl, torch.zeros_like(kl)).sum() / ok.sum().clamp(min=1)
    huber_kd = F.smooth_l1_loss(ms[ok], mt[ok])
    return (1.0 - alpha) * l_task + alpha * (0.5 * kl_masked + 0.5 * huber_kd)


def predict_v2(net: NetV2, X: np.ndarray, M: np.ndarray, batch: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Batched deterministic forward pass returning ``(raw_out, obs_frac)``."""
    net.eval()
    outs, fracs = [], []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(np.nan_to_num(X[i : i + batch], nan=0.0).astype(np.float32))
            mb = torch.from_numpy(M[i : i + batch].astype(np.float32))
            o, _, f = net(xb, mb)
            outs.append(o.numpy())
            fracs.append(f.numpy())
    return np.concatenate(outs, axis=0), np.concatenate(fracs, axis=0)


def _update_ema(ema_state: dict[str, torch.Tensor], net: NetV2, decay: float) -> None:
    with torch.no_grad():
        for k, v in net.state_dict().items():
            if v.is_floating_point():
                ema_state[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
            else:
                ema_state[k].copy_(v)


def fit_v2(
    task: TaskConfig,
    track: str,
    net: NetV2,
    X: np.ndarray,
    M: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    seed: int,
    teacher_out_train: np.ndarray | None = None,
    groups: np.ndarray | None = None,
    tag: str = "",
    max_epochs: int | None = None,
) -> tuple[NetV2, dict]:
    """Train Teacher or Student with CosineAnnealingLR, EMA weights, and validation early stopping."""
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    tc = task.train
    epochs = int(max_epochs if max_epochs is not None else tc.epochs)
    batch = max(tc.batch, 256) if (track == "teacher" and task.input.startswith("ECG")) else tc.batch
    lr = tc.lr * 0.75 if track == "teacher" else tc.lr
    patience = tc.patience + 1

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.02)

    curr_mode = "teacher" if track == "teacher" else "student"
    Xv_np, Mv_np = curriculum_batch(
        task, X[val_idx], M[val_idx], missingness.rng_for("v2_val", task.name, track, tag, seed), mode=curr_mode
    )
    yv = torch.from_numpy(y[val_idx])

    teacher_map: dict[int, int] | None = None
    if teacher_out_train is not None:
        if len(teacher_out_train) != len(train_idx):
            raise ValueError("teacher_out_train must align 1-to-1 with train_idx")
        teacher_map = {int(idx): pos for pos, idx in enumerate(train_idx)}

    ema_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    ema_decay = 0.99
    best_val, best_state, best_epoch, bad = float("inf"), None, 0, 0
    used_ema = False

    def eval_loss(model: NetV2) -> float:
        out_np, _ = predict_v2(model, Xv_np, Mv_np, batch=128 if task.input.startswith("ECG") else 512)
        # Evaluate raw cross-entropy / Gaussian NLL without label smoothing on validation
        return float(per_sample_loss(task.kind, torch.from_numpy(out_np), yv, task.n_out).mean())

    ep = 0
    for ep in range(1, epochs + 1):
        net.train()
        order = epoch_order(train_idx, groups, rng)
        for i in range(0, len(order), batch):
            j = order[i : i + batch]
            if len(j) < 2:
                continue
            Xb_np, Mb_np = curriculum_batch(task, X[j], M[j], rng, mode=curr_mode)
            xb = torch.from_numpy(np.nan_to_num(Xb_np, nan=0.0).astype(np.float32))
            mb = torch.from_numpy(Mb_np.astype(np.float32))
            yb = torch.from_numpy(y[j])
            out, _, _ = net(xb, mb)
            if teacher_map is not None and teacher_out_train is not None:
                t_pos = [teacher_map[int(idx)] for idx in j]
                tb = torch.from_numpy(teacher_out_train[t_pos])
                loss = distill_loss(task.kind, out, tb, yb, task.n_out, alpha=0.5)
            else:
                loss = task_loss_v2(task.kind, out, yb, task.n_out, label_smooth=0.02).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            _update_ema(ema_state, net, ema_decay)
        sched.step()

        v = eval_loss(net)
        if v < best_val - 1e-4:
            best_val, best_state, best_epoch, bad = v, copy.deepcopy(net.state_dict()), ep, 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is None:
        raise RuntimeError(f"{task.name} {track}: validation loss never finite")

    # Compare best checkpoint against EMA shadow weights on validation
    ema_net = copy.deepcopy(net)
    ema_net.load_state_dict(ema_state)
    v_ema = eval_loss(ema_net)
    if v_ema < best_val:
        net.load_state_dict(ema_state)
        best_val = v_ema
        used_ema = True
    else:
        net.load_state_dict(best_state)

    info = {
        "track": track,
        "distilled": teacher_out_train is not None,
        "params": n_params(net),
        "epochs": ep,
        "best_epoch": best_epoch,
        "val_objective": float(best_val),
        "used_ema": used_ema,
        "seconds": round(time.time() - t0, 1),
    }
    return net, info


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _base_cls_score(prob: np.ndarray) -> np.ndarray:
    k = prob.shape[1]
    ent = -(prob * np.log(np.clip(prob, 1e-12, 1.0))).sum(axis=1) / np.log(k)
    return 0.5 * prob.max(axis=1) + 0.5 * (1.0 - ent)


@dataclass(frozen=True)
class CalibrationV2:
    temperature: float
    tau: float
    log_prior: tuple[float, ...]

    def apply_logits(self, logits: np.ndarray) -> np.ndarray:
        z = logits / self.temperature
        if self.tau != 0.0 and len(self.log_prior):
            z = z - self.tau * np.asarray(self.log_prior, dtype=logits.dtype)[None, :]
        return z

    def probs(self, logits: np.ndarray) -> np.ndarray:
        return softmax_np(self.apply_logits(logits))

    def to_dict(self) -> dict:
        return {"temperature": float(self.temperature), "tau": float(self.tau), "log_prior": list(self.log_prior)}


def fit_calibration_v2(logits: np.ndarray, y: np.ndarray, pi_train: np.ndarray) -> CalibrationV2:
    """Fit post-hoc temperature scaling and gated mild prior adjustment on validation subjects."""
    temp = selective.fit_temperature(logits, y)
    pi = np.clip(np.asarray(pi_train, dtype=np.float64), 1e-4, 1.0)
    pi = pi / pi.sum()
    log_pi = tuple(float(v) for v in np.log(pi))
    K = logits.shape[1]

    c0 = CalibrationV2(temp, 0.0, log_pi)
    p0 = c0.probs(logits)
    pred0 = p0.argmax(1)
    acc0 = float((pred0 == y).mean())
    f1_0 = metrics.macro_f1(pred0, y, K)
    aurc0 = metrics.aurc(_base_cls_score(p0), (pred0 != y).astype(float))
    best_obj = acc0 + 0.15 * f1_0
    best = c0

    for tau in (0.15, 0.30):
        cand = CalibrationV2(temp, tau, log_pi)
        p = cand.probs(logits)
        pred = p.argmax(1)
        acc = float((pred == y).mean())
        f1 = metrics.macro_f1(pred, y, K)
        aurc_c = metrics.aurc(_base_cls_score(p), (pred != y).astype(float))
        obj = acc + 0.15 * f1
        if acc >= acc0 - 0.002 and aurc_c <= aurc0 + 0.0005 and obj > best_obj + 1e-4:
            best_obj = obj
            best = cand
    return best
