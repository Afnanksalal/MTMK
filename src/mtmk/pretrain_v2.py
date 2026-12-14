"""Leakage-safe, open-licence cross-cohort self-supervised pretraining for MTMK v2.

Pretraining optimizes masked channel/span Huber reconstruction plus stop-gradient cross-mask
cosine representation invariance. A temporary ``RobustScaler`` is fitted on the pretraining
corpus so auxiliary slots absent from the target task do not saturate; only the encoder
weights (excluding ``SignalConditioner`` scaler buffers and the output head) transfer to
supervised training.
"""

from __future__ import annotations

import copy
import fcntl
import logging
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config, data, missingness
from .models_v2 import NetV2, for_task_v2
from .paths import MODELS_V2, PROCESSED, ensure
from .scaling import RobustScaler

log = logging.getLogger(__name__)


def assert_corpus_clean(task_name: str, subjects: np.ndarray, datasets: np.ndarray, heldout_subjects: set[str]) -> None:
    """Enforce zero held-out subject leakage and strict DREAMT licence isolation (D28, D34)."""
    overlap = set(map(str, subjects)) & set(map(str, heldout_subjects))
    if overlap:
        raise AssertionError(f"{task_name}: subject overlap in pretrain corpus ({len(overlap)} subjects)")
    if task_name != "E1multi" and "dreamt" in set(map(str, datasets)):
        raise AssertionError(f"{task_name}: dreamt rows forbidden outside E1multi (D28, D34)")


def _keep_exact_k(M: np.ndarray, k_vec: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    av = M.any(axis=1)
    score = np.where(av, rng.rand(*av.shape), -1.0)
    order = np.argsort(-score, axis=1)
    rank = np.empty_like(order)
    rank[np.arange(len(M))[:, None], order] = np.arange(M.shape[2])[None, :]
    keep = av & (rank < k_vec[:, None])
    return M & keep[:, None, :]


def corrupt_mask(
    M: np.ndarray, rng: np.random.RandomState, chan_keep_min: int = 1, span_frac: float = 0.30
) -> tuple[np.ndarray, np.ndarray]:
    """Drop a random subset of available channels (down to ``chan_keep_min``) plus a contiguous
    span on kept channels. Returns ``(M_corrupt, M_target)`` with ``M_target = M & ~M_corrupt``."""
    av = M.any(axis=1)
    n_av = av.sum(axis=1)
    hi = np.maximum(chan_keep_min, np.floor(0.65 * n_av).astype(int))
    lo = np.minimum(chan_keep_min, np.maximum(n_av, 1))
    k_vec = np.array([rng.randint(a, b + 1) if b >= a else a for a, b in zip(lo, hi, strict=True)])
    mc = _keep_exact_k(M, k_vec, rng)
    mc = missingness.block(mc, span_frac, rng)
    # Guarantee at least one observed entry remains whenever input had any observation
    empty = ~mc.any(axis=(1, 2)) & M.any(axis=(1, 2))
    if empty.any():
        mc[empty] = _keep_exact_k(M[empty], np.ones(int(empty.sum()), dtype=int), rng)
    return mc, (M & ~mc)


# Open-licence auxiliary pools: (source_task_npz, allowed_datasets)
AUX_POOLS: dict[str, tuple[tuple[str, frozenset[str]], ...]] = {
    "E1": (("E1multi", frozenset({"wearanize"})), ("E2cap", frozenset({"capture24"}))),
    "E1multi": (("E2cap", frozenset({"capture24"})),),
    "E2": (
        ("E2act", frozenset({"ppg-dalia"})),
        ("E1multi", frozenset({"wearanize", "sleepaccel", "hmc"})),
        ("E2cap", frozenset({"capture24"})),
    ),
    "E2multi": (
        ("E2act", frozenset({"ppg-dalia"})),
        ("E1multi", frozenset({"wearanize", "sleepaccel", "hmc"})),
        ("E2cap", frozenset({"capture24"})),
    ),
    "E2act": (
        ("E2multi", frozenset({"wesad", "wearable-stress", "stress-predict"})),
        ("E1multi", frozenset({"wearanize", "sleepaccel", "hmc"})),
    ),
    "E2cap": (("E1multi", frozenset({"wearanize", "sleepaccel", "hmc"})),),
}


def _map_auxiliary(
    target_task: config.TaskConfig,
    src_task_name: str,
    allowed_datasets: frozenset[str],
    heldout_subjects: set[str],
    max_aux: int = 8000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    path = PROCESSED / f"{src_task_name}.npz"
    if not path.exists():
        return None
    if "dreamt" in allowed_datasets:
        raise AssertionError("dreamt may never enter an auxiliary pretraining pool")
    src_task = config.load(src_task_name)
    ctx_tgt = int(target_task.window.get("context_bins", target_task.spec.steps))
    ctx_src = int(src_task.window.get("context_bins", src_task.spec.steps))
    if ctx_src < ctx_tgt:
        return None

    shared_slots: list[tuple[int, int]] = []
    for j_tgt, slot in enumerate(target_task.spec.slots):
        if slot in src_task.spec.slots:
            u_tgt = target_task.units.get(slot, "registry")
            u_src = src_task.units.get(slot, "registry")
            if u_tgt == u_src:
                shared_slots.append((j_tgt, src_task.spec.slots.index(slot)))
    if not shared_slots:
        return None

    d = np.load(path, allow_pickle=False)
    ds = d["dataset"].astype(str)
    subj = d["subject"].astype(str)
    role = d["role"].astype(str)
    keep = np.isin(ds, list(allowed_datasets)) & (role != "external") & ~np.isin(subj, list(heldout_subjects))
    idx = np.flatnonzero(keep)
    if not len(idx):
        return None
    if len(idx) > max_aux:
        rng = missingness.rng_for("pretrain_aux", target_task.name, src_task_name)
        idx = np.sort(rng.choice(idx, size=max_aux, replace=False))

    X_src = d["X"][idx, -ctx_tgt:, :]
    X_out = np.full((len(idx), target_task.spec.steps, target_task.spec.n_channels), np.nan, dtype=np.float32)
    for j_tgt, j_src in shared_slots:
        X_out[:, -ctx_tgt:, j_tgt] = X_src[:, :, j_src]
    valid_rows = np.isfinite(X_out).any(axis=(1, 2))
    return X_out[valid_rows], subj[idx][valid_rows], ds[idx][valid_rows]


def _ecg1_from_ptbxl(target_task: config.TaskConfig, max_aux: int = 8000):
    path = PROCESSED / "ECG12.npz"
    if not path.exists():
        return None
    d = np.load(path, allow_pickle=False)
    role = d["role"].astype(str)
    idx = np.flatnonzero(role == "train")
    if not len(idx):
        return None
    rng = missingness.rng_for("pretrain_ecg1_ptbxl")
    if len(idx) > max_aux // 2:
        idx = np.sort(rng.choice(idx, size=max_aux // 2, replace=False))
    steps = target_task.spec.steps
    leads = d["X"][idx, :steps, :2].astype(np.float32, copy=False)
    X_aux = np.concatenate([leads[..., :1], leads[..., 1:2]], axis=0)
    selected = d["subject"][idx].astype(str)
    subj = np.tile(selected, 2)
    ds = np.full(len(X_aux), "ptb-xl", dtype=object)
    return X_aux, subj, ds


def build_pretrain_corpus(
    task_name: str, td: data.TaskData, train_idx: np.ndarray, heldout_subjects: set[str]
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Assemble leakage-free self-supervised pretraining windows for ``(task_name, fold)``."""
    xs = [td.X[train_idx]]
    subjs = [td.subject[train_idx].astype(str)]
    dsets = [td.dataset[train_idx].astype(str)]
    aux_counts: dict[str, int] = {}

    for src_name, allowed in AUX_POOLS.get(task_name, ()):
        res = _map_auxiliary(td.task, src_name, allowed, heldout_subjects)
        if res is not None and len(res[0]):
            xs.append(res[0])
            subjs.append(res[1])
            dsets.append(res[2])
            aux_counts[src_name] = int(len(res[0]))

    if task_name == "ECG1":
        res = _ecg1_from_ptbxl(td.task)
        if res is not None and len(res[0]):
            xs.append(res[0])
            subjs.append(res[1])
            dsets.append(res[2])
            aux_counts["ECG12_train_leads"] = int(len(res[0]))

    X_all = np.concatenate(xs, axis=0) if len(xs) > 1 else xs[0]
    S_all = np.concatenate(subjs, axis=0)
    D_all = np.concatenate(dsets, axis=0)
    assert_corpus_clean(task_name, S_all, D_all, heldout_subjects)
    M_all = np.isfinite(X_all)
    meta = {"n_train_own": int(len(train_idx)), "n_total": int(len(X_all)), "aux": aux_counts}
    return X_all, M_all, meta


class _PretrainHeads(nn.Module):
    def __init__(self, final_h: int, feat_dim: int, n_channels: int):
        super().__init__()
        self.recon = nn.Conv1d(final_h, n_channels, kernel_size=1)
        self.proj = nn.Sequential(nn.Linear(feat_dim, final_h), nn.ReLU(), nn.Linear(final_h, feat_dim))


def pretrain_backbone(
    net: NetV2,
    X_pre: np.ndarray,
    M_pre: np.ndarray,
    epochs: int = 8,
    batch: int = 128,
    lr: float = 2e-3,
    seed: int = 0,
    max_samples: int = 12_000,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Self-supervised masked reconstruction + cross-mask representation invariance.
    Uses a corpus-specific ``RobustScaler`` so unobserved target-task slots do not clip."""
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    scaler_pre = RobustScaler.fit(X_pre)
    work = copy.deepcopy(net)
    work.conditioner.set_scaler(scaler_pre.median, scaler_pre.iqr, scaler_pre.observed)
    heads = _PretrainHeads(work.final_h, work.feat_dim, work.n_channels)

    params = [p for p in work.parameters() if p.requires_grad] + list(heads.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    n = len(X_pre)
    epoch_losses: list[float] = []
    crop = work.crop

    for _ in range(epochs):
        work.train()
        heads.train()
        if n > max_samples:
            order = rng.choice(n, size=max_samples, replace=False)
        else:
            order = rng.permutation(n)
        tot_loss, steps = 0.0, 0
        for i in range(0, len(order), batch):
            j = order[i : i + batch]
            if len(j) < 2:
                continue
            xb_np = X_pre[j]
            mb_np = M_pre[j]
            mc_np, _ = corrupt_mask(mb_np, rng)

            xb = torch.from_numpy(np.nan_to_num(xb_np, nan=0.0).astype(np.float32))
            mb = torch.from_numpy(mb_np.astype(np.float32))
            m_corr = torch.from_numpy(mc_np.astype(np.float32))

            with torch.no_grad():
                work.eval()
                _, _, feat_clean, z_true, mc_true, _ = work.encode(xb, mb)
            work.train()

            h_seq, _, feat_corr, _, mc_in, _ = work.encode(xb, m_corr)
            t_len = z_true.shape[1]
            h_up = (
                F.interpolate(h_seq, size=t_len, mode="linear", align_corners=False)
                if h_seq.shape[-1] != t_len
                else h_seq
            )
            z_pred = heads.recon(h_up).transpose(1, 2)  # [B, T_c, C]

            # Reconstruct positions that were clean-observed in full view but dropped in corrupted view
            target_mask = (mc_true > 0.5) & (mc_in < 0.5)
            if not target_mask.any():
                target_mask = mc_true > 0.5
            huber = F.smooth_l1_loss(z_pred, z_true, reduction="none")
            denom = torch.clamp(target_mask.to(huber.dtype).sum(), min=1.0)
            loss_rec = (huber * target_mask.to(huber.dtype)).sum() / denom

            p_corr = F.normalize(heads.proj(feat_corr), dim=-1)
            p_clean = F.normalize(feat_clean.detach(), dim=-1)
            loss_cos = (1.0 - (p_corr * p_clean).sum(dim=-1)).mean()

            loss = loss_rec + 0.5 * loss_cos
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            tot_loss += float(loss.detach())
            steps += 1
        sched.step()
        epoch_losses.append(tot_loss / max(1, steps))

    info = {
        "epochs": epochs,
        "corpus_size": int(n),
        "crop": crop,
        "loss_start": round(epoch_losses[0], 5) if epoch_losses else 0.0,
        "loss_end": round(epoch_losses[-1], 5) if epoch_losses else 0.0,
        "seconds": round(time.time() - t0, 1),
    }
    return work.backbone_state_dict(), info


def load_or_pretrain_fold(
    task_name: str,
    fold: int,
    td: data.TaskData,
    train_idx: np.ndarray,
    heldout_subjects: set[str],
    flat_win: int,
    epochs: int | None = None,
) -> dict:
    """File-locked fold cache so multi-seed workers pretrain Teacher & Student once per fold."""
    out_dir = MODELS_V2 / task_name
    ensure(out_dir)
    stem = f"pretrain_f{fold}" if epochs is None else f"pretrain_f{fold}_p{epochs}"
    cache_path = out_dir / f"{stem}.pt"
    lock_path = cache_path.with_suffix(".lock")

    with open(lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if cache_path.exists():
            return torch.load(cache_path, map_location="cpu", weights_only=True)

        X_pre, M_pre, corpus_meta = build_pretrain_corpus(task_name, td, train_idx, heldout_subjects)
        c = td.task.spec.n_channels
        dummy_med = np.zeros(c, dtype=np.float32)
        dummy_iqr = np.ones(c, dtype=np.float32)
        ecg = td.task.input.startswith("ECG")
        ep_edge = epochs if epochs is not None else (5 if ecg else 8)
        ep_teach = epochs if epochs is not None else (4 if ecg else 6)
        bs = 256 if (ecg or td.task.train.batch >= 256) else 128
        cap = 8_000 if ecg else 12_000

        edge_net = for_task_v2("edge", td.task, dummy_med, dummy_iqr, flat_win=flat_win)
        edge_state, edge_info = pretrain_backbone(
            edge_net, X_pre, M_pre, epochs=ep_edge, batch=bs, lr=2.5e-3, seed=100 + fold, max_samples=cap
        )
        teach_net = for_task_v2("teacher", td.task, dummy_med, dummy_iqr, flat_win=flat_win)
        teach_state, teach_info = pretrain_backbone(
            teach_net, X_pre, M_pre, epochs=ep_teach, batch=bs, lr=1.5e-3, seed=200 + fold, max_samples=cap
        )
        payload = {
            "edge": edge_state,
            "teacher": teach_state,
            "corpus": corpus_meta,
            "edge_info": edge_info,
            "teacher_info": teach_info,
        }
        tmp = cache_path.with_suffix(".tmp.pt")
        torch.save(payload, tmp)
        tmp.rename(cache_path)
        log.info("pretrained %s f%d: corpus=%s edge=%s teacher=%s", task_name, fold, corpus_meta, edge_info, teach_info)
        return payload
