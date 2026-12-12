"""Training loop shared by every variant: AdamW, gradient clipping, early stopping on the
validation objective under a fixed draw of the training missingness scenarios."""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import missingness
from .config import TaskConfig
from .models import MAX_PARAMS, Net, for_task, n_params, per_sample_loss, selective_loss

log = logging.getLogger(__name__)


def make_input(Z: np.ndarray, M: np.ndarray, fill: np.ndarray) -> np.ndarray:
    """Scaled values where observed, the variant's fill value where not."""
    return np.where(M, np.nan_to_num(Z, nan=0.0), fill[None, None, :]).astype(np.float32)


def fill_values(variant: str, median: np.ndarray, iqr: np.ndarray) -> np.ndarray:
    if variant == "A":
        return (-median / iqr).astype(np.float32)  # raw zero in scaled units
    return np.zeros_like(median, dtype=np.float32)  # B: median; C/CCD: 0 plus mask


@dataclass
class FitInfo:
    variant: str
    params: int
    epochs: int
    best_epoch: int
    val_objective: float
    seconds: float


def _objective(net: Net, task: TaskConfig, out, sel, y) -> torch.Tensor:
    loss = per_sample_loss(task.kind, out, y, task.n_out)
    if net.variant == "CCD":
        return selective_loss(loss, sel, task.train.ccd_target_coverage)
    return loss.mean()


def predict(
    net: Net, x: np.ndarray, m: np.ndarray, batch: int = 1024, dropout: bool = False
) -> tuple[np.ndarray, np.ndarray | None]:
    """Forward pass in batches. ``dropout=True`` keeps dropout active (MC dropout); the
    network has no batch-norm, so this changes nothing else."""
    net.train(dropout)
    outs, sels = [], []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            o, s = net(torch.from_numpy(x[i : i + batch]), torch.from_numpy(m[i : i + batch].astype(np.float32)))
            outs.append(o.numpy())
            if s is not None:
                sels.append(s.numpy())
    return np.concatenate(outs), (np.concatenate(sels) if sels else None)


def epoch_order(train_idx: np.ndarray, groups: np.ndarray | None, rng: np.random.RandomState) -> np.ndarray:
    """A shuffled epoch. With ``groups`` (record-level tasks) each group contributes one
    randomly chosen sample per epoch, so long records do not dominate (crop augmentation)."""
    if groups is None:
        return train_idx[rng.permutation(len(train_idx))]
    g = groups[train_idx]
    order = rng.permutation(len(train_idx))
    _, first = np.unique(g[order], return_index=True)
    pick = train_idx[order[first]]
    return pick[rng.permutation(len(pick))]


def fit(
    task: TaskConfig,
    variant: str,
    Z: np.ndarray,
    M: np.ndarray,
    y: np.ndarray,
    fill: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    seed: int,
    tag: str = "",
    groups: np.ndarray | None = None,
) -> tuple[Net, FitInfo]:
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    net = for_task(variant, task)
    p = n_params(net)
    if p >= MAX_PARAMS:
        raise ValueError(f"{task.name} {variant}: {p} parameters >= {MAX_PARAMS}")
    tc = task.train
    opt = torch.optim.AdamW(net.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    Mv = missingness.mixed(task, M[val_idx], missingness.rng_for(task.name, tag, "val", seed))
    xv = torch.from_numpy(make_input(Z[val_idx], Mv, fill))
    mv = torch.from_numpy(Mv.astype(np.float32))
    yv = torch.from_numpy(y[val_idx])
    best, best_state, best_epoch, bad = float("inf"), None, 0, 0
    epoch = 0
    for epoch in range(1, tc.epochs + 1):
        net.train()
        order = epoch_order(train_idx, groups, rng)
        for i in range(0, len(order), tc.batch):
            j = order[i : i + tc.batch]
            if len(j) < 2:
                continue
            Mb = missingness.mixed(task, M[j], rng)
            out, sel = net(torch.from_numpy(make_input(Z[j], Mb, fill)), torch.from_numpy(Mb.astype(np.float32)))
            loss = _objective(net, task, out, sel, torch.from_numpy(y[j]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            vals = []
            for i in range(0, len(xv), 1024):
                o, s = net(xv[i : i + 1024], mv[i : i + 1024])
                vals.append((o, s))
            out = torch.cat([v[0] for v in vals])
            sel = torch.cat([v[1] for v in vals]) if vals[0][1] is not None else None
            v = float(_objective(net, task, out, sel, yv))
        if v < best - 1e-4:
            best, best_state, best_epoch, bad = v, copy.deepcopy(net.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= tc.patience:
                break
    if best_state is None:
        raise RuntimeError(f"{task.name} {variant}: validation objective never finite")
    net.load_state_dict(best_state)
    info = FitInfo(variant, p, epoch, best_epoch, best, round(time.time() - t0, 1))
    log.debug("%s %s %s", task.name, tag, info)
    return net, info
