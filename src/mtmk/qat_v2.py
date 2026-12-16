"""Quantization-aware fine-tuning of frozen V2-Distill students, then int8 TFLite PTQ.

Flow: load V2-Distill → PyTorch QAT (qnnpack fake-quant) → short fine-tune → strip to
float weights → calibrated int8 TFLite (same path as ``quantize_v2``). Compare held-out
accuracy to float32 and plain PTQ. Aimed at tasks where PTQ alone collapses (E1, ECG12).
"""

from __future__ import annotations

import copy
import json
import logging
import time
import warnings

import numpy as np
import torch
import torch.nn as nn

from . import config, data, missingness, runner_v2, train_v2
from .export_v2 import build_module
from .paths import EXPORT_V2, MODELS_V2, RESULTS_V2, ensure
from .quantize_v2 import (
    _calibration_batch,
    _latency_ms,
    _metrics,
    _pred_key,
    _run_windows,
    convert_float,
    convert_int8_ptq,
)
from .train import epoch_order

log = logging.getLogger(__name__)

QAT_EPOCHS = 12
QAT_LR_MULT = 0.1
QAT_PATIENCE = 4


class _QATWrap(nn.Module):
    """QuantStub on values only; mask stays float 0/1 for the conditioner."""

    def __init__(self, net: nn.Module):
        super().__init__()
        from torch.ao.quantization import DeQuantStub, QuantStub

        self.net = net
        self.quant = QuantStub()
        self.dequant = DeQuantStub()

    def forward(self, values: torch.Tensor, mask: torch.Tensor):
        values = self.quant(values)
        out, feat, frac = self.net(values, mask)
        return self.dequant(out), feat, frac


def _prepare_qat(net: nn.Module) -> nn.Module:
    from torch.ao.quantization import get_default_qat_qconfig, prepare_qat

    wrapped = _QATWrap(copy.deepcopy(net))
    wrapped.qconfig = get_default_qat_qconfig("qnnpack")
    wrapped.train()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        return prepare_qat(wrapped, inplace=False)


def _strip_to_float(prepared: nn.Module, template: nn.Module) -> nn.Module:
    """Copy QAT-adapted float parameters into a clean NetV2 (drop FakeQuantize extras)."""
    out = copy.deepcopy(template)
    src = prepared.net.state_dict()
    dst = out.state_dict()
    loaded = 0
    for key, tensor in src.items():
        if key in dst and dst[key].shape == tensor.shape and dst[key].dtype == tensor.dtype:
            dst[key].copy_(tensor.detach())
            loaded += 1
    out.load_state_dict(dst)
    if loaded < len(dst) // 2:
        raise RuntimeError(f"QAT strip loaded only {loaded}/{len(dst)} tensors")
    return out.eval()


def fine_tune_qat(
    task,
    net: nn.Module,
    X: np.ndarray,
    M: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    seed: int,
    groups: np.ndarray | None = None,
    max_epochs: int = QAT_EPOCHS,
    lr_mult: float = QAT_LR_MULT,
) -> tuple[nn.Module, dict]:
    """Fake-quant fine-tune; returns a clean float NetV2 with QAT-adapted weights."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed + 17)
    prepared = _prepare_qat(net)
    tc = task.train
    lr = tc.lr * lr_mult
    batch = tc.batch
    opt = torch.optim.AdamW(prepared.parameters(), lr=lr, weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, max_epochs), eta_min=lr * 0.02)

    Xv, Mv = train_v2.curriculum_batch(
        task, X[val_idx], M[val_idx], missingness.rng_for("qat_val", task.name, seed), mode="student"
    )
    yv = torch.from_numpy(y[val_idx])

    def val_loss(model: nn.Module) -> float:
        model.eval()
        outs = []
        with torch.no_grad():
            step = 128 if task.input.startswith("ECG") else 512
            for i in range(0, len(Xv), step):
                xb = torch.from_numpy(np.nan_to_num(Xv[i : i + step], nan=0.0).astype(np.float32))
                mb = torch.from_numpy(Mv[i : i + step].astype(np.float32))
                o, _, _ = model(xb, mb)
                outs.append(o.cpu())
        raw = torch.cat(outs, 0)
        from .models import per_sample_loss

        return float(per_sample_loss(task.kind, raw, yv, task.n_out).mean())

    best_val, best_state, best_epoch, bad = float("inf"), None, 0, 0
    t0 = time.time()
    ep = 0
    for ep in range(1, max_epochs + 1):
        prepared.train()
        order = epoch_order(train_idx, groups, rng)
        for i in range(0, len(order), batch):
            j = order[i : i + batch]
            if len(j) < 2:
                continue
            Xb, Mb = train_v2.curriculum_batch(task, X[j], M[j], rng, mode="student")
            xb = torch.from_numpy(np.nan_to_num(Xb, nan=0.0).astype(np.float32))
            mb = torch.from_numpy(Mb.astype(np.float32))
            yb = torch.from_numpy(y[j])
            out, _, _ = prepared(xb, mb)
            loss = train_v2.task_loss_v2(task.kind, out, yb, task.n_out, label_smooth=0.02).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prepared.parameters(), 2.0)
            opt.step()
        sched.step()
        v = val_loss(prepared)
        log.info("%s QAT epoch %d val_loss=%.5f", task.name, ep, v)
        if v < best_val - 1e-4:
            best_val, best_state, best_epoch, bad = v, copy.deepcopy(prepared.state_dict()), ep, 0
        else:
            bad += 1
            if bad >= QAT_PATIENCE:
                break
    if best_state is None:
        raise RuntimeError(f"{task.name}: QAT never produced a finite validation loss")
    prepared.load_state_dict(best_state)
    adapted = _strip_to_float(prepared, net)
    info = {
        "epochs": ep,
        "best_epoch": best_epoch,
        "val_objective": float(best_val),
        "lr": lr,
        "seconds": round(time.time() - t0, 1),
    }
    return adapted, info


def evaluate_qat(task_name: str, fold: int = 0, seed: int | None = None) -> dict:
    """QAT fine-tune V2-Distill, export int8, score against float32 on the held-out fold."""
    torch.set_num_threads(1)
    task_cfg = config.load(task_name)
    seed = int(task_cfg.protocol.seeds[0] if seed is None else seed)
    td = data.load(task_name)
    task = td.task
    fold_idx = data.fold_index(td, fold)
    net0, meta = runner_v2.load_model(task, fold, seed, method="V2-Distill")

    adapted, train_info = fine_tune_qat(
        task,
        net0,
        td.X,
        td.M,
        td.y,
        fold_idx.train,
        fold_idx.val,
        seed,
        groups=td.record if task.aggregate == "record" else None,
    )

    # Persist QAT float weights for reuse
    qat_dir = MODELS_V2 / task_name / f"f{fold}_s{seed}"
    ensure(qat_dir)
    torch.save(adapted.state_dict(), qat_dir / "V2-Distill-QAT.pt")

    module = build_module(task, adapted, meta)
    fn = module.__call__.get_concrete_function()
    Xcal, Mcal = _calibration_batch(td, task, fold, n=512)
    blob_f = convert_float(module, fn)
    blob_q, mode = convert_int8_ptq(module, fn, Xcal, Mcal)

    test_idx = fold_idx.test
    X = td.X[test_idx].astype(np.float32)
    M = td.M[test_idx].astype(np.float32)
    y = td.y[test_idx]
    key = _pred_key(task)
    pred_f = _run_windows(blob_f, X, M, key)
    pred_q = _run_windows(blob_q, X, M, key)
    metrics_f = _metrics(task, pred_f, y)
    metrics_q = _metrics(task, pred_q, y)
    primary = "acc" if task.kind == "cls" else "mae"
    delta = metrics_q[primary] - metrics_f[primary]

    out_dir = EXPORT_V2 / task_name
    ensure(out_dir)
    (out_dir / "model_int8_qat.tflite").write_bytes(blob_q)

    ptq = None
    ptq_path = RESULTS_V2 / "ptq_int8.json"
    if ptq_path.exists():
        ptq = json.loads(ptq_path.read_text()).get(task_name)

    report = {
        "task": task_name,
        "method": "V2-Distill-QAT",
        "fold": fold,
        "seed": seed,
        "train": train_info,
        "quant_mode": mode,
        "bytes_float32": len(blob_f),
        "bytes_int8": len(blob_q),
        "size_ratio": len(blob_q) / len(blob_f),
        "float32_after_qat": {**metrics_f, **_latency_ms(blob_f, X, M)},
        "int8_qat": {**metrics_q, **_latency_ms(blob_q, X, M)},
        "delta_primary": delta,
        "primary_metric": primary,
        "pred_agreement": float((pred_f.argmax(1) == pred_q.argmax(1)).mean())
        if task.kind == "cls"
        else float(np.corrcoef(pred_f.ravel(), pred_q.ravel())[0, 1]),
        "max_abs_pred": float(np.max(np.abs(pred_f - pred_q))),
        "ptq_baseline": {
            "float32_acc": ptq["float32"].get("acc") if ptq else None,
            "int8_acc": ptq["int8_ptq"].get("acc") if ptq else None,
            "delta_primary": ptq.get("delta_primary") if ptq else None,
        }
        if ptq and primary == "acc"
        else ptq,
        "test_windows": len(test_idx),
    }
    log.info(
        "%s QAT-int8 %s=%.4f (float-after-QAT %.4f, Δ=%+.4f); plain PTQ Δ was %s",
        task_name,
        primary,
        metrics_q[primary],
        metrics_f[primary],
        delta,
        ptq.get("delta_primary") if ptq else "n/a",
    )
    return report


def evaluate_tasks(task_names: list[str], fold: int = 0) -> dict[str, dict]:
    ensure(RESULTS_V2)
    path = RESULTS_V2 / "qat_int8.json"
    reports = json.loads(path.read_text()) if path.exists() else {}
    for name in task_names:
        reports[name] = evaluate_qat(name, fold=fold)
        path.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
    return reports
