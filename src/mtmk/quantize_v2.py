"""Post-training int8 quantization of exported V2-Distill students.

PTQ only: load the frozen distilled checkpoint, rebuild the same TF graph used by
``export_v2``, calibrate on training windows (mixed missingness), and compare
float32 vs int8 TFLite on the held-out fold. QAT is intentionally out of scope
until PTQ shows a large accuracy drop.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator

import numpy as np
import torch

from . import config, data, missingness, runner_v2
from .export import _interpreter as make_interpreter
from .export_v2 import build_module
from .paths import EXPORT_V2, RESULTS_V2, ensure

log = logging.getLogger(__name__)

CAL_SCENARIOS = ("full", "chan50", "block", "stale")
N_CAL = 256
N_LATENCY = 200
WARMUP = 40

# Fold-0 bake-off: int8 PTQ held (OK) or only drifted softly. All other tasks stay float32 (D39).
PTQ_KEEP = ("E2", "E2cap", "E3", "E4")


def _concrete(task, net, meta):
    module = build_module(task, net, meta)
    return module, module.__call__.get_concrete_function()


def _calibration_batch(td, task, fold: int, n: int = N_CAL) -> tuple[np.ndarray, np.ndarray]:
    idx = data.fold_index(td, fold).train[:n]
    X, M = td.X[idx].copy(), td.M[idx].copy()
    rng = missingness.rng_for("ptq-cal", task.name, fold)
    for i, scenario in enumerate(CAL_SCENARIOS):
        if scenario not in task.scenarios and scenario != "full":
            continue
        sl = slice(i, None, len(CAL_SCENARIOS))
        X[sl], M[sl] = missingness.apply(task, scenario, X[sl], M[sl], td.quanta, rng)
    return X.astype(np.float32), M.astype(np.float32)


def convert_float(module, fn) -> bytes:
    import tensorflow as tf

    return tf.lite.TFLiteConverter.from_concrete_functions([fn], module).convert()


def convert_int8_ptq(module, fn, values: np.ndarray, mask: np.ndarray) -> tuple[bytes, str]:
    """Full-integer weights/activations where possible; float32 I/O for fair scoring."""
    import tensorflow as tf

    def representative() -> Iterator[dict[str, np.ndarray]]:
        for i in range(len(values)):
            yield {"values": values[i : i + 1], "mask": mask[i : i + 1]}

    converter = tf.lite.TFLiteConverter.from_concrete_functions([fn], module)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.float32
    converter.inference_output_type = tf.float32
    try:
        return converter.convert(), "int8_ops_float_io"
    except Exception as exc:
        log.warning("strict int8 ops failed (%s); falling back to calibrated DEFAULT", exc)
        converter = tf.lite.TFLiteConverter.from_concrete_functions([fn], module)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative
        return converter.convert(), "default_opt_calibrated"


def _pred_key(task) -> str:
    return "probabilities" if task.kind == "cls" else "mean"


def _run_windows(blob: bytes, X: np.ndarray, M: np.ndarray, key: str) -> np.ndarray:
    run = make_interpreter(blob).get_signature_runner()
    outs = [run(values=X[i : i + 1], mask=M[i : i + 1])[key][0] for i in range(len(X))]
    return np.stack(outs)


def _latency_ms(blob: bytes, X: np.ndarray, M: np.ndarray) -> dict[str, float]:
    run = make_interpreter(blob).get_signature_runner()
    n = min(len(X), 64)
    times = []
    for i in range(N_LATENCY):
        j = i % n
        start = time.perf_counter()
        run(values=X[j : j + 1], mask=M[j : j + 1])
        if i >= WARMUP:
            times.append((time.perf_counter() - start) * 1000)
    return {"latency_ms_p50": float(np.median(times)), "latency_ms_p95": float(np.percentile(times, 95))}


def _metrics(task, pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    if task.kind == "cls":
        labels = pred.argmax(1)
        return {
            "acc": float((labels == y).mean()),
            "n": int(len(y)),
        }
    # regression: MAE over finite targets (same units as TFLite mean output)
    err = np.abs(pred - y)
    if err.ndim > 1:
        valid = np.isfinite(y)
        mae = float(err[valid].mean()) if valid.any() else float("nan")
    else:
        mae = float(err.mean())
    return {"mae": mae, "n": int(len(y))}


def evaluate_task(task_name: str, fold: int = 0, seed: int | None = None) -> dict:
    """Compare float32 vs int8 PTQ TFLite for one V2-Distill checkpoint."""
    torch.set_num_threads(1)
    task_cfg = config.load(task_name)
    seed = int(task_cfg.protocol.seeds[0] if seed is None else seed)
    td = data.load(task_name)
    task = td.task
    net, meta = runner_v2.load_model(task, fold, seed, method="V2-Distill")
    module, fn = _concrete(task, net, meta)

    Xcal, Mcal = _calibration_batch(td, task, fold)
    blob_f = convert_float(module, fn)
    blob_q, mode = convert_int8_ptq(module, fn, Xcal, Mcal)

    test_idx = data.fold_index(td, fold).test
    X = td.X[test_idx].astype(np.float32)
    M = td.M[test_idx].astype(np.float32)
    y = td.y[test_idx]
    key = _pred_key(task)

    pred_f = _run_windows(blob_f, X, M, key)
    pred_q = _run_windows(blob_q, X, M, key)
    metrics_f = _metrics(task, pred_f, y)
    metrics_q = _metrics(task, pred_q, y)

    if task.kind == "cls":
        agree = float((pred_f.argmax(1) == pred_q.argmax(1)).mean())
        primary = "acc"
        delta = metrics_q["acc"] - metrics_f["acc"]
    else:
        agree = float(np.corrcoef(pred_f.ravel(), pred_q.ravel())[0, 1]) if pred_f.size > 1 else 1.0
        primary = "mae"
        delta = metrics_q["mae"] - metrics_f["mae"]

    out_dir = EXPORT_V2 / task_name
    ensure(out_dir)
    (out_dir / "model_int8_ptq.tflite").write_bytes(blob_q)

    report = {
        "task": task_name,
        "method": "V2-Distill",
        "fold": fold,
        "seed": seed,
        "quant_mode": mode,
        "bytes_float32": len(blob_f),
        "bytes_int8": len(blob_q),
        "size_ratio": len(blob_q) / len(blob_f),
        "float32": {**metrics_f, **_latency_ms(blob_f, X, M)},
        "int8_ptq": {**metrics_q, **_latency_ms(blob_q, X, M)},
        "delta_primary": delta,
        "primary_metric": primary,
        "pred_agreement": agree,
        "max_abs_pred": float(np.max(np.abs(pred_f - pred_q))),
        "cal_windows": len(Xcal),
        "test_windows": len(test_idx),
    }
    log.info(
        "%s PTQ %s: float %s=%.4f int8 %s=%.4f delta=%+.4f size=%.0f%%",
        task_name,
        mode,
        primary,
        metrics_f[primary],
        primary,
        metrics_q[primary],
        delta,
        100 * report["size_ratio"],
    )
    return report


def evaluate_tasks(task_names: list[str], fold: int = 0) -> dict[str, dict]:
    ensure(RESULTS_V2)
    path = RESULTS_V2 / "ptq_int8.json"
    reports = json.loads(path.read_text()) if path.exists() else {}
    for name in task_names:
        reports[name] = evaluate_task(name, fold=fold)
        path.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
    return reports
