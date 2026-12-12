"""TFLite export of the deployable model (mask-aware C plus the CCD deferral model).

The exported graph takes raw ``values`` [1, T, C] (anything where missing) and ``mask``
[1, T, C] (1 = observed), applies the training scaler, the TCN and the deferral model, and
returns class probabilities (or mean and standard deviation in raw units) and a deferral
score (P(correct) for classification, minus the predicted log error for regression).
The graph is a tf.Module built from the PyTorch weights with explicit convolution and
matmul ops; parity is checked on held-out inputs under channel loss, and single-thread
latency (signature runner call, including I/O copies) is measured with the TFLite
interpreter. Output: artifacts/export/<task>/{model.tflite, contract.json}.
"""

from __future__ import annotations

import json
import logging
import time

import numpy as np
import torch

from . import config, data, missingness, selective
from .models import Net, for_task, split_reg
from .paths import EXPORT, MODELS, RESULTS, ensure
from .train import make_input

log = logging.getLogger(__name__)
LATENCY_RUNS = 300
WARMUP = 30


def _load(task_name: str, fold: int, seed: int):
    task = config.load(task_name)
    d = MODELS / task_name / f"f{fold}_s{seed}"
    meta = json.loads((d / "meta.json").read_text())
    net = for_task("C", task)
    net.load_state_dict(torch.load(d / "C.pt", map_location="cpu", weights_only=True))
    return task, net.eval(), meta


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy().astype(np.float32)


def build_module(task: config.TaskConfig, net: Net, meta: dict):
    """tf.Module that reproduces ``net`` (variant C) plus scaling and the deferral model."""
    import tensorflow as tf

    from .models import Block, CausalConv

    T, C = task.spec.steps, task.spec.n_channels
    med = tf.constant(np.array(meta["scaler"]["median"], np.float32))
    iqr = tf.constant(np.array(meta["scaler"]["iqr"], np.float32))
    ops: list[tuple] = []

    def conv_op(mod: CausalConv):
        return (
            "conv",
            tf.constant(np.transpose(_np(mod.conv.weight), (2, 1, 0))),
            tf.constant(_np(mod.conv.bias)),
            mod.pad,
            mod.conv.stride[0],
            mod.conv.dilation[0],
        )

    for mod in net.backbone.net:
        if isinstance(mod, CausalConv):
            ops.append(conv_op(mod))
        elif isinstance(mod, torch.nn.ReLU):
            ops.append(("relu",))
        elif isinstance(mod, Block):
            skip = None
            if isinstance(mod.skip, torch.nn.Conv1d):
                skip = (tf.constant(np.transpose(_np(mod.skip.weight), (2, 1, 0))), tf.constant(_np(mod.skip.bias)))
            ops.append(("block", conv_op(mod.c1), conv_op(mod.c2), skip))
        else:
            raise TypeError(f"unexpected layer {type(mod)}")
    h1w, h1b = tf.constant(_np(net.head[0].weight).T), tf.constant(_np(net.head[0].bias))
    h2w, h2b = tf.constant(_np(net.head[2].weight).T), tf.constant(_np(net.head[2].bias))
    dm = meta["deferral"]
    mu = tf.constant(np.array(dm["mean"], np.float32))
    sd = tf.constant(np.array(dm["scale"], np.float32))
    coef = tf.constant(np.array(dm["coef"], np.float32))
    b0 = tf.constant(np.float32(dm["intercept"]))
    crop, kind, n_out = net.crop, task.kind, task.n_out
    slots = tf.constant(np.array(meta["target_slots"], np.int32))

    def conv(x, op):
        _, w, b, pad, stride, dil = op
        x = tf.pad(x, [[0, 0], [pad, 0], [0, 0]])
        return tf.nn.conv1d(x, w, stride=stride, padding="VALID", dilations=dil) + b

    class Exported(tf.Module):
        @tf.function(
            input_signature=[
                tf.TensorSpec([1, T, C], tf.float32, name="values"),
                tf.TensorSpec([1, T, C], tf.float32, name="mask"),
            ]
        )
        def __call__(self, values, mask):
            v_in, m_in = (values[:, -crop:, :], mask[:, -crop:, :]) if crop else (values, mask)
            z = tf.where(m_in > 0.5, (v_in - med) / iqr, tf.zeros_like(v_in))
            h = tf.concat([z, m_in], axis=-1)
            for op in ops:
                if op[0] == "conv":
                    h = conv(h, op)
                elif op[0] == "relu":
                    h = tf.nn.relu(h)
                else:
                    _, c1, c2, skip = op
                    a = tf.nn.relu(conv(tf.nn.relu(conv(h, c1)), c2))
                    s = h if skip is None else tf.nn.conv1d(h, skip[0], stride=1, padding="VALID") + skip[1]
                    h = tf.nn.relu(a + s)
            feat = tf.concat([h[:, -1, :], tf.reduce_mean(h, axis=1)], axis=1)
            out = tf.matmul(tf.nn.relu(tf.matmul(feat, h1w) + h1b), h2w) + h2b
            frac = tf.reduce_mean(mask, axis=1)  # deferral features use the full window, as in training
            anyc = tf.reduce_mean(tf.cast(tf.reduce_max(mask, axis=1) > 0.5, tf.float32), axis=1, keepdims=True)
            if kind == "cls":
                prob = tf.nn.softmax(out, axis=-1)
                top = tf.math.top_k(prob, k=2).values
                ent = -tf.reduce_sum(prob * tf.math.log(prob + 1e-12), axis=1, keepdims=True) / np.log(n_out)
                f = tf.concat([top[:, :1], top[:, :1] - top[:, 1:2], ent, frac, anyc], axis=1)
                lin = tf.reduce_sum(((f - mu) / sd) * coef, axis=1) + b0
                return {"probabilities": prob, "defer_score": tf.sigmoid(lin)}
            mean, logvar = out[:, :n_out], tf.clip_by_value(out[:, n_out:], -8.0, 8.0)
            lstd = 0.5 * logvar
            f = tf.concat([tf.reduce_mean(tf.gather(lstd, slots, axis=1), axis=1, keepdims=True), frac, anyc], axis=1)
            lin = tf.reduce_sum(((f - mu) / sd) * coef, axis=1) + b0
            return {"mean": mean * iqr + med, "std": tf.exp(lstd) * iqr, "defer_score": -lin}

    return Exported()


def _reference(task, net, meta, X, M):
    med = np.array(meta["scaler"]["median"], np.float32)
    iqr = np.array(meta["scaler"]["iqr"], np.float32)
    Z = (X - med) / iqr
    x = make_input(Z, M, np.zeros(task.spec.n_channels, np.float32))
    with torch.no_grad():
        out, _ = net(torch.from_numpy(x), torch.from_numpy(M.astype(np.float32)))
    out = out.numpy()
    d = meta["deferral"]
    dm = selective.DeferralModel(
        d["kind"], np.array(d["mean"]), np.array(d["scale"]), np.array(d["coef"]), d["intercept"], d["fallback"]
    )
    cov = selective.coverage_features(M)
    if task.kind == "cls":
        p = selective.softmax(out)
        return {"probabilities": p, "defer_score": dm.score(np.column_stack([selective.output_features_cls(p), cov]))}
    mean, logvar = split_reg(torch.from_numpy(out), task.n_out)
    lstd = 0.5 * logvar.numpy()
    slots = meta["target_slots"]
    feats = np.column_stack([lstd[:, slots].mean(1), cov])
    return {"mean": mean.numpy() * iqr + med, "std": np.exp(lstd) * iqr, "defer_score": dm.score(feats)}


def _interpreter(blob: bytes):
    """LiteRT interpreter (the successor of tf.lite.Interpreter), falling back to TF."""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:  # pragma: no cover
        import tensorflow as tf

        Interpreter = tf.lite.Interpreter
    return Interpreter(model_content=blob, num_threads=1)


def export(task_name: str, fold: int = 0, seed: int = 0, n_check: int = 64) -> dict:
    import tensorflow as tf

    task, net, meta = _load(task_name, fold, seed)
    module = build_module(task, net, meta)
    fn = module.__call__.get_concrete_function()
    blob = tf.lite.TFLiteConverter.from_concrete_functions([fn], module).convert()
    out_dir = EXPORT / task_name
    ensure(out_dir)
    (out_dir / "model.tflite").write_bytes(blob)

    td = data.load(task_name)
    idx = data.fold_index(td, fold).test[:n_check]
    X, M = missingness.apply(
        task,
        "chan50" if "chan50" in task.scenarios else "block",
        td.X[idx],
        td.M[idx],
        td.quanta,
        missingness.rng_for("export", task_name),
    )
    ref = _reference(task, net, meta, X, M)
    interp = _interpreter(blob)
    runner = interp.get_signature_runner()
    names = list(ref)
    worst = dict.fromkeys(names, 0.0)
    for i in range(len(idx)):
        got = runner(values=np.nan_to_num(X[i : i + 1]).astype(np.float32), mask=M[i : i + 1].astype(np.float32))
        for name in names:
            worst[name] = max(
                worst[name], float(np.max(np.abs(np.asarray(got[name]).ravel() - np.asarray(ref[name][i]).ravel())))
            )
    v1 = np.nan_to_num(X[:1]).astype(np.float32)
    m1 = M[:1].astype(np.float32)
    times = []
    for k in range(WARMUP + LATENCY_RUNS):
        t0 = time.perf_counter()
        runner(values=v1, mask=m1)
        if k >= WARMUP:
            times.append((time.perf_counter() - t0) * 1000)
    spec = task.spec
    contract = {
        "task": task_name,
        "description": task.description,
        "input_name": task.input,
        "inputs": {"values": [1, spec.steps, spec.n_channels], "mask": [1, spec.steps, spec.n_channels]},
        "slots": list(spec.slots),
        "units": {s: task.units.get(s, "registry") for s in spec.slots},
        "step_s": spec.step_s,
        "fs": spec.fs,
        "classes": list(task.classes),
        "kind": task.kind,
        "scaler": meta["scaler"],
        "temperature": meta["temperature"],
        "deferral": meta["deferral"],
        "trained_on": {"fold": fold, "seed": seed, "n_train": meta["n_train"]},
        "outputs": names,
        "missing_values": "set mask = 0; the value is ignored",
    }
    (out_dir / "contract.json").write_text(json.dumps(contract, indent=1))
    rep = {
        "task": task_name,
        "bytes": len(blob),
        "parity_max_abs": worst,
        "checked_windows": int(len(idx)),
        "latency_ms_p50": float(np.median(times)),
        "latency_ms_p95": float(np.percentile(times, 95)),
        "threads": 1,
    }
    log.info("export %s: %s", task_name, rep)
    return rep


def export_all(task_names: list[str]) -> dict:
    """Export the given tasks and merge their reports into results/export.json."""
    ensure(RESULTS)
    path = RESULTS / "export.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for t in task_names:
        res[t] = export(t)
    ordered = {t: res[t] for t in config.task_names() if t in res}
    path.write_text(json.dumps(ordered, indent=1))
    return ordered
