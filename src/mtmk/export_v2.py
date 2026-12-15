"""Convert the v2 single-window student, including cleaning and selective score, to TFLite."""

from __future__ import annotations

import json
import logging
import time

import numpy as np
import torch

from . import config, data, missingness, runner_v2
from .export import _interpreter as make_interpreter
from .models import n_params
from .paths import EXPORT_V2, RESULTS_V2, ensure

log = logging.getLogger(__name__)


def reference_v2(task, net, meta, X, M):
    pred, score, lstd, _ = runner_v2.predict(task, net, meta, X, M)
    if lstd is None:
        return {"probabilities": pred, "defer_score": score}
    med = np.asarray(meta["scaler"]["median"], np.float32)
    iqr = np.asarray(meta["scaler"]["iqr"], np.float32)
    return {"mean": pred * iqr + med, "std": np.exp(lstd) * iqr, "defer_score": score}


def build_module(task, net, meta):
    import tensorflow as tf

    def constant(tensor):
        return tf.constant(tensor.detach().cpu().numpy())

    def conv_spec(layer, pad=0):
        return (
            constant(layer.weight.permute(2, 1, 0)),
            constant(layer.bias) if layer.bias is not None else 0.0,
            layer.stride[0],
            layer.dilation[0],
            pad,
        )

    def conv(x, spec):
        kernel, bias, stride, dilation, pad = spec
        if pad:
            x = tf.pad(x, [[0, 0], [pad, 0], [0, 0]])
        return tf.nn.conv1d(x, kernel, stride, "VALID", dilations=dilation) + bias

    def dense_spec(layer):
        return constant(layer.weight.T), constant(layer.bias)

    def dense(x, spec):
        return tf.matmul(x, spec[0]) + spec[1]

    conditioner = net.conditioner
    med, iqr, obs_denom = map(constant, (conditioner.med, conditioner.iqr, conditioner.obs_denom))
    output_iqr = tf.constant(meta["scaler"]["iqr"], tf.float32)
    stem = net.stem
    stem_spec = conv_spec(stem.conv, stem.pad)
    mask_spec = (constant(stem.mask_w.permute(2, 1, 0)), 0.0, stem.stride, 1, stem.pad)
    stem_bias = constant(stem.bias.transpose(1, 2))
    blocks = []
    for block in net.blocks:
        blocks.append(
            (
                block.stride,
                block.pool_k,
                block.b2,
                conv_spec(block.in_proj),
                conv_spec(block.branch1.conv, block.branch1.pad),
                conv_spec(block.branch2.conv, block.branch2.pad),
                conv_spec(block.out_proj),
                dense_spec(block.se.fc1),
                dense_spec(block.se.fc2),
                conv_spec(block.skip) if isinstance(block.skip, torch.nn.Conv1d) else None,
            )
        )
    attention = dense_spec(net.attn_proj)
    head1, head2 = dense_spec(net.head[0]), dense_spec(net.head[3])
    persistence = None if net.skip_w24 is None else (constant(net.skip_w24), constant(net.skip_w168))
    steps, channels = task.spec.steps, task.spec.n_channels
    crop = conditioner.crop
    window = conditioner.flat_win
    detrend = conditioner.detrend_win
    calibration = meta["calibration"]
    slots = meta["target_slots"] or list(range(task.n_out))
    coverage_power = meta["deferral"]["lambda_cov"]

    def clean(values, mask):
        v = tf.where(tf.math.is_finite(values), values, 0.0)
        if crop is not None:
            v, mask = v[:, -crop:, :], mask[:, -crop:, :]
        m = tf.cast(mask > 0.5, tf.float32)
        if conditioner.waveform_clean:
            if window < (crop or steps):
                repeats = (tf.abs(v[:, 1:] - v[:, :-1]) <= 1e-6) & (m[:, 1:] > 0.5) & (m[:, :-1] > 0.5)
                k = window - 1
                broken = tf.nn.max_pool1d(1.0 - tf.cast(repeats, tf.float32), k, 1, "VALID")
                starts = tf.pad(tf.cast(broken < 0.5, tf.float32), [[0, 0], [k, k], [0, 0]])
                m = m * (1.0 - tf.nn.max_pool1d(starts, window, 1, "VALID"))
            pad = detrend // 2
            paddings = [[0, 0], [pad, pad], [0, 0]]
            avg = tf.nn.avg_pool1d(tf.pad(v * m, paddings), detrend, 1, "VALID")
            count = tf.nn.avg_pool1d(tf.pad(m, paddings), detrend, 1, "VALID")
            z = tf.clip_by_value((v - avg / tf.maximum(count, 1.0 / detrend)) / iqr, -15.0, 15.0) * m
            return tf.concat([z, tf.abs(z) * m], -1), tf.concat([m, m], -1), z, m
        level = tf.clip_by_value((v - med) / iqr, -12.0, 12.0)
        z = level * m
        baseline = tf.reduce_sum(z, 1, keepdims=True) / tf.maximum(tf.reduce_sum(m, 1, keepdims=True), 1.0)
        pair = m[:, 1:] * m[:, :-1]
        zero = tf.zeros_like(z[:, :1])
        delta = tf.concat([zero, (level[:, 1:] - level[:, :-1]) * pair], axis=1)
        return (
            tf.concat([z, (level - baseline) * m, delta], -1),
            tf.concat([m, m, tf.concat([zero, pair], 1)], -1),
            z,
            m,
        )

    class Exported(tf.Module):
        @tf.function(
            input_signature=[
                tf.TensorSpec([1, steps, channels], tf.float32, name="values"),
                tf.TensorSpec([1, steps, channels], tf.float32, name="mask"),
            ]
        )
        def __call__(self, values, mask):
            u, mu, z, m = clean(values, mask)
            coverage = tf.clip_by_value(tf.reduce_mean(m, [1, 2]) / obs_denom, 1e-4, 1.0)
            frac = conv(mu, mask_spec)
            valid = tf.cast(frac > 1e-6, tf.float32)
            h = tf.nn.relu(conv(u * mu, stem_spec) * (valid / tf.maximum(frac, stem.min_frac)) + stem_bias) * valid
            for stride, pool_k, split, inp, branch1, branch2, outp, se1, se2, skip in blocks:
                if stride > 1:
                    valid = tf.nn.max_pool1d(tf.pad(valid, [[0, 0], [pool_k - 1, 0], [0, 0]]), pool_k, stride, "VALID")
                b = tf.nn.relu(conv(h, inp))
                b = tf.nn.relu(tf.concat([conv(b[:, :, :split], branch1), conv(b[:, :, split:], branch2)], -1))
                b = tf.nn.relu(conv(b, outp))
                pooled = tf.reduce_sum(b * valid, 1) / tf.maximum(tf.reduce_sum(valid, 1), 1.0)
                gate = tf.sigmoid(dense(tf.nn.relu(dense(pooled, se1)), se2))
                h = tf.nn.relu(b * gate[:, None, :] + (h if skip is None else conv(h, skip))) * valid
            mid = tf.reduce_sum(h * valid, 1) / tf.maximum(tf.reduce_sum(valid, 1), 1.0)
            weight = tf.nn.softmax(tf.where(valid > 0.5, dense(h, attention), -1e9), axis=1) * valid
            pooled = tf.concat([h[:, -1], mid, tf.reduce_sum(h * weight, 1)], 1)
            out = dense(tf.nn.relu(dense(pooled, head1)), head2)
            coverage_weight = tf.pow(coverage, coverage_power)
            if task.kind == "cls":
                prob = tf.nn.softmax(
                    out / calibration["temperature"]
                    - calibration["tau"] * tf.constant(calibration["log_prior"], tf.float32)
                )
                p = tf.clip_by_value(prob, 1e-12, 1.0)
                p = p / tf.reduce_sum(p, 1, keepdims=True)
                ent = -tf.reduce_sum(p * tf.math.log(p), 1) / np.log(task.n_out)
                score = (0.5 * tf.reduce_max(p, 1) + 0.5 * (1.0 - ent)) * coverage_weight
                return {"probabilities": prob, "defer_score": score}
            mean, logvar = tf.split(out, 2, axis=1)
            if persistence is not None:
                all_mean = tf.reduce_sum(z, 1) / tf.maximum(tf.reduce_sum(m, 1), 1.0)
                tail_count = tf.reduce_sum(m[:, -24:], 1)
                tail_mean = tf.where(
                    tail_count > 0.5, tf.reduce_sum(z[:, -24:], 1) / tf.maximum(tail_count, 1.0), all_mean
                )
                mean = mean + persistence[0] * tail_mean + persistence[1] * all_mean
            lstd = 0.5 * tf.clip_by_value(logvar, -8.0, 8.0)
            score = tf.exp(-tf.reduce_mean(tf.gather(lstd, slots, axis=1), 1)) * coverage_weight
            return {"mean": mean * output_iqr + med[:, 0], "std": tf.exp(lstd) * output_iqr, "defer_score": score}

    return Exported()


def convert_tflite_v2(task, net, meta):
    import tensorflow as tf

    module = build_module(task, net, meta)
    return tf.lite.TFLiteConverter.from_concrete_functions([module.__call__.get_concrete_function()], module).convert()


def export(task_name, fold=0, seed=0):
    torch.set_num_threads(1)
    td = data.load(task_name)
    task = td.task
    net, meta = runner_v2.load_model(task, fold, seed)
    blob = convert_tflite_v2(task, net, meta)
    interpreter = make_interpreter(blob)
    run = interpreter.get_signature_runner()
    idx = data.fold_index(td, fold).test[:64]
    X, M = td.X[idx].copy(), td.M[idx].copy()
    scenarios = ("full", "chan50", "block", "stale")
    for i, scenario in enumerate(scenarios):
        rows = slice(i, None, len(scenarios))
        X[rows], M[rows] = missingness.apply(
            task, scenario, X[rows], M[rows], td.quanta, missingness.rng_for("export-v2", task_name, scenario)
        )
    # Probe numerical parity at explicit edge cases in addition to the held-out windows.
    values, mask = [X, X[:1]], [M, np.zeros_like(M[:1])]
    if task.input.startswith("ECG"):
        flat, observed = X[:1].copy(), M[:1].copy()
        flat[:, : meta["flat_win"], 0] = 0.0
        observed[:, : meta["flat_win"], 0] = True
        values.append(flat)
        mask.append(observed)
    X, M = np.concatenate(values), np.concatenate(mask).astype(np.float32)
    ref = reference_v2(task, net, meta, X, M)
    maximum = dict.fromkeys(ref, 0.0)
    tolerances = {
        name: {"atol": 2e-6 if task.kind == "cls" else 2e-5, "rtol": 1e-6 if name in ("mean", "std") else 0.0}
        for name in ref
    }
    for i in range(len(X)):
        got = run(values=X[i : i + 1], mask=M[i : i + 1])
        for name in maximum:
            np.testing.assert_allclose(got[name][0], ref[name][i], **tolerances[name], err_msg=f"{name}, window {i}")
            maximum[name] = max(maximum[name], float(np.max(np.abs(got[name][0] - ref[name][i]))))
    elapsed = []
    for i in range(250):
        start = time.perf_counter()
        j = i % len(idx)
        run(values=X[j : j + 1], mask=M[j : j + 1])
        if i >= 50:
            elapsed.append((time.perf_counter() - start) * 1000)
    latency = float(np.median(elapsed))
    if latency >= 10.0:
        raise RuntimeError(f"{task_name} median single-thread TFLite latency is {latency:.3f} ms")
    directory = EXPORT_V2 / task_name
    ensure(directory)
    (directory / "model.tflite").write_bytes(blob)
    contract = {
        "task": task_name,
        "input_name": task.input,
        "kind": task.kind,
        "inputs": {key: [1, task.spec.steps, task.spec.n_channels] for key in ("values", "mask")},
        "slots": list(task.spec.slots),
        "units": {slot: task.units.get(slot, "registry") for slot in task.spec.slots},
        "step_s": task.spec.step_s,
        "fs": task.spec.fs,
        "classes": list(task.classes),
        "outputs": list(ref),
        "missing_values": "Set mask to 0 at missing entries.",
        "local_only": task_name == "E1multi",
        "fold": fold,
        "seed": seed,
        **{key: meta[key] for key in ("scaler", "flat_win", "calibration", "deferral", "sequence", "target_slots")},
    }
    (directory / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    return {
        "bytes": len(blob),
        "params": n_params(net),
        "checked_windows": len(idx),
        "edge_case_checks": len(X) - len(idx),
        "parity_max_abs": maximum,
        "parity_tolerances": tolerances,
        "latency_ms_p50": latency,
        "latency_ms_p95": float(np.percentile(elapsed, 95)),
        "threads": 1,
    }


def export_all(task_names):
    ensure(RESULTS_V2)
    path = RESULTS_V2 / "export.json"
    reports = json.loads(path.read_text()) if path.exists() else {}
    failures = []
    for name in task_names:
        try:
            reports[name] = export(name, seed=config.load(name).protocol.seeds[0])
        except Exception as exc:
            log.exception("MTMK v2 TFLite export failed for %s", name)
            failures.append(RuntimeError(f"{name}: {exc}"))
            continue
        path.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
    if failures:
        raise ExceptionGroup("MTMK v2 TFLite export failures", failures)
    return reports
