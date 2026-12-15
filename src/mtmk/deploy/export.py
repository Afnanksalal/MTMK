"""Build a self-contained bundle from a ship-only MoE checkpoint and V2 exports."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from .. import paths
from ..export_v2 import reference_v2
from ..moe.experts import expert_fold
from ..moe.features import INPUT_ORDER
from ..moe.groups import SHIP_GROUPS, SHIP_TASKS
from ..moe.mixture import MoEPackage
from .runtime import VERSION, LabelCatalog, signature

log = logging.getLogger(__name__)


def _tflite_gate(gate, width):
    import tensorflow as tf

    layers = [layer for layer in gate.modules() if isinstance(layer, nn.Linear)]
    params = [
        (tf.constant(layer.weight.detach().numpy().T), tf.constant(layer.bias.detach().numpy())) for layer in layers
    ]

    class GateModule(tf.Module):
        @tf.function(input_signature=[tf.TensorSpec((1, width), tf.float32, name="features")])
        def __call__(self, features):
            y = features
            for i, (weight, bias) in enumerate(params):
                y = tf.matmul(tf.nn.relu(y) if i else y, weight) + bias
            return {"logits": y}

    module = GateModule()
    fn = module.__call__.get_concrete_function()
    return tf.lite.TFLiteConverter.from_concrete_functions([fn], module).convert()


class _Student(nn.Module):
    """Include the student's conditioner, physical units, calibration and selective score."""

    def __init__(self, expert):
        super().__init__()
        self.net = expert.net
        meta = expert.meta
        self.power = meta["deferral"]["lambda_cov"]
        self.classifier = expert.task.kind == "cls"
        if self.classifier:
            cal = meta["calibration"]
            self.temperature = cal["temperature"]
            self.register_buffer("prior", cal["tau"] * torch.tensor(cal["log_prior"], dtype=torch.float32))
            self.log_classes = math.log(expert.task.n_out)
        else:
            self.register_buffer("iqr", torch.tensor(meta["scaler"]["iqr"], dtype=torch.float32))
            slots = meta["target_slots"] or list(range(expert.task.n_out))
            self.register_buffer("slots", torch.tensor(slots))

    def forward(self, values, mask):
        out, _, coverage = self.net(values, mask)
        weight = coverage.pow(self.power)
        if self.classifier:
            prob = torch.softmax(out / self.temperature - self.prior, dim=1)
            p = prob.clamp(1e-12, 1.0)
            p = p / p.sum(1, keepdim=True)
            entropy = -(p * p.log()).sum(1) / self.log_classes
            return prob, (0.5 * p.amax(1) + 0.5 * (1 - entropy)) * weight
        mean, logvar = out.chunk(2, dim=1)
        lstd = 0.5 * logvar.clamp(-8, 8)
        score = torch.exp(-lstd.index_select(1, self.slots).mean(1)) * weight
        return mean * self.iqr + self.net.conditioner.med[:, 0], lstd.exp() * self.iqr, score


def _onnx(model, path, inputs, outputs):
    import onnxruntime as ort

    args = tuple(torch.from_numpy(x) for x in inputs.values())
    torch.onnx.export(
        model.eval(),
        args,
        str(path),
        input_names=list(inputs),
        output_names=outputs,
        opset_version=18,
        dynamo=False,
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    return lambda **feed: dict(zip(outputs, session.run(outputs, feed), strict=True))


def _check(runner, probes, atol):
    errors = {}
    for feed, ref in probes:
        got = runner(**feed)
        for name, expected in ref.items():
            rtol = 1e-6 if name in ("mean", "std") else 0
            np.testing.assert_allclose(got[name], expected, atol=atol, rtol=rtol, equal_nan=False, err_msg=name)
            if name == "logits":
                np.testing.assert_array_equal(got[name].argmax(1), expected.argmax(1))
            errors[name] = max(errors.get(name, 0.0), float(np.abs(got[name] - expected).max()))
    return errors


def _export_gate(gate, path: Path):
    width = next(gate.parameters()).shape[1]
    lite = path.with_suffix(".tflite")
    lite.write_bytes(_tflite_gate(gate, width))
    probes = []
    for x in (np.zeros((1, width), np.float32), np.random.default_rng(0).random((1, width), dtype=np.float32)):
        probes.append(({"features": x}, {"logits": gate(torch.from_numpy(x)).detach().numpy()}))
    onnx = _onnx(gate, path.with_suffix(".onnx"), probes[0][0], ["logits"])
    return {
        "width": width,
        "atol": 2e-6,
        "tflite": _check(signature(lite), probes, 2e-6),
        "onnx": _check(onnx, probes, 2e-6),
    }


def _export_expert(expert, source: Path, dest: Path):
    c = json.loads((source / "contract.json").read_text())
    name = expert.name
    if c["local_only"] or c["task"] != name or name not in SHIP_TASKS or name == "E1multi":
        raise ValueError(f"{name}: not a ship contract")
    if (c["fold"], c["seed"], expert.method) != (expert.fold, expert.seed, "V2-Distill"):
        raise ValueError(f"{name}: V2 export does not match gate checkpoint fold, seed and method")
    task = expert.task
    spec = task.spec
    expected = {
        "input_name": task.input,
        "inputs": {key: [1, spec.steps, spec.n_channels] for key in ("values", "mask")},
        "slots": list(spec.slots),
        "units": {slot: task.units.get(slot, "registry") for slot in spec.slots},
        "step_s": spec.step_s,
        "fs": spec.fs,
        "kind": task.kind,
        "classes": list(task.classes),
        **{k: expert.meta[k] for k in ("scaler", "calibration", "deferral", "target_slots")},
    }
    for field, value in expected.items():
        if c[field] != value:
            raise ValueError(f"{name}: contract {field} differs from the training configuration")
    dest.mkdir(parents=True)
    for file in ("model.tflite", "contract.json"):
        shutil.copyfile(source / file, dest / file)
    rng = np.random.default_rng(0)
    x = rng.normal(size=c["inputs"]["values"]).astype(np.float32)
    x = x * np.asarray(c["scaler"]["iqr"], np.float32) + np.asarray(c["scaler"]["median"], np.float32)
    probes = []
    for m in (np.ones_like(x), (rng.random(x.shape) > 0.4).astype(np.float32), np.zeros_like(x)):
        ref = reference_v2(expert.task, expert.net, expert.meta, x, m)
        probes.append(({"values": x, "mask": m}, ref))
    atol = 2e-6 if c["kind"] == "cls" else 2e-5
    report = {"atol": atol, "tflite": _check(signature(dest / "model.tflite"), probes, atol)}
    twin = dest / "model.onnx"
    try:
        run = _onnx(_Student(expert), twin, probes[0][0], c["outputs"])
        report["onnx"] = _check(run, probes, atol)
    except Exception as exc:
        twin.unlink(missing_ok=True)
        report["onnx"] = None
        log.warning("%s: optional ONNX twin not shipped: %s", name, exc)
    return c, report


def _write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def _build(package, root, fold, seed):
    (root / "gates").mkdir()
    gates = {"group": package.group_router.gate, **{f"expert_{g}": r.gate for g, r in package.expert_routers.items()}}
    gate_checks = {name: _export_gate(gate, root / "gates" / name) for name, gate in gates.items()}
    contracts, checks = {}, {}
    for task in SHIP_TASKS:
        specialist = package.experts[task]
        contracts[task], checks[task] = _export_expert(specialist, paths.EXPORT_V2 / task, root / "experts" / task)
    _write(root / "labels.json", LabelCatalog.from_contracts(contracts))
    inputs = {c["input_name"] for c in contracts.values()}
    fields = ("input_name", "inputs", "slots", "units", "step_s", "fs", "kind", "outputs", "target_slots")
    manifest = {
        "version": VERSION,
        "contract_version": VERSION,
        "fold": fold,
        "seed": seed,
        "routing": "hard",
        "tasks": SHIP_TASKS,
        "group_order": list(package.specs),
        "groups": {g: s.tasks for g, s in package.specs.items()},
        # Preserve the trained feature width without exposing research-only input names.
        "input_order": [name if name in inputs else None for name in INPUT_ORDER],
        "contracts": {t: {k: c[k] for k in fields} for t, c in contracts.items()},
        "parity": {"gates": gate_checks, "experts": checks, "physical_rtol": 1e-6},
        "sha256": {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*"))
            if p.is_file()
        },
    }
    _write(root / "manifest.json", manifest)


def export_gates(fold: int = 0, seed: int = 0) -> Path:
    """Verify both gate formats and the copied specialists before replacing an existing bundle."""
    key = f"f{fold}_s{seed}"
    checkpoint = paths.ARTIFACTS / "moe" / key / "package.pt"
    cfg = torch.load(checkpoint, map_location="cpu", weights_only=True)["config"]
    if set(cfg["experts"]) != set(SHIP_TASKS):
        raise ValueError("expected the complete ship-only package; run mtmk moe-train without --research")
    package = MoEPackage.load(checkpoint).eval()
    if package.specs != SHIP_GROUPS:
        raise ValueError("gate package does not match ship groups")
    for expert in package.experts.values():
        if expert.fold != expert_fold(expert.task, fold) or expert.seed != seed:
            raise ValueError(f"{expert.name}: checkpoint does not match the requested fold/seed")
    paths.DEPLOY.mkdir(parents=True, exist_ok=True)
    dest = paths.DEPLOY / key
    with TemporaryDirectory(dir=paths.DEPLOY) as stage:
        root = Path(stage) / key
        root.mkdir()
        _build(package, root, fold, seed)
        previous = Path(stage) / "previous"
        if dest.exists():
            dest.rename(previous)
        try:
            root.rename(dest)
        except OSError:
            if previous.exists():
                previous.rename(dest)
            raise
    return dest
