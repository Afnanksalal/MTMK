"""Single-window, hard-routed inference with NumPy and LiteRT only."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import paths
from .features import expert_features, group_features

VERSION = 1


def signature(path: Path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:  # pragma: no cover
        import tensorflow as tf

        Interpreter = tf.lite.Interpreter
    return Interpreter(model_path=str(path), num_threads=1).get_signature_runner()


def _observations(values, mask):
    values = np.asarray(values, np.float32)
    observed = np.isfinite(values)
    if mask is not None:
        mask = np.asarray(mask, np.float32)
        if values.shape != mask.shape:
            raise ValueError("values and mask must have identical shapes")
        observed &= mask > 0.5
    return np.where(observed, values, np.float32(0)), observed.astype(np.float32)


class WindowBuffer:
    """Rolling contract window. Push evenly spaced rows, including missing rows for gaps."""

    def __init__(self, contract: dict):
        _, self.steps, self.channels = contract["inputs"]["values"]
        self.slots = tuple(contract["slots"])
        self.step_s = contract["step_s"]
        self.fs = contract["fs"]
        self.values = np.zeros((self.steps, self.channels), np.float32)
        self.mask = np.zeros_like(self.values)
        self.count = 0

    @property
    def ready(self) -> bool:
        return self.count == self.steps

    def push(self, values, mask=None) -> None:
        """Append one row [C] or a chunk [T,C]. Non-finite values are treated as missing."""
        x, m = _observations(values, mask)
        if x.ndim not in (1, 2) or x.shape[-1] != self.channels or not x.size:
            raise ValueError(f"expected rows of {self.channels} channels")
        x, m = np.atleast_2d(x, m)
        n = min(len(x), self.steps)
        for buf, chunk in ((self.values, x), (self.mask, m)):
            buf[:-n] = buf[n:]
            buf[-n:] = chunk[-n:]
        self.count = min(self.count + n, self.steps)

    def window(self) -> tuple[np.ndarray, np.ndarray]:
        """Return [1,T,C] tensors, left-padded with missing rows during warm-up."""
        return self.values[None].copy(), self.mask[None].copy()


class LabelCatalog(dict):
    """Class labels or physical output slots, indexed in model output order."""

    @classmethod
    def from_contracts(cls, contracts: dict) -> LabelCatalog:
        return cls((name, c["classes"] if c["kind"] == "cls" else c["slots"]) for name, c in contracts.items())


@dataclass(frozen=True)
class _Spec:
    tasks: tuple[str, ...]
    inputs: tuple[str, ...]


class DeployRuntime:
    """Load a versioned bundle. Only the selected specialist runs for each prediction."""

    def __init__(self, bundle: str | Path | None = None, *, fold: int = 0, seed: int = 0):
        self.root = Path(bundle) if bundle is not None else paths.DEPLOY / f"f{fold}_s{seed}"
        self.manifest = manifest = json.loads((self.root / "manifest.json").read_text())
        if manifest["version"] != VERSION or manifest["contract_version"] != VERSION:
            raise ValueError("unsupported bundle or contract version")
        self.groups = manifest["group_order"]
        self.contracts = {}
        self.buffers = {}
        self.buffer_keys = {}
        self._runners = {}
        if manifest["routing"] != "hard" or set(manifest["groups"]) != set(self.groups):
            raise ValueError("invalid hard routing layout")
        expected = {"labels.json"}
        for task in manifest["tasks"]:
            expected.update((f"experts/{task}/contract.json", f"experts/{task}/model.tflite"))
        for gate in ["group", *(f"expert_{g}" for g in self.groups)]:
            expected.update((f"gates/{gate}.tflite", f"gates/{gate}.onnx"))
        if not expected.issubset(manifest["sha256"]):
            raise ValueError("missing file hashes")
        for path, digest in manifest["sha256"].items():
            if not (self.root / path).resolve().is_relative_to(self.root.resolve()):
                raise ValueError(f"invalid bundle path: {path}")
            if hashlib.sha256((self.root / path).read_bytes()).hexdigest() != digest:
                raise ValueError(f"hash mismatch for {path}")
        for task in manifest["tasks"]:
            c = json.loads((self.root / f"experts/{task}/contract.json").read_text())
            if c["task"] != task or c["local_only"] or task == "E1multi":
                raise ValueError(f"invalid deployment contract for {task}")
            if any(c[k] != v for k, v in manifest["contracts"][task].items()):
                raise ValueError(f"manifest contract differs for {task}")
            # E4fit and E4 have one router input but different physical units.
            name = c["input_name"]
            primary = manifest["contracts"][name]
            key = name if c["units"] == primary["units"] else task
            self.buffer_keys[task] = key
            self.contracts[task] = c
            if key not in self.buffers:
                self.buffers[key] = WindowBuffer(c)
        self.labels = LabelCatalog.from_contracts(self.contracts)
        if self.labels != json.loads((self.root / "labels.json").read_text()):
            raise ValueError("label catalog differs from contracts")
        self.specs = {}
        for group in self.groups:
            tasks = tuple(manifest["groups"][group])
            names = tuple(dict.fromkeys(self.contracts[t]["input_name"] for t in tasks))
            self.specs[group] = _Spec(tasks, names)

    def _run(self, path: str, **kwargs):
        if path not in self._runners:
            self._runners[path] = signature(self.root / path)
        return self._runners[path](**kwargs)

    def _choose(self, gate, features, names, available):
        logits = self._run(f"gates/{gate}.tflite", features=features)["logits"][0]
        if not any(available):
            raise ValueError(f"no available inputs for {gate}")
        return names[np.argmax(np.where(available, logits, -np.inf))]

    def predict_window(self, windows: dict | None = None, *, task: str | None = None) -> dict:
        """Route buffer key -> (values, mask), [T,C] or [1,T,C]. Default to nonempty buffers.

        Use ``buffer_keys[task]`` for the correct units. E4 and E4fit have distinct keys.
        """
        if windows is None:
            windows = {name: buf.window() for name, buf in self.buffers.items() if buf.count}
        inputs = {}
        for key, pair in windows.items():
            name = self.contracts[key]["input_name"] if key in self.contracts else key
            if name in inputs:
                raise ValueError(f"provide only one unit convention per {name} window")
            if key not in self.buffers:
                raise ValueError(f"unknown input {name!r}")
            x, m = _observations(*pair)
            expected = self.buffers[key].values.shape
            if x.shape == expected:
                x, m = x[None], m[None]
            if x.shape != (1, *expected):
                raise ValueError(f"{name}: expected one {expected} window, got {x.shape}")
            inputs[name] = (x, m)
        if task is None:
            features = group_features(inputs, self.manifest["input_order"])
            available = [any(i in inputs for i in self.specs[g].inputs) for g in self.groups]
            group = self._choose("group", features, self.groups, available)
            spec = self.specs[group]
            available = [self.buffer_keys[t] in windows for t in spec.tasks]
            available_tasks = [t for t, on in zip(spec.tasks, available, strict=True) if on]
            # Hard experts that share one input (state: E2/E2act/E2cap) cannot be told apart by
            # mask features when more than one is available. Sleep E1 vs E1eeg differ by input.
            if len(available_tasks) > 1 and len({self.contracts[t]["input_name"] for t in available_tasks}) == 1:
                raise ValueError(
                    f"group {group!r} specialists {available_tasks} share one input; pass task= to pin the specialist"
                )
            channels = {name: buf.channels for name, buf in self.buffers.items()}
            features = expert_features(spec, inputs, channels=channels)
            task = self._choose(f"expert_{group}", features, spec.tasks, available)
        else:
            if task not in self.contracts or self.buffer_keys[task] not in windows:
                raise ValueError(f"requested task {task!r} unavailable")
            group = next(g for g, spec in self.specs.items() if task in spec.tasks)
        x, m = inputs[self.contracts[task]["input_name"]]
        raw = self._run(f"experts/{task}/model.tflite", values=x, mask=m)
        result = {"group": group, "task": task, "labels": self.labels[task]}
        result.update({name: value[0].tolist() for name, value in raw.items()})
        if "probabilities" in result:
            result["label"] = self.labels[task][np.argmax(result["probabilities"])]
        else:
            result["target_slots"] = self.contracts[task]["target_slots"]
        return result
