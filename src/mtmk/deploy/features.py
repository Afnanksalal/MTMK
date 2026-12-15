"""Float32 NumPy counterpart of moe.features. The runtime supplies the saved input layout."""

from __future__ import annotations

import numpy as np


def coverage_summary(M: np.ndarray) -> np.ndarray:
    """Map [batch, steps, channels] to total, step, channel and last-quarter coverage."""
    m = (np.asarray(M, np.float32) > 0.5).astype(np.float32)
    tail = m[:, -max(1, m.shape[1] // 4) :]
    return np.stack((m.mean((1, 2)), m.max(2).mean(1), m.max(1).mean(1), tail.mean((1, 2))), axis=1)


def _features(inputs, names, channels=None):
    if not inputs:
        raise ValueError("no inputs given")
    batch = len(next(iter(inputs.values()))[1])
    parts = []
    for name in names:
        if name in inputs:
            mask = np.asarray(inputs[name][1], np.float32)
            parts.append(coverage_summary(mask))
            if channels is not None:
                parts.append((mask > 0.5).mean(1, dtype=np.float32))
        else:
            width = 4 if channels is None else 4 + channels[name]
            parts.append(np.zeros((batch, width), np.float32))
    flags = np.asarray([name in inputs for name in names], np.float32)
    parts.append(np.broadcast_to(flags, (batch, len(names))))
    return np.concatenate(parts, axis=1)


def group_features(inputs: dict, input_order=None) -> np.ndarray:
    if input_order is None:
        from ..moe.features import INPUT_ORDER

        input_order = INPUT_ORDER
    return _features(inputs, input_order)


def expert_features(spec, inputs: dict, task: str | None = None, *, channels=None) -> np.ndarray:
    if channels is None:
        from ..schema import input_spec

        channels = {name: input_spec(name).n_channels for name in spec.inputs}
    features = _features(inputs, spec.inputs, channels)
    request = np.zeros((len(features), len(spec.tasks)), np.float32)
    if task is not None:
        request[:, spec.tasks.index(task)] = 1
    return np.concatenate((features, request), axis=1)
