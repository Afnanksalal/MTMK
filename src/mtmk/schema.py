"""Channel registry and tensor contracts, loaded from configs/schema.json.

This module is the only place that knows channel order, units, valid ranges and
quantisation steps. Adapters and models look them up here instead of hardcoding.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache, lru_cache

import numpy as np

from .paths import CONFIGS


class SchemaError(ValueError):
    pass


@dataclass(frozen=True)
class Channel:
    name: str
    unit: str
    lo: float
    hi: float
    quantum: float | None
    alt_units: dict


@dataclass(frozen=True)
class InputSpec:
    name: str
    steps: int
    slots: tuple[str, ...]
    step_s: float | None
    fs: float | None

    @property
    def n_channels(self) -> int:
        return len(self.slots)


@lru_cache(maxsize=1)
def _raw() -> dict:
    return json.loads((CONFIGS / "schema.json").read_text())


@cache
def channel(name: str) -> Channel:
    for c in _raw()["registry"]:
        if c["name"] == name:
            lo, hi = c["range"]
            return Channel(name, c["unit"], float(lo), float(hi), c.get("quantum"), c.get("alt_units", {}))
    raise SchemaError(f"unknown channel {name!r}")


@cache
def input_spec(name: str) -> InputSpec:
    raw = _raw()
    if name in raw.get("forbidden_heads", []):
        raise SchemaError(f"head {name!r} is forbidden")
    if name in raw["heads"]:
        h = raw["heads"][name]
        spec = InputSpec(name, h["shape"][0], tuple(h["slots"]), float(h["step_s"]), None)
    elif name in raw["aux_inputs"]:
        h = raw["aux_inputs"][name]
        spec = InputSpec(name, h["shape"][0], tuple(h["slots"]), None, float(h["fs"]))
    else:
        raise SchemaError(f"unknown input {name!r}")
    shape = raw["heads"].get(name, raw["aux_inputs"].get(name))["shape"]
    if shape[1] != len(spec.slots):
        raise SchemaError(f"{name}: shape {shape} does not match {len(spec.slots)} slots")
    return spec


def heads() -> list[str]:
    return list(_raw()["heads"])


def forbidden_heads() -> list[str]:
    return list(_raw().get("forbidden_heads", []))


def channel_for_slot(spec: InputSpec, slot: str) -> Channel:
    """Aux ECG inputs use one registry channel for every lead."""
    raw = _raw()
    if spec.name in raw["aux_inputs"]:
        return channel(raw["aux_inputs"][spec.name]["channel_unit"])
    return channel(slot)


def quantum(spec: InputSpec, slot: str, unit: str | None = None) -> float | None:
    ch = channel_for_slot(spec, slot)
    if unit and unit != ch.unit:
        if unit not in ch.alt_units:
            raise SchemaError(f"{slot}: unit {unit!r} not registered")
        return ch.alt_units[unit].get("quantum")
    return ch.quantum


def valid_range(name: str, unit: str | None = None) -> tuple[float, float]:
    ch = channel(name)
    if unit and unit != ch.unit:
        if unit not in ch.alt_units:
            raise SchemaError(f"{name}: unit {unit!r} not registered")
        lo, hi = ch.alt_units[unit]["range"]
        return float(lo), float(hi)
    return ch.lo, ch.hi


def clip_to_range(name: str, values, unit: str | None = None) -> np.ndarray:
    """Values outside the registered range become NaN. Cleaning, not imputation."""
    lo, hi = valid_range(name, unit)
    v = np.array(values, dtype=np.float64, copy=True)
    v[(v < lo) | (v > hi)] = np.nan
    return v


def blank(spec: InputSpec, n_steps: int | None = None) -> np.ndarray:
    return np.full((spec.steps if n_steps is None else n_steps, spec.n_channels), np.nan, dtype=np.float32)


def acc_divisor(key: str) -> float:
    return float(_raw()["acc_to_g"][key]["divide_by"])


def acc_g_bounds() -> tuple[float, float]:
    lo, hi = _raw()["acc_to_g"]["assert_median_magnitude_g"]
    return float(lo), float(hi)
