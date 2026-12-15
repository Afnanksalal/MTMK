"""Deploy input profiles: which slots a shipped model saw, in which units, with which context.

A profile is the unit policy for one deploy task. ``configs/schema.json`` owns the slot order
and registry units; ``configs/tasks.json`` owns per-task alternate units and context bins.
``TRAINED_SLOTS`` records which slots each shipped model saw observed in training (the
``scaler.observed`` flags in ``artifacts/deploy_v2/<task>/contract.json``). A slot outside that
set was always masked in training, so ingest keeps it absent instead of feeding the model a
value it never saw.

Unit policy for consumer wearables (Health Connect, Fitbit, HealthKit exports):

* trends (hourly, 7 days)  -> ``E4fit``: steps_per_min, fitbit_hours, degC_rel
* state (5-min, 2 h)       -> ``E2``: registry units, activity in g
* sleep (5-min, 10 h)      -> ``E1``: registry units, activity in g

Consumer APIs expose step counts, not raw acceleration, so ``activity`` in g (E1, E2, E2cap)
is reachable only from a raw accelerometer stream; steps feed only ``E4fit``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from ... import config, schema

REGISTRY_UNIT = "registry"

CLOCK_SLOTS = ("tod_sin", "circadian")

_E2_TRAINED = ("rmssd", "rhr", "skin_temp", "activity")

TRAINED_SLOTS: dict[str, tuple[str, ...]] = {
    "E1": ("rhr", "rmssd", "sdnn", "activity", "movement_var", "resp_proxy", "tod_sin"),
    "E1eeg": ("eeg_delta", "eeg_theta", "eeg_alpha", "eeg_sigma", "eeg_beta", "emg_log", "resp_proxy", "tod_sin"),
    "E2": _E2_TRAINED,
    "E2act": _E2_TRAINED,
    "E2cap": ("activity", "circadian"),
    "E4": ("sleep_duration", "circadian", "activity"),
    "E4fit": ("rmssd", "sleep_duration", "skin_temp", "circadian", "activity"),
    "ECG12": ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"),
}
_BASE_TASK = {"E1multi": "E1", "E2multi": "E2"}

DEPLOY_TASKS = tuple(TRAINED_SLOTS)

CONSUMER_TASKS = {"trend": "E4fit", "state": "E2", "sleep": "E1"}
E4FIT_UNITS = {"activity": "steps_per_min", "sleep_duration": "fitbit_hours", "skin_temp": "degC_rel"}

_DEFAULT_TASK_FOR_INPUT = {
    "E1": "E1",
    "E1eeg": "E1eeg",
    "E2": "E2",
    "E4": "E4fit",
    "ECG12": "ECG12",
    "ECG1": "ECG1",
}


@dataclass(frozen=True, eq=False)
class Profile:
    task: str
    input_name: str
    units: dict[str, str]  # slot -> unit key; absent = registry unit
    trained: tuple[str, ...]
    context_bins: int

    @property
    def spec(self) -> schema.InputSpec:
        return schema.input_spec(self.input_name)

    @property
    def step_s(self) -> float:
        s = self.spec
        return s.step_s if s.step_s is not None else 1.0 / float(s.fs)

    @property
    def absent_slots(self) -> tuple[str, ...]:
        return tuple(s for s in self.spec.slots if s not in self.trained)

    def unit(self, slot: str) -> str:
        return self.units.get(slot, REGISTRY_UNIT)

    def range_unit(self, slot: str) -> str | None:
        """Unit key for ``schema.valid_range``/``clip_to_range`` (None = registry unit)."""
        u = self.unit(slot)
        return None if u == REGISTRY_UNIT else u


@cache
def profile(task: str) -> Profile:
    cfg = config.load(task)
    spec = cfg.spec
    trained = TRAINED_SLOTS.get(_BASE_TASK.get(task, task), spec.slots)
    unknown = set(trained) - set(spec.slots)
    if unknown:
        raise schema.SchemaError(f"{task}: trained slots {sorted(unknown)} not in {spec.name}")
    ctx = int(cfg.window.get("context_bins", spec.steps))
    return Profile(task, spec.name, dict(cfg.units), tuple(trained), min(ctx, spec.steps))


def profile_for_input(input_name: str) -> Profile:
    """Default profile for a schema input: E4 -> E4fit (the consumer units), others -> same name."""
    try:
        return profile(_DEFAULT_TASK_FOR_INPUT[input_name])
    except KeyError:
        raise schema.SchemaError(f"no deploy profile for input {input_name!r}") from None


def consumer_profile(kind: str) -> Profile:
    try:
        return profile(CONSUMER_TASKS[kind])
    except KeyError:
        raise ValueError(f"kind must be one of {sorted(CONSUMER_TASKS)}, got {kind!r}") from None


def clock_hours(bins: np.ndarray, step_s: float) -> np.ndarray:
    """Local clock hour of day for bin indices on a local-time grid.

    Training used the hour at the start of the row for hourly rows (LifeSnaps, NHANES) and the
    bin centre for 5-minute rows (Wearanize, CAPTURE-24).
    """
    off = 0.0 if step_s >= 3600 else step_s / 2.0
    return ((np.asarray(bins, dtype=np.float64) * step_s + off) / 3600.0) % 24.0
