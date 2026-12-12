"""Dataset adapters.

Each adapter module exposes ``NAME``, ``subjects() -> list[str]`` and
``samples(task, subject) -> list[Sample]``. Samples are already in the task's tensor
contract, with NaN for anything the dataset does not measure.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType

_MODULES = {
    "sleepaccel": "sleepaccel",
    "hmc": "hmc",
    "sleep-edfx-sc": "sleepedf_sc",
    "sleep-edfx-st": "sleepedf_st",
    "wesad": "wesad",
    "wearable-stress": "wearable_stress",
    "ppg-dalia": "dalia",
    "capture24": "capture24",
    "nhanes": "nhanes",
    "ptb-xl": "ptbxl",
    "cinc2017": "cinc2017",
    "dreamt": "dreamt",
    "wearanize": "wearanize",
    "psgwatch": "psgwatch",
    "bidsleep": "bidsleep",
    "stress-predict": "stress_predict",
    "lifesnaps": "lifesnaps",
    # confirmation-only datasets (CCD v2 pre-registration)
    "georgia": "georgia",
    "ecg-arrhythmia": "ecg_arrhythmia",
    "ucddb": "ucddb",
    # real-fault confirmation datasets (CCD v2 real-fault pre-registration)
    "noise-holter": "noise_holter",
    "cinc2011": "cinc2011",
}


def get(name: str) -> ModuleType:
    if name not in _MODULES:
        raise KeyError(f"no adapter for dataset {name!r}")
    return import_module(f"{__name__}.{_MODULES[name]}")


def names() -> list[str]:
    return list(_MODULES)
