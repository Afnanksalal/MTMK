"""Loads configs/schema.json. Channel order and units come from there only."""
import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(ROOT, "data")
PROCESSED = os.path.join(DATA, "processed")
SCHEMA = json.load(open(os.path.join(ROOT, "configs", "schema.json")))
REGISTRY = {c["name"]: c for c in SCHEMA["registry"]}
HEADS = SCHEMA["heads"]
SEED = 1337


def slots(head):
    return HEADS[head]["slots"]


def blank(head, n_steps):
    """All-NaN array [n_steps, n_slots] for a head. Nothing is imputed."""
    return np.full((n_steps, len(slots(head))), np.nan, dtype=np.float32)


def put(arr, head, name, values):
    arr[:, slots(head).index(name)] = values


def in_range(name, v):
    """Set values outside the registry range to NaN (cleaning, not imputation)."""
    lo, hi = REGISTRY[name]["range"]
    v = np.asarray(v, dtype=np.float64).copy()
    v[(v < lo) | (v > hi)] = np.nan
    return v
