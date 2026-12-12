"""Subject-grouped splits. No subject ever appears in two folds.

``assign_folds`` deals subjects into k folds stratum by stratum (stratum = dataset, plus
the subject's label where the task has one label per subject), after a seeded shuffle,
so every fold holds every dataset in proportion. ``inner_split`` holds out a seeded
fraction of the training subjects per stratum for early stopping, temperature scaling
and the deferral model.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np


def assign_folds(subjects: Sequence[str], strata: Sequence[str], k: int, seed: int) -> dict[str, int]:
    if k < 2:
        raise ValueError("k must be >= 2")
    by: dict[str, list[str]] = defaultdict(list)
    seen: dict[str, str] = {}
    for s, g in zip(subjects, strata, strict=True):
        if s in seen and seen[s] != g:
            raise ValueError(f"subject {s} has two strata")
        if s not in seen:
            seen[s] = g
            by[g].append(s)
    rng = np.random.RandomState(seed)
    out: dict[str, int] = {}
    offset = 0
    for g in sorted(by):
        ids = sorted(by[g])
        ids = [ids[i] for i in rng.permutation(len(ids))]
        for i, s in enumerate(ids):
            out[s] = (i + offset) % k
        offset += len(ids)
    return out


def inner_split(subjects: Sequence[str], strata: Sequence[str], frac: float, seed: int) -> set[str]:
    """Validation subjects drawn from the given training subjects."""
    if not 0 < frac < 1:
        raise ValueError("frac must be in (0, 1)")
    by: dict[str, list[str]] = defaultdict(list)
    for s, g in dict(zip(subjects, strata, strict=True)).items():
        by[g].append(s)
    rng = np.random.RandomState(seed)
    val: set[str] = set()
    for g in sorted(by):
        ids = sorted(by[g])
        n = len(ids)
        m = round(frac * n)
        if n >= 3:
            m = min(max(m, 1), n - 1)
        val.update(ids[i] for i in rng.permutation(n)[:m])
    return val
