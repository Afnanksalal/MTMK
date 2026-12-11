"""Frozen subject-grouped 70/15/15 splits, seed 1337, dataset-stratified.

Each dataset is split on its own so every split holds every dataset. Within a
dataset, subjects are shuffled with the seed; when a label per subject is given
(one dominant label), the shuffle and the cut points are applied per label group.
No subject ever appears in two splits, so no window crosses splits and no guard
band is needed beyond that.
"""
import numpy as np

from .schema import SEED

FRAC = (0.70, 0.15, 0.15)
NAMES = ("train", "val", "test")


def _cuts(n):
    a = int(round(FRAC[0] * n))
    b = int(round((FRAC[0] + FRAC[1]) * n))
    if n >= 3:
        a = max(a, 1)
        b = min(max(b, a + 1), n - 1)
    return a, b


def assign(subjects, labels=None, seed=SEED):
    """subjects: list of ids; labels: optional dict id -> group. Returns dict id -> split name."""
    rng = np.random.RandomState(seed)
    subjects = sorted(set(subjects), key=str)
    groups = {}
    for s in subjects:
        groups.setdefault(None if labels is None else labels[s], []).append(s)
    out = {}
    for g in sorted(groups, key=str):
        ids = groups[g]
        perm = rng.permutation(len(ids))
        ids = [ids[i] for i in perm]
        a, b = _cuts(len(ids))
        for i, s in enumerate(ids):
            out[s] = NAMES[0] if i < a else NAMES[1] if i < b else NAMES[2]
    return out
