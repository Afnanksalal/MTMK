"""Load a built task and produce leakage-safe index sets for each fold."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import config, schema, splits
from .paths import PROCESSED


@dataclass(frozen=True)
class TaskData:
    task: config.TaskConfig
    X: np.ndarray  # raw values, NaN = missing
    M: np.ndarray  # observed mask
    y: np.ndarray
    subject: np.ndarray
    dataset: np.ndarray
    record: np.ndarray
    role: np.ndarray
    fold: np.ndarray
    quanta: np.ndarray  # per channel quantisation step in raw units (NaN = none)
    start: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.start is None:
            object.__setattr__(self, "start", np.arange(len(self.y), dtype=np.float64))

    @property
    def n(self) -> int:
        return len(self.y)


@dataclass(frozen=True)
class FoldIndex:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    external: np.ndarray


@lru_cache(maxsize=2)
def load(task_name: str) -> TaskData:
    task = config.load(task_name)
    path = PROCESSED / f"{task_name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `mtmk build {task_name}` first")
    d = np.load(path, allow_pickle=False)
    X = d["X"]
    spec = task.spec
    if X.shape[1:] != (spec.steps, spec.n_channels):
        raise ValueError(f"{task_name}: X shape {X.shape} does not match contract {spec.steps}x{spec.n_channels}")
    q = np.array([np.nan if (v := schema.quantum(spec, s, task.units.get(s))) is None else v for s in spec.slots])
    st = d["start"].astype(np.float64) if "start" in d.files else np.arange(len(X), dtype=np.float64)
    return TaskData(
        task, X, np.isfinite(X), d["y"], d["subject"], d["dataset"], d["record"], d["role"], d["fold"], q, st
    )


def folds(td: TaskData) -> list[int]:
    return list(range(td.task.protocol.folds)) if td.task.protocol.kind == "cv" else [0]


def fold_index(td: TaskData, fold: int) -> FoldIndex:
    p = td.task.protocol
    external = np.flatnonzero(td.role == "external")
    if p.kind == "holdout":
        return FoldIndex(
            np.flatnonzero(td.role == "train"),
            np.flatnonzero(td.role == "val"),
            np.flatnonzero(td.role == "test"),
            external,
        )
    cv = td.role == "cv"
    test = np.flatnonzero(cv & (td.fold == fold))
    pool = np.flatnonzero(cv & (td.fold != fold))
    subj = td.subject[pool]
    uniq, first = np.unique(subj, return_index=True)
    strata = td.dataset[pool][first]
    val_subj = splits.inner_split(list(uniq), list(strata), p.inner_val_frac, p.split_seed + 1000 + fold)
    is_val = np.isin(subj, list(val_subj))
    idx = FoldIndex(pool[~is_val], pool[is_val], test, external)
    for a, b in ((idx.train, idx.val), (idx.train, idx.test), (idx.val, idx.test)):
        if np.intersect1d(td.subject[a], td.subject[b]).size:
            raise AssertionError("subject overlap between splits")
    return idx


@dataclass(frozen=True)
class ConfirmData:
    X: np.ndarray
    M: np.ndarray
    subject: np.ndarray
    record: np.ndarray


def load_confirmation(task_name: str, dataset: str) -> ConfirmData:
    """Inputs of an untouched confirmation set. Labels are deliberately not loaded."""
    d = np.load(PROCESSED / f"confirm_{task_name}_{dataset}.npz", allow_pickle=False)
    X = d["X"]
    spec = config.load(task_name).spec
    if X.shape[1:] != (spec.steps, spec.n_channels):
        raise ValueError(f"confirmation {task_name}/{dataset}: shape {X.shape} breaks the contract")
    return ConfirmData(X, np.isfinite(X), d["subject"], d["record"])


def load_confirmation_labels(task_name: str, dataset: str) -> np.ndarray:
    return np.load(PROCESSED / f"confirm_{task_name}_{dataset}.labels.npz", allow_pickle=False)["y"]
