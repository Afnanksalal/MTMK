"""PTB-XL 1.0.3 (Wagner et al. 2020) -> ECG12, normal vs abnormal, official split.

Signals: the 100 Hz release, 12 leads, 10 s, in mV. Label from the superdiagnostic
classes of every diagnostic SCP statement (scp_statements.csv, diagnostic == 1): records
whose only superclass is NORM are normal (0); any MI, STTC, CD or HYP makes the record
abnormal (1); records without a diagnostic superclass are excluded. Split: strat_fold
1-8 train, 9 validation, 10 test, as recommended by the dataset authors. Folds are
patient-disjoint; this is asserted.
"""

from __future__ import annotations

import ast
import warnings
from functools import lru_cache

import numpy as np
import pandas as pd
import wfdb

from .. import schema
from ..config import TaskConfig
from ..paths import DATA
from ..windows import Sample

NAME = "ptb-xl"
ABNORMAL = {"MI", "STTC", "CD", "HYP"}


def root():
    return DATA / "ptb-xl"


@lru_cache(maxsize=1)
def database() -> pd.DataFrame:
    db = pd.read_csv(root() / "ptbxl_database.csv", index_col="ecg_id")
    scp = pd.read_csv(root() / "scp_statements.csv", index_col=0)
    diag = scp[scp.diagnostic == 1].diagnostic_class.to_dict()

    def superclasses(codes: str) -> set[str]:
        return {diag[c] for c in ast.literal_eval(codes) if c in diag and isinstance(diag[c], str)}

    db["super"] = db.scp_codes.map(superclasses)
    db = db[db["super"].map(len) > 0].copy()
    db["label"] = db["super"].map(lambda s: int(bool(s & ABNORMAL)))
    db["patient"] = db.patient_id.astype(int).astype(str)
    folds = db.groupby("patient").strat_fold.nunique()
    if (folds > 1).any():
        raise ValueError("PTB-XL strat_fold is not patient-disjoint")
    return db


def subjects() -> list[str]:
    return sorted(database().patient.unique(), key=int)


@lru_cache(maxsize=1)
def _by_patient() -> dict[str, pd.DataFrame]:
    return {k: g for k, g in database().groupby("patient")}


def split_of(subject: str) -> str:
    f = int(_by_patient()[subject].strat_fold.iloc[0])
    return "test" if f == 10 else "val" if f == 9 else "train"


def samples(task: TaskConfig, subject: str) -> list[Sample]:
    spec = task.spec
    out = []
    for ecg_id, row in _by_patient()[subject].iterrows():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            sig, meta = wfdb.rdsamp(str(root() / row.filename_lr))
        names = [n.upper() for n in meta["sig_name"]]
        x = sig[:, [names.index(s) for s in spec.slots]].astype(np.float32)
        if x.shape[0] != spec.steps:
            raise ValueError(f"ptb-xl {ecg_id}: {x.shape[0]} samples, expected {spec.steps}")
        x = schema.clip_to_range("ecg", x).astype(np.float32)
        out.append(Sample(x, np.int64(row.label), 0.0, record=str(ecg_id)))
    return out
