"""ECG file adapter: 10 s x 12 leads at 100 Hz in schema lead order from npy / npz / csv files.

Lead order is fixed by ``configs/schema.json``: I, II, III, AVR, AVL, AVF, V1..V6, in mV. The
loader never trusts column position when names are available:

* CSV with a header: columns are matched by lead name (``aVR``, ``Lead II``, ``ECG_V3`` ...).
* No header or an array file: 12 columns are schema order, 8 columns are the independent leads
  (I, II, V1..V6), 1 column is lead I. Anything else needs ``leads=``.
* Limb leads III, AVR, AVL, AVF are derived from I and II when absent (Einthoven / Goldberg),
  exactly where both I and II are measured. Leads that stay unknown are absent (NaN, mask 0).

Signals at another sampling rate are resampled to 100 Hz (polyphase, NaN stretches kept as NaN),
the first 10 s are used (as training did), and values outside the registered mV range become NaN.
A record shorter than 10 s is an error unless ``allow_short`` is set; then the tail is absent.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from ... import schema
from .base import SlotWindowAdapter, Update
from .slots import profile

LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
EIGHT_LEADS = ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")
UNITS_TO_MV = {"mv": 1.0, "uv": 1e-3, "µv": 1e-3, "v": 1e3}


_INDEX_COLUMNS = frozenset({"time", "t", "ts", "timestamp", "sample", "samples", "index", "idx", "unnamed0", ""})


class EcgShapeError(ValueError):
    pass


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _alias_table() -> dict[str, str]:
    out: dict[str, str] = {}
    for i, lead in enumerate(LEADS, start=1):
        k = _key(lead)
        for pre in ("", "lead", "ecg", "ecglead"):
            out[pre + k] = lead
        out[f"lead{i}"] = lead
        out[f"ch{i}"] = lead
    out.update({"di": "I", "dii": "II", "diii": "III", "mlii": "II"})
    return out


_ALIASES = _alias_table()


def canonical_lead(name: str) -> str:
    try:
        return _ALIASES[_key(name)]
    except KeyError:
        raise EcgShapeError(f"unknown ECG lead name {name!r}") from None


def derive_limb_leads(x: dict[str, np.ndarray]) -> list[str]:
    """Fill III, AVR, AVL, AVF from I and II where those are present. Returns the derived names."""
    if "I" not in x or "II" not in x:
        return []
    i, ii = x["I"], x["II"]
    rules = {"III": ii - i, "AVR": -(i + ii) / 2.0, "AVL": i - ii / 2.0, "AVF": ii - i / 2.0}
    made = []
    for lead, v in rules.items():
        if lead not in x:
            x[lead] = v
            made.append(lead)
    return made


def _read_table(path: Path) -> tuple[np.ndarray, list[str] | None]:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path, allow_pickle=False), None
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as d:
            return d[d.files[0]], None
    if suffix in (".csv", ".txt", ".tsv"):
        with path.open(newline="") as fh:
            rows = list(csv.reader(fh, delimiter="\t" if suffix == ".tsv" else ","))
        rows = [r for r in rows if r]
        if not rows:
            raise EcgShapeError(f"{path.name}: empty file")
        header: list[str] | None = None
        try:
            [float(c) for c in rows[0]]
        except ValueError:
            header, rows = [c.strip() for c in rows[0]], rows[1:]
        data = np.array([[float(c) if c.strip() else np.nan for c in r] for r in rows], dtype=np.float64)
        return data, header
    raise EcgShapeError(f"{path.name}: unsupported ECG file type {suffix!r} (npy, npz, csv)")


def _orient(arr: np.ndarray, n_names: int | None) -> np.ndarray:
    """[T, C] from a 2-D array whose lead axis may be first or last."""
    if arr.ndim == 1:
        return arr[:, None]
    if arr.ndim != 2:
        raise EcgShapeError(f"ECG array must be 1-D or 2-D, got shape {arr.shape}")
    r, c = arr.shape
    if n_names is not None:
        if c == n_names:
            return arr
        if r == n_names:
            return arr.T
        raise EcgShapeError(f"shape {arr.shape} has no axis of {n_names} leads")
    if c <= 12 < r:
        return arr
    if r <= 12 < c:
        return arr.T
    raise EcgShapeError(f"cannot tell the lead axis of shape {arr.shape}; pass leads=")


def _resample(x: np.ndarray, fs: float, target: float) -> np.ndarray:
    if fs <= 0:
        raise ValueError("fs must be positive")
    if abs(fs - target) < 1e-9:
        return x
    n = len(x)
    bad = ~np.isfinite(x)
    frac = Fraction(target / fs).limit_denominator(1000)
    y = resample_poly(np.where(bad, 0.0, x), frac.numerator, frac.denominator)
    idx = np.minimum((np.arange(len(y)) / float(frac)).astype(np.int64), n - 1)
    y[bad[idx]] = np.nan
    return y


class EcgFileAdapter(SlotWindowAdapter):
    """Loads one ECG record into the 12-lead (or single-lead) input. Implements ``IngestAdapter``."""

    def __init__(self, input_name: str = "ECG12", *, allow_short: bool = False, derive_limb: bool = True) -> None:
        super().__init__(profile(input_name), anchor="left")
        if self.spec.fs is None:
            raise schema.SchemaError(f"{input_name} is not an ECG input")
        self.allow_short = allow_short
        self.derive_limb = derive_limb
        self.derived: tuple[str, ...] = ()

    @property
    def lead_order(self) -> tuple[str, ...]:
        return self.spec.slots

    def load(
        self,
        path: str | Path,
        *,
        fs: float = 100.0,
        unit: str = "mV",
        leads: Sequence[str] | None = None,
        offset_s: float = 0.0,
    ) -> Update:
        arr, header = _read_table(Path(path))
        if header is not None and leads is None:
            keep = [j for j, h in enumerate(header) if _key(h) not in _INDEX_COLUMNS]
            arr, header = arr[:, keep], [header[j] for j in keep]
        names = list(leads) if leads is not None else header
        return self.load_array(arr, fs=fs, unit=unit, leads=names, offset_s=offset_s)

    def load_array(
        self,
        arr: np.ndarray,
        *,
        fs: float = 100.0,
        unit: str = "mV",
        leads: Sequence[str] | None = None,
        offset_s: float = 0.0,
    ) -> Update:
        spec = self.spec
        scale = UNITS_TO_MV.get(unit.lower())
        if scale is None:
            raise ValueError(f"unit must be one of mV, uV, V; got {unit!r}")
        x = _orient(np.asarray(arr, dtype=np.float64), None if leads is None else len(leads))
        names = self._lead_names(leads, x.shape[1])
        target = float(spec.fs)
        cols = {name: _resample(x[:, j] * scale, fs, target) for j, name in enumerate(names)}
        start = int(round(offset_s * target))
        if start < 0:
            raise ValueError("offset_s must be >= 0")
        n_have = len(next(iter(cols.values()))) - start
        if n_have < spec.steps and not self.allow_short:
            raise EcgShapeError(
                f"record has {max(n_have, 0) / target:.2f} s after offset; need {spec.steps / target:.0f} s"
            )
        cols = {k: v[start : start + spec.steps] for k, v in cols.items()}
        self.derived = tuple(derive_limb_leads(cols)) if self.derive_limb and spec.name == "ECG12" else ()
        self.reset()
        t = np.arange(min(spec.steps, max(n_have, 0))) / target
        for name, v in cols.items():
            slot = self._slot(name)
            if slot is not None:
                self.push_array(slot, t, v[: len(t)])
        return self.update()

    def _slot(self, lead: str) -> str | None:
        if self.spec.name == "ECG1":
            return self.spec.slots[0] if lead == "I" else None
        return lead

    def _lead_names(self, leads: Sequence[str] | None, n_cols: int) -> list[str]:
        if leads is not None:
            names = [canonical_lead(n) for n in leads]
            if len(set(names)) != len(names):
                raise EcgShapeError(f"duplicate leads in {list(leads)}")
            return names
        if n_cols == 12:
            return list(LEADS)
        if n_cols == 8:
            return list(EIGHT_LEADS)
        if n_cols == 1:
            return ["I"]
        raise EcgShapeError(f"{n_cols} columns without lead names; pass leads= (12, 8 or 1 columns are inferred)")
