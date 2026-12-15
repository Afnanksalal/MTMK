"""Ingest contract: samples keyed by registry slot name in, partial [T, C] updates with masks out.

``SlotWindowAdapter`` is the shared engine. It stores raw timestamped samples, and on
``update()`` bins them onto the input's step grid (right-aligned window of ``spec.steps`` rows),
cleans out-of-range values to NaN (``schema.clip_to_range``, no imputation) and returns an
``Update``. Missing is NaN with mask 0 everywhere. Rows before the task's context bins stay
absent, so the NaN layout matches training (decision D14).

Time: timestamps are epoch seconds. Bins are aligned to local time when ``tz_offset_s`` is set
(hour bins fall on clock hours), to UTC otherwise. ``tod_sin`` and ``circadian`` are derived
from the local clock and stay absent without ``tz_offset_s``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import ClassVar, NamedTuple, Protocol, runtime_checkable

import numpy as np

from ... import schema
from .slots import CLOCK_SLOTS, Profile, clock_hours

_EPS = 1e-6  # keeps float division from landing a hair below a bin edge


class SlotSample(NamedTuple):
    slot: str  # registry slot name from configs/schema.json
    t: float  # epoch seconds
    value: float  # already in the profile's unit for that slot


@dataclass(frozen=True, eq=False)
class Update:
    """A [T, C] block in schema slot order. ``mask`` is True where ``values`` holds a measurement."""

    input_name: str
    slots: tuple[str, ...]
    values: np.ndarray  # float32, NaN where mask is False
    mask: np.ndarray  # bool
    end_s: float | None = None  # epoch seconds at the end of the last row (None: no clock)
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.values.ndim != 2 or self.values.shape != self.mask.shape:
            raise ValueError(f"values {self.values.shape} and mask {self.mask.shape} must be the same [T, C]")
        if self.values.shape[1] != len(self.slots):
            raise ValueError(f"{self.values.shape[1]} columns for {len(self.slots)} slots")
        if self.mask.dtype != np.bool_ or np.any(self.mask & ~np.isfinite(self.values)):
            raise ValueError("mask must be bool and True only where values is finite")
        if np.any(~self.mask & np.isfinite(self.values)):
            raise ValueError("values must be NaN where mask is False")

    @classmethod
    def from_values(cls, input_name: str, slots, values, *, end_s=None, notes=()) -> Update:
        v = np.array(values, dtype=np.float32, copy=True)
        v[~np.isfinite(v)] = np.nan
        return cls(input_name, tuple(slots), v, np.isfinite(v), end_s, tuple(notes))

    @property
    def shape(self) -> tuple[int, int]:
        return self.values.shape  # type: ignore[return-value]

    @property
    def observed_slots(self) -> tuple[str, ...]:
        return tuple(s for s, any_ in zip(self.slots, self.mask.any(axis=0)) if any_)

    @property
    def absent_slots(self) -> tuple[str, ...]:
        return tuple(s for s in self.slots if s not in self.observed_slots)

    def merged(self, other: Update) -> Update:
        """``other`` wins wherever its mask is set; everything else keeps ``self``."""
        if (other.input_name, other.slots, other.shape) != (self.input_name, self.slots, self.shape):
            raise ValueError("cannot merge updates of different inputs")
        v = np.where(other.mask, other.values, self.values).astype(np.float32)
        end = other.end_s if other.end_s is not None else self.end_s
        return Update(self.input_name, self.slots, v, self.mask | other.mask, end, self.notes + other.notes)

    def without(self, slots: Iterable[str]) -> Update:
        """Copy with the named slots forced absent (simulated sensor loss)."""
        drop = [self.slots.index(s) for s in slots]
        v = self.values.copy()
        v[:, drop] = np.nan
        return Update(self.input_name, self.slots, v, np.isfinite(v), self.end_s, self.notes)

    def tensors(self) -> tuple[np.ndarray, np.ndarray]:
        """(values, mask) as float32 [1, T, C] with missing values zeroed, as the deploy contracts expect."""
        v = np.where(self.mask, self.values, 0.0).astype(np.float32)[None]
        return v, self.mask.astype(np.float32)[None]


@runtime_checkable
class IngestAdapter(Protocol):
    input_name: str
    spec: schema.InputSpec

    def push(self, samples: Iterable[SlotSample]) -> int:
        """Accept samples keyed by registry slot; returns how many were kept."""
        ...

    def update(self) -> Update:
        """The current [T, C] window with masks. Slots with no data are absent."""
        ...

    def reset(self) -> None: ...


class SlotWindowAdapter:
    """Streaming slot binner implementing ``IngestAdapter``."""

    #: slot -> aggregator over the samples of one bin (default mean)
    AGG: ClassVar[dict[str, str]] = {"movement_var": "var"}
    MIN_COUNT: ClassVar[dict[str, int]] = {"movement_var": 2}

    def __init__(
        self,
        profile: Profile,
        *,
        tz_offset_s: float | None = None,
        allow_untrained: bool = False,
        min_count: Mapping[str, int] | None = None,
        min_rate_coverage: float = 0.5,
        anchor: str = "right",
    ) -> None:
        if anchor not in ("right", "left"):
            raise ValueError("anchor must be 'right' or 'left'")
        self.profile = profile
        self.spec = profile.spec
        self.input_name = self.spec.name
        self.step_s = profile.step_s
        self.tz_offset_s = tz_offset_s
        self.allow_untrained = allow_untrained
        self.min_rate_coverage = min_rate_coverage
        self.anchor = anchor
        self._min_count = {**self.MIN_COUNT, **(min_count or {})}
        self.dropped: Counter[str] = Counter()
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self._pts: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        self._rate: dict[str, list[tuple[float, float, float]]] = {}
        self._sleep: dict[str, list[tuple[float, float, bool]]] = {}
        self.dropped = Counter()

    # ------------------------------------------------------------------ push
    def _admit(self, slot: str) -> bool:
        if slot not in self.spec.slots:
            schema.channel(slot)  # unknown registry name is a caller bug: SchemaError
            self.dropped[slot] += 1
            return False
        if slot not in self.profile.trained and not self.allow_untrained:
            self.dropped[slot] += 1
            return False
        return True

    def push(self, samples: Iterable[SlotSample]) -> int:
        grouped: dict[str, tuple[list[float], list[float]]] = {}
        for s in samples:
            t, v = grouped.setdefault(s.slot, ([], []))
            t.append(s.t)
            v.append(s.value)
        return sum(self.push_array(slot, t, v) for slot, (t, v) in grouped.items())

    def push_array(self, slot: str, t, v) -> int:
        if not self._admit(slot):
            return 0
        t = np.asarray(t, dtype=np.float64).ravel()
        v = np.asarray(v, dtype=np.float64).ravel()
        if t.shape != v.shape:
            raise ValueError(f"{slot}: {t.size} timestamps for {v.size} values")
        ok = np.isfinite(t) & np.isfinite(v)
        if ok.any():
            self._pts.setdefault(slot, []).append((t[ok], v[ok]))
        return int(ok.sum())

    def push_rate(self, slot: str, t0: float, t1: float, total: float) -> int:
        """``total`` events over [t0, t1]; the bin value is events per minute over the covered time."""
        if not self._admit(slot):
            return 0
        if not (np.isfinite([t0, t1, total]).all() and t1 > t0 and total >= 0):
            self.dropped[slot] += 1
            return 0
        self._rate.setdefault(slot, []).append((float(t0), float(t1), float(total)))
        return 1

    def push_sleep(self, slot: str, t0: float, t1: float, asleep: bool) -> int:
        if not self._admit(slot):
            return 0
        if not (np.isfinite([t0, t1]).all() and t1 > t0):
            self.dropped[slot] += 1
            return 0
        self._sleep.setdefault(slot, []).append((float(t0), float(t1), bool(asleep)))
        return 1

    # ------------------------------------------------------------------ binning
    @property
    def _tz(self) -> float:
        return float(self.tz_offset_s or 0.0)

    def _bins(self, t: np.ndarray) -> np.ndarray:
        return np.floor((np.asarray(t, dtype=np.float64) + self._tz) / self.step_s + _EPS).astype(np.int64)

    def _latest_bin(self) -> int | None:
        best: list[int] = []
        for chunks in self._pts.values():
            best += [int(self._bins(t).max()) for t, _ in chunks]
        for recs in self._rate.values():
            best += [int(self._bins(np.array([r[1] - 1e-3]))[0]) for r in recs]
        for recs in self._sleep.values():
            best += [int(self._bins(np.array([r[1] - 1e-3]))[0]) for r in recs]
        return max(best) if best else None

    def _points(self, slot: str, lo: int, n: int) -> tuple[np.ndarray, np.ndarray]:
        """(aggregate, count) per row for point samples."""
        out = np.full(n, np.nan)
        cnt = np.zeros(n, dtype=np.int64)
        chunks = self._pts.get(slot)
        if not chunks:
            return out, cnt
        t = np.concatenate([c[0] for c in chunks])
        v = np.concatenate([c[1] for c in chunks])
        idx = self._bins(t) - lo
        ok = (idx >= 0) & (idx < n)
        idx, v = idx[ok], v[ok]
        cnt = np.bincount(idx, minlength=n)
        s = np.bincount(idx, weights=v, minlength=n)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = s / cnt
            if self.AGG.get(slot) == "var":
                s2 = np.bincount(idx, weights=v**2, minlength=n)
                out = np.maximum(s2 / cnt - mean**2, 0.0)
            else:
                out = mean
        out[cnt < self._min_count.get(slot, 1)] = np.nan
        return out, cnt

    def _spread(self, t0: float, t1: float, lo: int, n: int):
        """Yield (row, overlap seconds) of [t0, t1] with the window rows."""
        step = self.step_s
        a = (t0 + self._tz) / step
        b = (t1 + self._tz) / step
        first, last = int(np.floor(a + _EPS)), int(np.ceil(b - _EPS)) - 1
        for k in range(max(first, lo), min(last, lo + n - 1) + 1):
            ov = min(b, k + 1) - max(a, k)
            if ov > 0:
                yield k - lo, ov * step

    def _rate_column(self, slot: str, lo: int, n: int) -> tuple[np.ndarray, np.ndarray]:
        total = np.zeros(n)
        covered = np.zeros(n)
        for t0, t1, count in self._rate.get(slot, ()):
            dur = t1 - t0
            for row, ov in self._spread(t0, t1, lo, n):
                total[row] += count * ov / dur
                covered[row] += ov
        covered = np.minimum(covered, self.step_s)
        out = np.full(n, np.nan)
        ok = covered >= self.min_rate_coverage * self.step_s
        out[ok] = total[ok] / (covered[ok] / 60.0)
        return out, covered > 0

    def _sleep_column(self, slot: str, lo: int, n: int, worn: np.ndarray) -> np.ndarray:
        asleep = np.zeros(n)
        covered = worn.copy()
        for t0, t1, is_asleep in self._sleep.get(slot, ()):
            for row, ov in self._spread(t0, t1, lo, n):
                covered[row] = True
                if is_asleep:
                    asleep[row] += ov / 3600.0
        out = np.where(covered, np.minimum(asleep, self.step_s / 3600.0), np.nan)
        return out

    # ------------------------------------------------------------------ update
    def update(self, end_s: float | None = None) -> Update:
        """Window of the last ``spec.steps`` rows. ``end_s`` is the epoch second the last row ends at;
        default is the row holding the newest sample. A left-anchored adapter always starts at bin 0."""
        spec, T = self.spec, self.spec.steps
        if self.anchor == "left":
            end_bin: int | None = T - 1
        elif end_s is not None:
            end_bin = int(np.ceil((end_s + self._tz) / self.step_s - _EPS)) - 1
        else:
            end_bin = self._latest_bin()
        if end_bin is None:
            return Update.from_values(self.input_name, spec.slots, schema.blank(spec), notes=("no data",))
        lo = end_bin - T + 1
        vals = np.full((T, spec.n_channels), np.nan)
        evidence = np.zeros(T, dtype=bool)  # a bin with any sample proves the device was worn
        rate_cols: dict[str, np.ndarray] = {}
        for slot in spec.slots:
            if slot in self._rate:
                rate_cols[slot], cov = self._rate_column(slot, lo, T)
                evidence |= cov
            if slot in self._pts:
                _, cnt = self._points(slot, lo, T)
                evidence |= cnt > 0
        for j, slot in enumerate(spec.slots):
            col, _ = self._points(slot, lo, T)
            if slot in rate_cols:
                col = np.where(np.isfinite(rate_cols[slot]), rate_cols[slot], col)
            if slot in self._sleep:
                col = self._sleep_column(slot, lo, T, evidence)
            vals[:, j] = self._clean(slot, col)
        notes = self._derive_clock(vals, lo, T)
        vals[: T - self.profile.context_bins] = np.nan
        end = (end_bin + 1) * self.step_s - self._tz if self.anchor == "right" else None
        if end_s is None and self.anchor == "right":
            self._prune(lo)
        return Update.from_values(self.input_name, spec.slots, vals, end_s=end, notes=notes)

    def _clean(self, slot: str, col: np.ndarray) -> np.ndarray:
        name = schema.channel_for_slot(self.spec, slot).name  # aux ECG leads share the "ecg" channel
        return schema.clip_to_range(name, col, unit=self.profile.range_unit(slot))

    def _derive_clock(self, vals: np.ndarray, lo: int, T: int) -> tuple[str, ...]:
        wanted = [s for s in CLOCK_SLOTS if s in self.spec.slots and s in self.profile.trained]
        if not wanted:
            return ()
        if self.tz_offset_s is None:
            return ("clock slots absent: no tz_offset_s",)
        hours = clock_hours(np.arange(lo, lo + T), self.step_s)
        sin = np.sin(2 * np.pi * hours / 24.0)
        for slot in wanted:
            j = self.spec.slots.index(slot)
            derived = sin if slot == "tod_sin" else (1.0 + sin) / 2.0
            vals[:, j] = np.where(np.isfinite(vals[:, j]), vals[:, j], derived)
        return ()

    def _prune(self, lo: int) -> None:
        """Drop samples that ended before the window; streaming callers keep bounded memory."""
        cutoff = lo * self.step_s - self._tz
        for slot, chunks in list(self._pts.items()):
            kept = [(t[t >= cutoff], v[t >= cutoff]) for t, v in chunks]
            self._pts[slot] = [(t, v) for t, v in kept if t.size]
        for slot, recs in list(self._rate.items()):
            self._rate[slot] = [r for r in recs if r[1] > cutoff]
        for slot, srecs in list(self._sleep.items()):
            self._sleep[slot] = [r for r in srecs if r[1] > cutoff]
