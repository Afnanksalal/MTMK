"""Replay adapter: processed task windows (or synthetic ones) as ingest updates, for CI and desktop.

Windows come from ``artifacts/processed/<task>.npz`` (``X`` is [N, T, C] float32 with NaN for
missing, the same arrays training reads). When the file is absent, or ``synthetic=True``,
deterministic synthetic windows are built from the profile: every trained slot is drawn inside
its registered range and unit, untrained slots stay absent, and rows before the task's context
bins are NaN, which is the layout the real windows have.

Reading is lazy: the processed npz files are stored uncompressed, so only the first
``limit`` windows are read from disk (ECG12 is 1 GB in full).
"""

from __future__ import annotations

import zipfile
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np

from ... import paths, schema
from .base import SlotSample, SlotWindowAdapter, Update
from .slots import CLOCK_SLOTS, Profile, clock_hours, profile


def processed_path(task: str, processed_dir: Path | str | None = None) -> Path:
    return Path(processed_dir or paths.PROCESSED) / f"{task}.npz"


def read_leading_rows(path: Path, key: str, count: int) -> np.ndarray:
    """First ``count`` rows of array ``key`` in an npz, without reading the rest of a stored member."""
    with zipfile.ZipFile(path) as zf, zf.open(f"{key}.npy") as fp:
        version = np.lib.format.read_magic(fp)
        read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read_header(fp)
        if fortran:
            raise ValueError(f"{path.name}:{key} is Fortran ordered")
        rows = min(count, shape[0])
        per_row = int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
        buf = fp.read(rows * per_row)
    return np.frombuffer(buf, dtype=dtype).reshape((rows, *shape[1:])).copy()


def synthesize(prof: Profile, n: int, seed: int = 0) -> np.ndarray:
    """[n, T, C] synthetic windows: in-range values for trained slots, NaN elsewhere."""
    spec = prof.spec
    rng = np.random.default_rng(seed)
    X = np.full((n, spec.steps, spec.n_channels), np.nan, dtype=np.float32)
    ctx = slice(spec.steps - prof.context_bins, spec.steps)
    if spec.fs is not None:
        t = np.arange(spec.steps) / spec.fs
        for j in range(spec.n_channels):
            f, phase = rng.uniform(0.9, 1.6, n), rng.uniform(0, 2 * np.pi, (n, 1))
            X[:, :, j] = 0.5 * np.sin(2 * np.pi * f[:, None] * t[None] + phase) * rng.uniform(0.5, 1.5, (n, 1))
        return X
    rows = np.arange(spec.steps - prof.context_bins, spec.steps)
    for j, slot in enumerate(spec.slots):
        if slot not in prof.trained:
            continue
        if slot in CLOCK_SLOTS:
            hours = clock_hours(rows[None] + rng.integers(0, 288, (n, 1)), prof.step_s)
            sin = np.sin(2 * np.pi * hours / 24.0)
            X[:, ctx, j] = sin if slot == "tod_sin" else (1 + sin) / 2
            continue
        lo, hi = schema.valid_range(slot, prof.range_unit(slot))
        centre = rng.uniform(lo + 0.3 * (hi - lo), lo + 0.6 * (hi - lo), (n, 1))
        walk = np.cumsum(rng.normal(0, 0.02 * (hi - lo), (n, prof.context_bins)), axis=1)
        X[:, ctx, j] = np.clip(centre + walk, lo, hi)
        gap = rng.random((n, prof.context_bins)) < 0.1  # scattered dropouts, never imputed
        X[:, ctx, j][gap] = np.nan
    return X


class ReplayAdapter:
    """Iterate windows of one task as ``Update`` objects. Implements ``IngestAdapter``.

    ``push`` overlays live samples on the current window (pushed values win), which lets a test
    mix a recorded window with a fresh sensor reading.
    """

    def __init__(
        self,
        task: str,
        *,
        limit: int | None = 256,
        indices: Sequence[int] | None = None,
        role: str | None = None,
        synthetic: bool | None = None,
        n_synthetic: int = 32,
        seed: int = 0,
        drop_slots: Iterable[str] = (),
        processed_dir: Path | str | None = None,
        tz_offset_s: float | None = 0.0,
    ) -> None:
        self.profile = profile(task)
        self.spec = self.profile.spec
        self.input_name = self.spec.name
        self.task = task
        self.drop_slots = tuple(drop_slots)
        bad = set(self.drop_slots) - set(self.spec.slots)
        if bad:
            raise schema.SchemaError(f"{task}: drop_slots {sorted(bad)} not in {self.spec.slots}")
        path = processed_path(task, processed_dir)
        self.synthetic = (not path.exists()) if synthetic is None else synthetic
        if self.synthetic:
            self.X = synthesize(self.profile, limit if limit is not None else n_synthetic, seed)
            if indices is not None:
                self.X = self.X[list(indices)]
            self.source = f"synthetic(seed={seed})"
        else:
            self.X = self._load(path, limit, indices, role)
            self.source = str(path)
        self._overlay = SlotWindowAdapter(self.profile, tz_offset_s=tz_offset_s)
        self._i = 0

    def _load(self, path: Path, limit: int | None, indices, role: str | None) -> np.ndarray:
        with np.load(path, allow_pickle=False) as d:
            roles = d["role"]
        pick = np.flatnonzero(roles == role) if role is not None else np.arange(len(roles))
        if indices is not None:
            pick = pick[list(indices)]
        elif limit is not None:
            pick = pick[:limit]
        if pick.size == 0:
            raise ValueError(f"{path.name}: no windows for role={role!r}")
        X = read_leading_rows(path, "X", int(pick.max()) + 1)[pick]
        want = (self.spec.steps, self.spec.n_channels)
        if X.ndim != 3 or X.shape[1:] != want:
            raise ValueError(f"{path.name}: X shape {X.shape} does not match {self.input_name} contract {want}")
        return X.astype(np.float32, copy=False)

    # ------------------------------------------------------------------ windows
    def __len__(self) -> int:
        return len(self.X)

    def window(self, i: int) -> Update:
        v = self.X[i].astype(np.float32, copy=True)
        v[~np.isfinite(v)] = np.nan
        u = Update.from_values(self.input_name, self.spec.slots, v, notes=(f"replay:{self.source}#{i}",))
        return u.without(self.drop_slots) if self.drop_slots else u

    __getitem__ = window

    def __iter__(self) -> Iterator[Update]:
        for i in range(len(self)):
            yield self.window(i)

    def seek(self, i: int) -> None:
        if not 0 <= i < len(self):
            raise IndexError(f"window {i} out of range 0..{len(self) - 1}")
        self._i = i
        self._overlay.reset()

    # ------------------------------------------------------------------ IngestAdapter
    def push(self, samples: Iterable[SlotSample]) -> int:
        return self._overlay.push(samples)

    def update(self) -> Update:
        base = self.window(self._i)
        over = self._overlay.update()
        return base.merged(over) if over.mask.any() else base

    def reset(self) -> None:
        self.seek(0)
