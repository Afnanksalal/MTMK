"""EDF / EDF+ access through pyedflib, the reference C implementation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pyedflib


class EDFError(ValueError):
    pass


@dataclass(frozen=True)
class EDFSignal:
    data: np.ndarray
    fs: float
    unit: str
    start: datetime


def labels(path: Path) -> list[str]:
    with pyedflib.EdfReader(str(path)) as f:
        return [s.strip() for s in f.getSignalLabels()]


def read_signal(path: Path, label: str) -> EDFSignal:
    with pyedflib.EdfReader(str(path)) as f:
        names = [s.strip() for s in f.getSignalLabels()]
        if label not in names:
            raise EDFError(f"{path.name}: no signal {label!r}; has {names}")
        i = names.index(label)
        return EDFSignal(
            f.readSignal(i).astype(np.float64),
            float(f.getSampleFrequency(i)),
            f.getPhysicalDimension(i).strip(),
            f.getStartdatetime(),
        )


def start_datetime(path: Path) -> datetime:
    with pyedflib.EdfReader(str(path)) as f:
        return f.getStartdatetime()


def read_annotations(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, datetime]:
    """(onset s, duration s, description, file start).

    Falls back to a direct EDF+ TAL parser when pyedflib rejects a header that is not
    strictly EDF+ compliant (some Sleep-EDF telemetry hypnograms).
    """
    try:
        with pyedflib.EdfReader(str(path)) as f:
            onset, dur, desc = f.readAnnotations()
            return np.asarray(onset, float), np.asarray(dur, float), np.asarray(desc, str), f.getStartdatetime()
    except OSError:
        return _read_annotations_raw(Path(path))


def _parse_start(date: str, time: str) -> datetime:
    d, m, y = (int(v) for v in date.strip().split("."))
    hh, mm, ss = (int(v) for v in time.strip().split("."))
    return datetime(1900 + y if y >= 85 else 2000 + y, m, d, hh, mm, ss)


def parse_tals(raw: bytes) -> list[tuple[float, float, str]]:
    """Time-stamped annotation lists (EDF+ spec section 2.2.2)."""
    out = []
    for tal in raw.split(b"\x00"):
        if not tal or tal[:1] not in (b"+", b"-"):
            continue
        parts = tal.split(b"\x14")
        head = parts[0].split(b"\x15")
        onset = float(head[0])
        dur = float(head[1]) if len(head) > 1 and head[1] else 0.0
        for text in parts[1:]:
            t = text.decode("latin-1").strip()
            if t:
                out.append((onset, dur, t))
    return out


def _read_annotations_raw(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, datetime]:
    blob = path.read_bytes()
    hdr = blob[:256]
    start = _parse_start(hdr[168:176].decode("ascii"), hdr[176:184].decode("ascii"))
    header_bytes = int(hdr[184:192])
    n_records = int(hdr[236:244])
    ns = int(hdr[252:256])
    ext = blob[256:header_bytes]
    label = [ext[16 * i : 16 * (i + 1)].decode("ascii").strip() for i in range(ns)]
    off = ns * (16 + 80 + 8 + 8 + 8 + 8 + 8 + 80)
    spr = [int(ext[off + 8 * i : off + 8 * (i + 1)]) for i in range(ns)]
    if "EDF Annotations" not in label:
        raise EDFError(f"{path.name}: no 'EDF Annotations' signal")
    ai = label.index("EDF Annotations")
    rec_bytes = 2 * sum(spr)
    a0 = 2 * sum(spr[:ai])
    a1 = a0 + 2 * spr[ai]
    tals: list[tuple[float, float, str]] = []
    for r in range(n_records):
        base = header_bytes + r * rec_bytes
        chunk = blob[base + a0 : base + a1]
        # the first TAL of each record is the record's time keeping stamp (empty text)
        tals.extend(parse_tals(chunk))
    if not tals:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=str), start
    o, d, t = zip(*tals)
    return np.asarray(o, float), np.asarray(d, float), np.asarray(t, str), start
