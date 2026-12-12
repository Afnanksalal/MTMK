"""Readers for Empatica E4 CSV exports (as shipped by WESAD, PPG-DaLiA and the PhysioNet
wearable-device dataset).

Signal files: row 1 = session start (unix seconds or a UTC datetime string, one per
column), row 2 = sampling rate in Hz, then samples. IBI.csv: row 1 = start, then
(seconds since start, inter-beat interval in seconds). tags.csv: one timestamp per row.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


class E4FormatError(ValueError):
    pass


@dataclass(frozen=True)
class E4Signal:
    start: float  # unix seconds, UTC
    fs: float
    data: np.ndarray  # [n, k]


def parse_time(token: str) -> float:
    token = token.strip()
    if not token:
        raise E4FormatError("empty timestamp")
    try:
        return float(token)
    except ValueError:
        ts = pd.Timestamp(token)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return ts.timestamp()


def _lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.strip()]


def read_signal(text: str) -> E4Signal:
    lines = _lines(text)
    if len(lines) < 2:
        raise E4FormatError("signal file needs a start row and a rate row")
    start = parse_time(lines[0].split(",")[0])
    fs = float(lines[1].split(",")[0])
    if fs <= 0:
        raise E4FormatError(f"bad sampling rate {fs}")
    body = "\n".join(lines[2:])
    data = np.loadtxt(io.StringIO(body), delimiter=",", ndmin=2) if body else np.zeros((0, 1))
    return E4Signal(start, fs, data.astype(np.float64))


def _is_header(line: str) -> bool:
    parts = [p.strip() for p in line.split(",")]
    return len(parts) < 2 or not parts[1] or not _numeric(parts[1])


def _numeric(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


def read_ibi(text: str) -> tuple[float, np.ndarray, np.ndarray]:
    """Returns (start, beat time in s since start, IBI in s).

    Some exports contain a second concatenated session that starts with its own header
    row; only the first session is returned and the rest is logged.
    """
    lines = _lines(text)
    if not lines:
        raise E4FormatError("empty IBI file")
    start = parse_time(lines[0].split(",")[0])
    body = []
    for i, ln in enumerate(lines[1:], start=1):
        if _is_header(ln):
            log.warning("IBI export holds a second session from line %d; ignored", i + 1)
            break
        body.append(ln)
    if not body:
        return start, np.zeros(0), np.zeros(0)
    a = np.loadtxt(io.StringIO("\n".join(body)), delimiter=",", ndmin=2)
    return start, a[:, 0].astype(np.float64), a[:, 1].astype(np.float64)


def read_tags(text: str) -> np.ndarray:
    return np.array([parse_time(ln.split(",")[0]) for ln in _lines(text)], dtype=np.float64)
