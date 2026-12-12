"""Reader for GENEActiv ``.bin`` files (Activinsights GENEActiv Original, firmware Ver4.x).

Format (GENEActiv manual, "GENEActiv .bin file format", and R package GENEAread):
a text file. A header of ``Key:Value`` lines is followed by one block per memory page,
each starting with the line ``Recorded Data``. A page holds ``Key:Value`` lines (serial,
sequence number, ``Page Time``, ``Temperature``, battery, ``Measurement Frequency``) and
then one line of hexadecimal data: 12 hex characters (48 bits, big-endian) per sample,

    bits 47-36  x, 12-bit two's complement
    bits 35-24  y, 12-bit two's complement
    bits 23-12  z, 12-bit two's complement
    bits 11-2   light, 10-bit unsigned
    bit  1      button
    bit  0      reserved

Calibrated acceleration in g is ``(raw * 100 - offset) / gain`` per axis, with the gain and
offset of the header's ``Calibration Data`` block. ``Page Time`` is the local clock time of
the page's first sample; the header ``Time Zone`` gives its offset from UTC. The
``Temperature`` of a page is the temperature of the device's own sensor, not of the skin.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

PAGE_MARK = "Recorded Data"
HEX_CHARS_PER_SAMPLE = 12  # 48 bits
AXIS_BITS = 12
AXIS_SIGN = 1 << (AXIS_BITS - 1)  # 2048
AXIS_RANGE = 1 << AXIS_BITS  # 4096
GAIN_SCALE = 100.0  # g = (raw * 100 - offset) / gain, GENEActiv manual
_TZ = re.compile(r"GMT\s*([+-])(\d{1,2}):(\d{2})")
_DRIFT = re.compile(r"drift\s*(-?\d+(?:[.,]\d+)?)\s*s", re.IGNORECASE)
_HEX = re.compile(r"^[0-9A-Fa-f]+$")


@dataclass
class GeneaFile:
    path: Path
    serial: str
    fs: float
    tz_offset_s: float  # local = UTC + tz_offset_s
    start_epoch: float  # UTC seconds of the first parsed sample
    end_epoch: float  # UTC seconds after the last parsed sample
    epoch: np.ndarray  # [N] UTC seconds per sample
    acc_g: np.ndarray  # [N, 3] float64, g
    page_epoch: np.ndarray  # [P] UTC seconds of each parsed page's first sample
    page_temp_c: np.ndarray  # [P] device temperature, deg C
    declared_pages: int
    bad_pages: int  # pages skipped because the data line was malformed
    drift_s: float | None  # "device clock drift" from the extraction notes, seconds


def _kv(line: str) -> tuple[str, str] | None:
    if ":" not in line:
        return None
    k, v = line.split(":", 1)
    return k.strip(), v.strip()


def parse_time(text: str, tz_offset_s: float) -> float:
    """'2024-03-01 22:05:09:000' (local clock, last field milliseconds) -> UTC epoch seconds."""
    head, _, ms = text.strip().rpartition(":")
    dt = datetime.strptime(head, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone(timedelta(seconds=tz_offset_s)))
    return dt.timestamp() + int(ms) / 1000.0


def parse_tz(text: str) -> float:
    m = _TZ.search(text)
    if m is None:
        raise ValueError(f"unrecognised time zone {text!r}")
    sign = -1.0 if m.group(1) == "-" else 1.0
    return sign * (int(m.group(2)) * 3600.0 + int(m.group(3)) * 60.0)


def parse_drift(notes: str) -> float | None:
    m = _DRIFT.search(notes)
    return None if m is None else float(m.group(1).replace(",", "."))


def read_header(path: Path) -> dict[str, str]:
    """Header ``Key:Value`` pairs up to the first page; later duplicates do not overwrite."""
    out: dict[str, str] = {}
    with open(path, encoding="latin-1") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.strip() == PAGE_MARK:
                break
            kv = _kv(line)
            if kv and kv[0] not in out:
                out[kv[0]] = kv[1]
    return out


def calibration(header: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    gain = np.array([float(header[f"{a} gain"]) for a in "xyz"])
    offset = np.array([float(header[f"{a} offset"]) for a in "xyz"])
    if np.any(gain <= 0):
        raise ValueError("non-positive calibration gain")
    return gain, offset


def decode_samples(hex_text: str) -> np.ndarray:
    """Hex data (concatenated pages) -> int64 [N, 3] raw x, y, z counts (sign-extended)."""
    if len(hex_text) % HEX_CHARS_PER_SAMPLE:
        raise ValueError("hex data is not a whole number of 48-bit samples")
    b = np.frombuffer(bytes.fromhex(hex_text), dtype=np.uint8).reshape(-1, 6).astype(np.int64)
    v = (b[:, 0] << 40) | (b[:, 1] << 32) | (b[:, 2] << 24) | (b[:, 3] << 16) | (b[:, 4] << 8) | b[:, 5]
    raw = np.stack([(v >> 36) & 0xFFF, (v >> 24) & 0xFFF, (v >> 12) & 0xFFF], axis=1)
    return np.where(raw >= AXIS_SIGN, raw - AXIS_RANGE, raw)


def read(path: Path) -> GeneaFile:
    path = Path(path)
    header = read_header(path)
    if "GENEActiv" not in header.get("Device Type", ""):
        raise ValueError(f"{path.name}: not a GENEActiv file ({header.get('Device Type')!r})")
    tz = parse_tz(header["Time Zone"])
    gain, offset = calibration(header)
    pages: list[tuple[float, float, float, str]] = []  # (epoch, fs, temp, hex)
    bad = 0
    cur: dict[str, str] | None = None
    with open(path, encoding="latin-1") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.strip() == PAGE_MARK:
                cur = {}
                continue
            if cur is None:
                continue
            kv = _kv(line)
            if kv is not None:
                cur[kv[0]] = kv[1]
                continue
            text = line.strip()
            ok = bool(text) and len(text) % HEX_CHARS_PER_SAMPLE == 0 and _HEX.match(text) is not None
            try:
                t = parse_time(cur["Page Time"], tz)
                fs = float(cur["Measurement Frequency"])
                temp = float(cur["Temperature"])
            except (KeyError, ValueError):
                ok = False
            if ok:
                pages.append((t, fs, temp, text))
            else:
                bad += 1
            cur = None
    if not pages:
        raise ValueError(f"{path.name}: no readable data pages")
    fs_all = {p[1] for p in pages}
    if len(fs_all) != 1:
        raise ValueError(f"{path.name}: mixed sampling frequencies {sorted(fs_all)}")
    fs = fs_all.pop()
    counts = np.array([len(p[3]) // HEX_CHARS_PER_SAMPLE for p in pages])
    raw = decode_samples("".join(p[3] for p in pages))
    page_epoch = np.array([p[0] for p in pages])
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    within = np.arange(counts.sum()) - np.repeat(first, counts)
    epoch = np.repeat(page_epoch, counts) + within / fs
    acc = (raw * GAIN_SCALE - offset) / gain
    return GeneaFile(
        path=path,
        serial=header.get("Device Unique Serial Code", ""),
        fs=fs,
        tz_offset_s=tz,
        start_epoch=float(epoch[0]),
        end_epoch=float(page_epoch[-1] + counts[-1] / fs),
        epoch=epoch,
        acc_g=acc,
        page_epoch=page_epoch,
        page_temp_c=np.array([p[2] for p in pages]),
        declared_pages=int(header.get("Number of Pages", "0") or 0),
        bad_pages=bad,
        drift_s=parse_drift(header.get("Extract Notes", "")),
    )


def span(path: Path) -> tuple[float, float, float]:
    """(start UTC epoch, expected end UTC epoch, UTC offset s) from the headers only.

    End = first page time + declared pages x samples per page / fs; samples per page is read
    from the first data line.
    """
    header = read_header(path)
    tz = parse_tz(header["Time Zone"])
    pages = int(header["Number of Pages"])
    cur: dict[str, str] = {}
    seen = False
    with open(path, encoding="latin-1") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.strip() == PAGE_MARK:
                seen = True
                continue
            if not seen:
                continue
            kv = _kv(line)
            if kv is not None:
                cur[kv[0]] = kv[1]
                continue
            n = len(line.strip()) // HEX_CHARS_PER_SAMPLE
            fs = float(cur["Measurement Frequency"])
            start = parse_time(cur["Page Time"], tz)
            return start, start + pages * n / fs, tz
    raise ValueError(f"{path.name}: no data page")
