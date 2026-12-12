"""PSGWatch (University of Warsaw, doi:10.58132/DCQYO1) -> E1. GENEActiv wrist accelerometer with PSG.

Accelerometer only: the GENEActiv has no PPG, so rhr, rmssd and sdnn stay NaN. The PSG ECG
is not used, because it is not a wearable signal. Channels: activity (mean ENMO per 5-min
bin, g), movement_var (variance of the acceleration norm, g^2), tod_sin from the absolute
clock. skin_temp stays NaN: the GENEActiv temperature is the device's internal sensor
(0.1 degC, it lags and is warmed by the wrist and bedding), not skin temperature. resp_proxy
is not recorded.

Stages come from the OpenBCI ``.tag`` file: 20 s pages named wake, s1, s2, s3, rem, unin/art
-> wake, light, light, deep, REM, unscored. Pages absent from the file are unscored.
Time base: ``firstSampleTimestamp`` of the ``.obci.xml`` (UTC epoch of PSG sample 0) and the
tag positions (seconds from sample 0) give the PSG clock; the watch ``Page Time`` plus the
header ``Time Zone`` give the watch clock. Bins are 300 s from PSG sample 0. The device
clock drift written in the extraction notes (seconds, at most a few) is reported by
``clock_drift_s`` and not corrected: its sign convention is not documented and it is
below 1% of a bin.

One wrist per night: the non-dominant wrist from ``metadata.ods`` (right-handed -> left),
left when handedness is unknown. Each wrist carries two devices; the one whose header span
covers most of the scored PSG interval (in whole bins) is used, ties go to the lowest serial
number. Devices are never averaged.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import binning, schema
from ..config import TaskConfig
from ..paths import DATA
from ..windows import Sample
from . import _geneactiv as gx
from .sleepcommon import EPOCHS_PER_BIN_AGREE, MIN_NIGHT_H, night_windows

NAME = "psgwatch"
# Tag names in the OpenBCI tag files (key shortcuts 1, 2, 3, W, X, R) -> 0 wake, 1 light, 2 deep, 3 REM.
# AASM N1/N2 are light, N3 is deep; "unin/art" (uninterpretable / artefact) is unscored.
TAG_STAGE = {"wake": 0, "s1": 1, "s2": 1, "s3": 2, "rem": 3}
AGREE_FRAC = EPOCHS_PER_BIN_AGREE / 10.0  # same 60% rule as the 30 s datasets (6 of 10 epochs)
ACC_MIN_FRAC = 0.5  # a bin needs >= half of its 75 Hz samples, as sleepaccel (50% of 50 Hz)
MIN_WATCH_COVERAGE = 0.5  # fraction of scored bins in which the chosen device recorded
DOMINANT_OPPOSITE = {"R": "left", "L": "right"}  # non-dominant wrist
DEFAULT_WRIST = "left"
_BIN = re.compile(r"^(PsgWatch-\d+)_(left|right) wrist_(\d+)_")
_RS = {"rs": "http://signalml.org/rawsignal"}
_ODS = {
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
}


def root() -> Path:
    return DATA / "psgwatch"


@dataclass(frozen=True)
class Psg:
    start_epoch: float  # UTC seconds of PSG sample 0
    duration_s: float


def subjects() -> list[str]:
    """Recordings that have a hypnogram tag file, a signal header and at least one wrist file."""
    b = root()
    have = {m.group(1) for p in (b / "actigraphy").glob("*.bin") if (m := _BIN.match(p.name))}
    out = []
    for tag in b.glob("PsgWatch-*.obci.tag"):
        sub = tag.name.split(".")[0]
        if sub in have and (b / f"{sub}.obci.xml").exists():
            out.append(sub)
    return sorted(out, key=lambda s: int(s.rsplit("-", 1)[1]))


def read_metadata() -> dict[str, dict[str, str]]:
    """metadata.ods -> {recording: {Age, Sex, Handedness}} (stdlib parsing, no odfpy)."""
    with zipfile.ZipFile(root() / "metadata.ods") as z:
        tree = ET.fromstring(z.read("content.xml"))
    tq = f"{{{_ODS['table']}}}"
    rows = []
    for row in next(tree.iter(tq + "table")).iter(tq + "table-row"):
        cells: list[str] = []
        for c in row.findall(tq + "table-cell"):
            text = "".join("".join(p.itertext()) for p in c.findall("text:p", _ODS))
            rep = int(c.get(tq + "number-columns-repeated", "1"))
            cells.extend([text] * (rep if text else 1))
        if any(cells):
            rows.append(cells)
    head = rows[0]
    out = {}
    for r in rows[1:]:
        if r[0].startswith("PsgWatch-"):
            out[r[0]] = {h: (r[i] if i < len(r) else "") for i, h in enumerate(head)}
    return out


def read_psg_header(subject: str) -> Psg:
    x = ET.parse(root() / f"{subject}.obci.xml").getroot()
    fs = float(x.findtext("rs:samplingFrequency", namespaces=_RS))
    n = float(x.findtext("rs:sampleCount", namespaces=_RS))
    ts = float(x.findtext("rs:firstSampleTimestamp", namespaces=_RS))
    return Psg(ts, n / fs)


def read_tags(subject: str) -> tuple[np.ndarray, np.ndarray, float]:
    """(page start seconds from PSG sample 0, stage code or -1, page length s)."""
    x = ET.parse(root() / f"{subject}.obci.tag").getroot()
    page = float(x.find("paging").get("pageSize"))
    pos, code = [], []
    for t in x.iter("tag"):
        if t.get("type") != "PAGE" or float(t.get("length")) != page:
            raise ValueError(f"{subject}: unexpected tag {t.attrib}")
        pos.append(float(t.get("position")))
        code.append(TAG_STAGE.get(t.get("name"), -1))
    return np.array(pos), np.array(code, dtype=np.int64), page


def wrist_for(subject: str) -> str:
    hand = read_metadata().get(subject, {}).get("Handedness", "").strip().upper()
    return DOMINANT_OPPOSITE.get(hand, DEFAULT_WRIST)


def wrist_files(subject: str, wrist: str) -> list[Path]:
    out = []
    for p in sorted((root() / "actigraphy").glob(f"{subject}_{wrist} wrist_*.bin")):
        m = _BIN.match(p.name)
        if m and m.group(1) == subject:
            out.append(p)
    return out


def choose_device(files: list[Path], t0: float, t1: float, step: float) -> Path | None:
    """File whose header span overlaps [t0, t1] most (in whole bins); ties -> lowest serial, then name."""
    best, best_key = None, None
    for p in files:
        s, e, _ = gx.span(p)
        bins = int(max(0.0, min(e, t1) - max(s, t0)) // step)
        key = (-bins, int(_BIN.match(p.name).group(3)), p.name)
        if best_key is None or key < best_key:
            best, best_key = p, key
    return best


def clock_drift_s(subject: str) -> float | None:
    """Device clock drift (s) of the chosen device as written by the extraction operator."""
    f = _select(subject, 300.0)
    return None if f is None else gx.parse_drift(gx.read_header(f).get("Extract Notes", ""))


def _select(subject: str, step: float) -> Path | None:
    psg = read_psg_header(subject)
    pos, code, page = read_tags(subject)
    scored = pos[code >= 0]
    if not len(scored):
        return None
    t0 = psg.start_epoch + float(scored.min())
    t1 = psg.start_epoch + float(scored.max()) + page
    return choose_device(wrist_files(subject, wrist_for(subject)), t0, t1, step)


def build_series(task: TaskConfig, acc_epoch, acc_g, psg_start: float, nb: int, tz_offset_s: float, fs: float):
    """Bin the accelerometer on the PSG clock. Returns the [nb, C] series."""
    spec = task.spec
    step = spec.step_s
    sl = spec.slots
    series = schema.blank(spec, nb)
    t = np.asarray(acc_epoch, dtype=np.float64) - psg_start
    min_count = int(ACC_MIN_FRAC * step * fs)
    norm = np.linalg.norm(acc_g, axis=1)
    series[:, sl.index("activity")] = schema.clip_to_range(
        "activity", binning.mean(t, binning.enmo(acc_g), 0.0, step, nb, min_count=min_count)
    )
    series[:, sl.index("movement_var")] = schema.clip_to_range(
        "movement_var", binning.var(t, norm, 0.0, step, nb, min_count=min_count)
    )
    centre = psg_start + (np.arange(nb) + 0.5) * step + tz_offset_s
    tod, _ = binning.clock_features((centre % 86400.0) / 3600.0)
    series[:, sl.index("tod_sin")] = tod
    return series


def samples(task: TaskConfig, subject: str) -> list[Sample]:
    spec = task.spec
    step = spec.step_s
    pos, code, page = read_tags(subject)
    if step % page:
        raise ValueError(f"{subject}: tag page {page}s does not divide the {step}s bin")
    if np.sum(code >= 0) * page / 3600.0 < MIN_NIGHT_H:
        return []
    path = _select(subject, step)
    if path is None:
        return []
    psg = read_psg_header(subject)
    g = gx.read(path)
    binning.check_g(g.acc_g, schema.acc_g_bounds(), f"psgwatch {subject}")
    nb = int(np.ceil((pos.max() + page) / step))
    series = build_series(task, g.epoch, g.acc_g, psg.start_epoch, nb, g.tz_offset_s, g.fs)
    labels = binning.majority_labels(pos, code, step, nb, int(np.ceil(AGREE_FRAC * step / page)))
    scored = labels >= 0
    seen = np.isfinite(series[:, spec.slots.index("activity")])
    if not scored.any() or (scored & seen).sum() < MIN_WATCH_COVERAGE * scored.sum():
        return []
    return night_windows(task, series, labels, record=subject)
