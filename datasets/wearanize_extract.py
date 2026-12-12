#!/usr/bin/env python3
"""Fetch Wearanize+ OA PlugNPlay Parquet nights one at a time and keep only
what the MTMK wearable heads use.

Each source parquet (200-450 MB, one row per device) is downloaded into
data/.partial, verified against the publisher MANIFEST.txt SHA-256, reduced to
a compressed per-night .npz, and deleted.  Peak disk use is a few source files
instead of the ~35 GB release.

Kept per night:
  * Empatica E4 wrist channels at native rate (ACC x/y/z 32 Hz, BVP 64 Hz,
    EDA 4 Hz, TEMP 4 Hz, HR 1 Hz), float32, unmodified values
  * every sleep-score track (ManualScores1/2, Usleep, Dreamento...) at 30 s,
    int8, coded -1 artifact, 0 W, 1 N1, 2 N2, 3 N3, 4 REM
  * ActivPAL thigh accelerometer (small, optional context)
  * per-device metadata (start time, rate, duration, unit, type) as JSON
Dropped: Zmax EEG/PPG and all PSG signal channels (no MTMK head consumes them).

Nights without an E4 recording are still written (scores + metadata) so the
adapter can report coverage honestly.

Usage: wearanize_extract.py [--jobs N] [--only Sub001s1 ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "wearanize"
PART = DATA / ".partial" / "wearanize-src"
BASE = "https://webdav.data.ru.nl/dcmn/DSC_wrnzpoa_t0000925a_195_v1"
FOLDER = "Wearanize+_OA_PlugNPlay_Parquet_v1.1/"
E4 = "Empatica E4"
ACTIVPAL = "ActivPAL"
META_FIELDS = ("SignalStartDateTime", "SamplingRate", "SignalDurationSec", "SignalUnit", "SignalType")
EXTRACTOR_VERSION = 2  # 2: collect score tracks from every device row


def log(msg: str) -> None:
    print(msg, flush=True)


def manifest() -> dict[str, str]:
    path = DATA / ".partial" / "wearanize.manifest"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-fsSL", "--retry", "5", "-o", str(path), f"{BASE}/MANIFEST.txt"], check=True)
    out = {}
    for line in path.read_text().splitlines():
        sha, _, rel = line.partition(" ")
        if rel.startswith(FOLDER) and rel.endswith(".parquet"):
            out[rel[len(FOLDER) : -len(".parquet")]] = sha
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def fetch(night: str, expected: str) -> Path:
    src = PART / f"{night}.parquet"
    legacy = DATA / ".partial" / "wearanize.tmp" / FOLDER / f"{night}.parquet"
    if not src.exists() and legacy.exists():
        legacy.rename(src)
    if src.exists() and sha256(src) == expected:
        return src
    url = f"{BASE}/{urllib.parse.quote(FOLDER + night + '.parquet')}"
    tmp = src.with_suffix(".part")
    for attempt in (1, 2):
        args = ["curl", "-fsSL", "--retry", "8", "--retry-delay", "10", "--connect-timeout", "60", "-o", str(tmp), url]
        if attempt == 1:
            args[1:1] = ["-C", "-"]
        if subprocess.run(args).returncode == 0 and sha256(tmp) == expected:
            tmp.rename(src)
            return src
        tmp.unlink(missing_ok=True)
    raise RuntimeError(f"{night}: download or SHA-256 verification failed")


def _row_meta(table, i: int) -> dict:
    meta = {}
    for field in META_FIELDS:
        col = table.column(field).combine_chunks()
        row = col[i].as_py() or {}
        meta[field] = {k: v for k, v in row.items() if v is not None}
    return meta


def _channels(table, i: int, labels: list[str]) -> dict[str, np.ndarray]:
    data = table.column("SignalData").combine_chunks()
    out = {}
    for ch in labels:
        cell = data.field(ch)[i]
        if cell.is_valid:
            out[ch] = cell.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    return out


def extract(src: Path, night: str, expected: str) -> dict:
    table = pq.read_table(src)
    devices = table.column("Device").to_pylist()
    labels = table.column("SignalLabel").to_pylist()
    arrays: dict[str, np.ndarray] = {}
    meta: dict = {"night": night, "source_sha256": expected, "extractor_version": EXTRACTOR_VERSION, "devices": {}}
    for i, dev in enumerate(devices):
        meta["devices"][dev] = {"labels": labels[i], **_row_meta(table, i)}
        if dev == E4:
            for ch, x in _channels(table, i, labels[i]).items():
                arrays[f"e4_{ch}"] = x
        elif dev == ACTIVPAL:
            for ch, x in _channels(table, i, labels[i]).items():
                arrays[f"activpal_{ch}"] = x
    scores = table.column("SleepScores").combine_chunks()
    epochs = table.column("SleepScoreEpochs").to_pylist()
    # Score tracks are spread over device rows (Zmax holds the Dreamento tracks,
    # the PSG row holds ManualScores1/2 and Usleep), so collect every row.
    meta["score_devices"] = {}
    for i, dev in enumerate(devices):
        row = scores[i].as_py()
        if not row:
            continue
        for name, vals in row.items():
            if vals is None:
                continue
            if f"score_{name}" in arrays:
                raise ValueError(f"{night}: score track {name} present on two device rows")
            arrays[f"score_{name}"] = np.asarray(vals, dtype=np.int8)
            meta["score_devices"][name] = {"device": dev, "epochs": epochs[i]}
    meta["has_e4"] = E4 in devices
    meta["arrays"] = {k: [int(v.size), str(v.dtype)] for k, v in arrays.items()}
    tmp = OUT / f"{night}.npz.tmp"
    with tmp.open("wb") as f:
        np.savez_compressed(f, meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8), **arrays)
    tmp.rename(OUT / f"{night}.npz")
    (OUT / f"{night}.json").write_text(json.dumps(meta, indent=1))
    return meta


def done(night: str, expected: str) -> bool:
    js = OUT / f"{night}.json"
    if not (js.exists() and (OUT / f"{night}.npz").exists()):
        return False
    meta = json.loads(js.read_text())
    if meta.get("source_sha256") != expected:
        return False
    version = meta.get("extractor_version")
    # Version 1 nights miss the PSG score tracks; they are complete once the
    # src/mtmk/adapters/wearanize_scores.py sidecar holds those tracks.
    return version == EXTRACTOR_VERSION or (version == 1 and (OUT / f"{night}.scores.npz").exists())


def process(night: str, expected: str) -> str:
    if done(night, expected):
        return f"have {night}"
    src = fetch(night, expected)
    meta = extract(src, night, expected)
    src.unlink()
    return f"ok {night} e4={meta['has_e4']} arrays={len(meta['arrays'])}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    PART.mkdir(parents=True, exist_ok=True)
    nights = manifest()
    if args.only:
        nights = {k: v for k, v in nights.items() if k in set(args.only)}
    failures = []
    with ThreadPoolExecutor(args.jobs) as pool:
        futs = {pool.submit(process, n, s): n for n, s in sorted(nights.items())}
        for fut in as_completed(futs):
            try:
                log(fut.result())
            except Exception as exc:  # report and continue; rerun resumes
                failures.append(futs[fut])
                log(f"FAIL {futs[fut]}: {exc}")
    for name in ("README.txt", "LICENSE.txt", "ABOUT.txt", "MANIFEST.txt"):
        dest = OUT / name
        if not dest.exists():
            subprocess.run(["curl", "-fsSL", "-o", str(dest), f"{BASE}/{name}"], check=False)
    n_e4 = sum(json.loads((OUT / f"{n}.json").read_text())["has_e4"] for n in nights if (OUT / f"{n}.json").exists())
    log(f"nights={len(nights)} extracted={len(nights) - len(failures)} with_e4={n_e4} failed={len(failures)}")
    if failures:
        return 1
    if not args.only:
        (OUT / ".verified").touch()
        # Same one-line status record as datasets/download_core.sh; collated into data/STATUS.txt.
        size = sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())
        status = DATA / ".status"
        status.mkdir(exist_ok=True)
        (status / "wearanize").write_text(
            f"wearanize nights={len(list(OUT.glob('Sub*s[0-9].json')))} size={size / 1e9:.1f}G "
            f"checksum=PASS({len(nights)}/{len(nights)} source parquet, publisher MANIFEST sha256; reduced to npz)\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
