"""Fetch the PSG sleep-score tracks of Wearanize+ OA nights (ManualScores1/2, Usleep).

``datasets/wearanize_extract.py`` keeps the score row of the first device that has one. In
the Parquet release the score tracks are split over device rows: the Zmax row holds the
Dreamento tracks, the SomnoScreen (PSG) row holds ManualScores1, ManualScores2 and Usleep.
Nights extracted that way therefore lack the dataset's ground truth. This helper reads only
the ``SleepScores`` column of each source Parquet with HTTP range requests (about 1 MB per
night instead of 200-450 MB) and stores the tracks in ``<night>.scores.npz`` next to the
extracted night. The adapter prefers ``score_*`` arrays in the night file when present, so
a corrected extractor makes these sidecars unnecessary.

Usage: python -m mtmk.adapters.wearanize_scores [--only Sub001s1 ...]
"""

from __future__ import annotations

import argparse
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ..paths import DATA

BASE = "https://webdav.data.ru.nl/dcmn/DSC_wrnzpoa_t0000925a_195_v1"  # doi 10.34973/xrmf-5726
FOLDER = "Wearanize+_OA_PlugNPlay_Parquet_v1.1/"
PSG_TRACKS = ("ManualScores1", "ManualScores2", "Usleep")
RETRIES = 5
TIMEOUT_S = 120
READ_BUFFER = 1 << 20


def root() -> Path:
    return DATA / "wearanize"


def sidecar(night: str) -> Path:
    return root() / f"{night}.scores.npz"


class _RangeFile(io.RawIOBase):
    """Read-only seekable view of a remote file via HTTP Range requests."""

    def __init__(self, url: str):
        self.url = url
        head = self._open({"Range": "bytes=0-0"})
        self.size = int(head.headers["Content-Range"].split("/")[1])
        self.pos = 0

    def _open(self, headers: dict[str, str]):
        last: Exception | None = None
        for attempt in range(RETRIES):
            try:
                return urllib.request.urlopen(urllib.request.Request(self.url, headers=headers), timeout=TIMEOUT_S)
            except (urllib.error.URLError, TimeoutError) as exc:
                last = exc
                time.sleep(2.0**attempt)
        raise RuntimeError(f"range request failed: {last}")

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = (offset, self.pos + offset, self.size + offset)[whence]
        return self.pos

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        data = self._open({"Range": f"bytes={self.pos}-{self.pos + n - 1}"}).read()
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch(night: str) -> dict:
    url = f"{BASE}/{urllib.parse.quote(FOLDER + night + '.parquet')}"
    pf = pq.ParquetFile(io.BufferedReader(_RangeFile(url), READ_BUFFER))
    table = pf.read(columns=["Device", "SleepScores", "SleepScoreEpochs"])
    devices = table.column("Device").to_pylist()
    scores = table.column("SleepScores").combine_chunks()
    arrays: dict[str, np.ndarray] = {}
    meta = {"night": night, "source": url, "tracks": {}}
    for i, dev in enumerate(devices):
        row = scores[i].as_py() or {}
        for name in PSG_TRACKS:
            vals = row.get(name)
            if vals is not None:
                arrays[name] = np.asarray(vals, dtype=np.int8)
                meta["tracks"][name] = {"device": dev, "epochs": len(vals)}
    tmp = sidecar(night).with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8), **arrays)
    tmp.rename(sidecar(night))
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    nights = args.only or sorted(p.stem for p in root().glob("Sub*.npz") if p.name.count(".") == 1)
    failed = 0
    for n in nights:
        if sidecar(n).exists():
            continue
        try:
            meta = fetch(n)
            print(f"ok {n} {sorted(meta['tracks'])}", flush=True)
        except Exception as exc:  # report and continue; rerun resumes
            failed += 1
            print(f"FAIL {n}: {exc}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
