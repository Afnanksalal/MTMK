#!/usr/bin/env python3
"""Cut a resumed CSV download back to its last provably good row.

When two writers appended to the same part file, the file holds interleaved byte ranges:
the first column (a strictly increasing time stamp) jumps backwards or a row gets the wrong
number of fields. This tool finds the first such row and truncates the file at the start of
the row before it, so a byte-range resume continues from correct data. A file that matches
its checksum is never touched; a complete file that fails it is cut and renamed to
``<name>.part`` so ``fetch_one.sh`` resumes it. The publisher checksum still decides at the
end; this only avoids refetching the correct prefix.

Usage: repair_csv_part.py <checksum-file> <dir>   (checksum file: "<sha256> <relpath>")
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def good_prefix(path: Path) -> tuple[int, int]:
    """-> (byte length of the good prefix, number of good data rows)."""
    with path.open("rb") as f:
        header = f.readline()
        n_fields = header.count(b",") + 1
        offset = len(header)
        prev = None
        rows = 0
        row_start = offset
        for line in f:
            if not line.endswith(b"\n"):
                break  # trailing partial row: keep it out of the check, resume handles it
            fields = line.split(b",")
            try:
                t = float(fields[0])
            except ValueError:
                t = None
            if len(fields) != n_fields or t is None or (prev is not None and t <= prev):
                # the corruption starts somewhere in this row or at the end of the previous one
                return row_start, rows
            prev = t
            row_start = offset
            offset += len(line)
            rows += 1
        return offset, rows


def main() -> int:
    sums, root = Path(sys.argv[1]), Path(sys.argv[2])
    expected = {}
    for line in sums.read_text().splitlines():
        h, _, rel = line.partition(" ")
        expected[rel.strip()] = h
    for rel, h in sorted(expected.items()):
        done, part = root / rel, root / f"{rel}.part"
        if done.exists():
            if sha256(done) == h:
                continue
            target = done
        elif part.exists():
            target = part
        else:
            continue
        if not rel.endswith(".csv"):
            print(f"{rel}: not a CSV, removing the unverified copy")
            target.unlink()
            continue
        size = target.stat().st_size
        keep, rows = good_prefix(target)
        with target.open("r+b") as f:
            f.truncate(keep)
        if target == done:
            done.rename(part)
        print(f"{rel}: kept {keep}/{size} bytes ({rows} rows){' [was complete]' if target == done else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
