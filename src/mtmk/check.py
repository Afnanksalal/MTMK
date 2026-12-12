"""Check data/ against configs/datasets.json: verified markers, expected file counts,
the download status file, no failed or partial downloads."""

from __future__ import annotations

import json

from .paths import CONFIGS, DATA, ROOT


def check_data(verbose: bool = True) -> int:
    cfg = json.loads((CONFIGS / "datasets.json").read_text())
    bad = []

    def report(name, ok, got, want=None):
        if verbose:
            print(
                ("ok   " if ok else "FAIL ") + f"{name}: {got}" + ("" if ok or want is None else f" (expected {want})")
            )
        if not ok:
            bad.append(name)

    for ds, c in cfg.items():
        root = ROOT / c["path"]
        report(f"{ds} verified marker", (root / ".verified").is_file(), (root / ".verified").is_file(), True)
        for pattern, n in c.get("expect", {}).items():
            got = len(list(root.glob(pattern)))
            report(f"{ds} {pattern}", got == n, got, n)
    status = DATA / "STATUS.txt"
    lines = [ln for ln in status.read_text().splitlines() if ln.strip()] if status.exists() else []
    report("STATUS.txt has a line per dataset", {ln.split()[0] for ln in lines} >= set(cfg), len(lines), len(cfg))
    report("no failed downloads", not list((DATA / ".status").glob("*.fail")), "none")
    report("no partial downloads", not (DATA / ".partial").exists(), "none")
    return 1 if bad else 0
