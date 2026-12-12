#!/usr/bin/env python3
"""Check that data/ matches datasets/AUDIT.md and configs/. Read-only, stdlib only.
Exit 1 if any expectation fails."""
import csv, glob, json, os, sys, zipfile

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.path.join(R, "data")
bad = []


def check(name, got, want):
    ok = got == want
    print(("ok   " if ok else "FAIL ") + f"{name}: {got}" + ("" if ok else f" (expected {want})"))
    if not ok:
        bad.append(name)


def n(pat):
    return len(glob.glob(os.path.join(D, pat)))


cfg = json.load(open(os.path.join(R, "configs/datasets.json")))
schema = json.load(open(os.path.join(R, "configs/schema.json")))
check("schema forbids thyroid head", "thyroid" in schema["heads"], False)
check("schema head shapes", {k: v["shape"] for k, v in schema["heads"].items()},
      {"E1": [120, 8], "E2": [24, 7], "E3": [30, 1], "E4": [168, 6]})
for k, v in schema["heads"].items():
    check(f"{k} slots == last dim", len(v["slots"]), v["shape"][1])
for name, c in cfg.items():
    check(f"{name} verified marker", os.path.isfile(os.path.join(R, c["path"], ".verified")), True)
check("nhanes XPT files", n("nhanes/*.XPT"), 6)
check("nhanes-labs XPT files", n("nhanes-labs/*.XPT"), 8)
check("mitdb records", n("mitdb/[0-9][0-9][0-9].hea"), 48)
check("bidmc records", n("bidmc/bidmc[0-9][0-9].hea"), 53)
z = zipfile.ZipFile(os.path.join(D, "cinc2017/training2017.zip"))
check("cinc2017 recordings", sum(x.endswith(".mat") for x in z.namelist()), 8528)
for sub in ("heart_rate", "motion", "steps", "labels"):
    check(f"sleepaccel {sub}", n(f"sleepaccel/{sub}/*.txt"), 31)
check("wesad subjects", n("wesad/S*/S*.pkl"), 15)
check("ppg-dalia subjects", n("ppg-dalia/S*/S*.pkl"), 15)
check("sleep-edfx cassette PSG", n("sleep-edfx/sleep-cassette/*PSG.edf"), 153)
check("sleep-edfx cassette hypnograms", n("sleep-edfx/sleep-cassette/*Hypnogram.edf"), 153)
check("sleep-edfx telemetry PSG", n("sleep-edfx/sleep-telemetry/*PSG.edf"), 44)
check("sleep-edfx telemetry hypnograms", n("sleep-edfx/sleep-telemetry/*Hypnogram.edf"), 44)
check("ptb-xl rows", sum(1 for _ in csv.DictReader(open(os.path.join(D, "ptb-xl/ptbxl_database.csv")))), 21799)
check("capture24 participants", n("capture24/P*.csv.gz"), 151)
check("STATUS lines", sum(1 for l in open(os.path.join(D, "STATUS.txt")) if l.strip()), len(cfg))
check("no FAIL markers", n(".status/*.fail"), 0)
check("no leftover .partial", os.path.isdir(os.path.join(D, ".partial")), False)
sys.exit(1 if bad else 0)
