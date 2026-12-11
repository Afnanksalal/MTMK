#!/usr/bin/env python3
"""Read-only facts probe used to write datasets/AUDIT.md.

Reads headers, label columns and file counts only. It does not build features,
train, or impute anything. Usage: audit_probe.py <dataset> [...]
"""
import collections, csv, glob, gzip, os, pickle, re, sys, zipfile

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def p(*a):
    print(*a, flush=True)


def nhanes():
    import pandas as pd
    for f in ["DEMO_G", "DEMO_H", "PAXHD_G", "PAXHD_H", "PAXHR_G", "PAXHR_H"]:
        df = pd.read_sas(f"{D}/nhanes/{f}.XPT", format="xport", encoding="latin1")
        p(f, df.shape, "SEQN unique:", df["SEQN"].nunique())
        p("  cols:", list(df.columns)[:40])
        if f.startswith("PAXHR"):
            p(df.head(3).to_string(max_cols=20))
            for c in df.columns:
                if c.startswith("PAXM") or c.startswith("PAXQFM"):
                    pass
            for c in [c for c in df.columns if c in ("PAXSTAT", "PAXFTIME", "PAXLQMD", "PAXMTSH", "PAXPREDM")]:
                p("  ", c, df[c].value_counts(dropna=False).head(6).to_dict() if df[c].nunique() < 20 else df[c].describe().to_dict())
            p("  hours/subject:", df.groupby("SEQN").size().describe().to_dict())
            miss = {c: float(df[c].isna().mean()) for c in df.columns if df[c].dtype.kind == "f"}
            p("  NaN frac:", {k: round(v, 3) for k, v in miss.items()})
        if f.startswith("DEMO"):
            p("  age range:", df["RIDAGEYR"].min(), df["RIDAGEYR"].max())


def wesad():
    subs = sorted(glob.glob(f"{D}/wesad/S*"))
    p("subjects:", [os.path.basename(s) for s in subs])
    s = subs[0]
    name = os.path.basename(s)
    with open(f"{s}/{name}.pkl", "rb") as fh:
        d = pickle.load(fh, encoding="latin1")
    p("pkl keys:", list(d.keys()))
    for dev in d["signal"]:
        for k, v in d["signal"][dev].items():
            p(" ", dev, k, v.shape, v.dtype)
    import numpy as np
    lab = d["label"]
    p("label:", lab.shape, dict(zip(*[x.tolist() for x in np.unique(lab, return_counts=True)])))
    with zipfile.ZipFile(f"{s}/{name}_E4_Data.zip") as z:
        p("E4 zip:", z.namelist())
        for n in ("BVP.csv", "EDA.csv", "TEMP.csv", "ACC.csv", "HR.csv"):
            if n in z.namelist():
                head = z.read(n).decode().splitlines()[:3]
                p(" ", n, "t0,fs rows:", head[:2])
    p(open(f"{s}/{name}_respiban.txt").read(600))


def sleepaccel():
    import statistics
    ids = sorted(os.path.basename(f).split("_")[0] for f in glob.glob(f"{D}/sleepaccel/labels/*"))
    p("subjects:", len(ids))
    cnt = collections.Counter()
    nepochs = 0
    for i in ids:
        for line in open(f"{D}/sleepaccel/labels/{i}_labeled_sleep.txt"):
            t, l = line.split()
            cnt[l] += 1
            nepochs += 1
    p("label epochs (30 s):", nepochs, dict(cnt))
    i = ids[0]
    for sub, suffix in (("heart_rate", "heartrate"), ("motion", "acceleration"), ("steps", "steps")):
        f = f"{D}/sleepaccel/{sub}/{i}_{suffix}.txt"
        ls = open(f).read().splitlines()
        p(sub, "lines", len(ls), "first:", ls[:2])
    nights_hr = [sum(1 for _ in open(f)) for f in glob.glob(f"{D}/sleepaccel/heart_rate/*")]
    p("hr lines per subject median:", statistics.median(nights_hr))


def capture24():
    meta = list(csv.DictReader(open(f"{D}/capture24/metadata.csv")))
    p("participants:", len(meta), collections.Counter(r["sex"] for r in meta), collections.Counter(r["age"] for r in meta))
    ann = list(csv.DictReader(open(f"{D}/capture24/annotation-label-dictionary.csv")))
    p("annotation strings:", len(ann))
    for col in ("label:WillettsSpecific2018", "label:Walmsley2020"):
        p(col, sorted({r[col] for r in ann}))
    f = f"{D}/capture24/P001.csv.gz"
    n, t = 0, []
    with gzip.open(f, "rt") as fh:
        r = csv.reader(fh)
        hdr = next(r)
        for row in r:
            if n < 3:
                t.append(row[0])
            n += 1
    p("P001 header", hdr, "rows", n, "first times", t)


def cinc2017():
    z = zipfile.ZipFile(f"{D}/cinc2017/training2017.zip")
    names = z.namelist()
    p("training zip hea:", sum(n.endswith(".hea") for n in names), "mat:", sum(n.endswith(".mat") for n in names))
    p(z.read("training2017/A00001.hea").decode())


def physionet_hdr(name, rec):
    p(open(f"{D}/{name}/{rec}.hea").read().splitlines()[:8])


def bidmc():
    rec = sorted(glob.glob(f"{D}/bidmc/bidmc[0-9][0-9].hea"))
    p("records:", len(rec))
    p(open(f"{D}/bidmc/bidmc01.hea").read())
    p(open(f"{D}/bidmc/bidmc01n.hea").read()[:400])
    p(open(f"{D}/bidmc/RECORDS").read()[:80])
    p(open(f"{D}/bidmc/LICENSE").read()[:300])


def mitdb():
    rec = sorted(glob.glob(f"{D}/mitdb/[0-9][0-9][0-9].hea"))
    p("records:", len(rec))
    p(open(f"{D}/mitdb/LICENSE").read()[:300])


if __name__ == "__main__":
    for a in sys.argv[1:]:
        p("=" * 20, a)
        globals()[a]()
