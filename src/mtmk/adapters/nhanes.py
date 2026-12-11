"""NHANES PAXHR (hourly MIMS) + labs -> E3 [30, 1] and E4 [168, 6] samples.

activity is MIMS per valid minute (PAXMTSH / PAXVMH), unit_tag=mims, not g.
Hours with PAXVMH == 0 are NaN. sleep_duration is the CDC algorithm's sleep wear
minutes per hour / 60 (unit_tag=algo, not PSG). rmssd, rhr, skin_temp, circadian
are not measured and stay NaN.

E3: daily trend score = sum(PAXMTSH) / sum(PAXVMH) over valid hours of a day; a day
needs >= 600 valid minutes. The days are right-aligned in 30 slots, the rest NaN.
Label: LBXGH >= 5.7 (HbA1c group), adults only. Population-level label, not a diagnosis.

E4: first 168 hourly rows as input; target = mean of the next 24 rows per channel.
"""
import numpy as np
import pandas as pd

from ..schema import DATA, HEADS, blank, slots

CYCLES = {"G": "nhanes_2011", "H": "nhanes_2013"}
MIN_DAY_MIN = 600
MIN_DAYS = 3
HBA1C_CUT = 5.7


def _load(cycle):
    px = pd.read_sas(f"{DATA}/nhanes/PAXHR_{cycle}.XPT", format="xport", encoding="latin1")
    px["SEQN"] = px["SEQN"].astype(int)
    for c in ("PAXMTSH", "PAXVMH", "PAXSWMH"):
        px[c] = px[c].astype(float)
        px.loc[px[c].abs() < 1e-30, c] = 0.0     # SAS missing-zero encoding
    return px


def _adults_with_hba1c(cycle):
    demo = pd.read_sas(f"{DATA}/nhanes/DEMO_{cycle}.XPT", format="xport")
    ghb = pd.read_sas(f"{DATA}/nhanes-labs/GHB_{cycle}.XPT", format="xport")
    d = demo[["SEQN", "RIDAGEYR"]].merge(ghb, on="SEQN")
    d = d[(d.RIDAGEYR >= 18) & d.LBXGH.notna()]
    return {int(s): float(v) for s, v in zip(d.SEQN, d.LBXGH)}


def e3_samples(cycle):
    lab = _adults_with_hba1c(cycle)
    px = _load(cycle)
    px = px[px.SEQN.isin(lab)]
    out = []
    for seqn, g in px.groupby("SEQN"):
        x = blank("E3", HEADS["E3"]["shape"][0])
        days = []
        for day, gd in g.groupby("PAXDAYH"):
            vm = gd.PAXVMH.sum()
            days.append((int(day), gd.PAXMTSH.sum() / vm if vm >= MIN_DAY_MIN else np.nan))
        days.sort()
        days = days[-30:]
        for i, (_, v) in enumerate(days):
            x[30 - len(days) + i, 0] = v
        if np.isfinite(x).sum() < MIN_DAYS:
            continue
        out.append((int(seqn), x, int(lab[seqn] >= HBA1C_CUT), lab[seqn]))
    return out


def e4_samples(cycle):
    lab = _adults_with_hba1c(cycle)           # same adult population; label unused for E4
    px = _load(cycle)
    px = px[px.SEQN.isin(lab)]
    T = HEADS["E4"]["shape"][0]
    ia, isl = slots("E4").index("activity"), slots("E4").index("sleep_duration")
    out = []
    for seqn, g in px.groupby("SEQN", sort=True):
        if len(g) < T + 24:
            continue
        vm = g.PAXVMH.values
        act = np.where(vm > 0, g.PAXMTSH.values / np.maximum(vm, 1), np.nan)
        slp = np.where(vm > 0, g.PAXSWMH.values / 60.0, np.nan)
        full = blank("E4", T + 24)
        full[:, ia], full[:, isl] = act[:T + 24], slp[:T + 24]
        x, nxt = full[:T], full[T:T + 24]
        y = np.full(len(slots("E4")), np.nan, dtype=np.float32)
        for j in (ia, isl):
            if np.isfinite(nxt[:, j]).sum() >= 12:
                y[j] = np.nanmean(nxt[:, j])
        if np.isfinite(x[:, ia]).mean() < 0.5 or not np.isfinite(y[ia]):
            continue
        out.append((int(seqn), x, y))
    return out
