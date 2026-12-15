"""Figures for the paper and the docs, drawn only from the committed ``results/`` JSON.

``mtmk plots`` writes PNG files to ``docs/figures/``. Nothing here reads data or model
outputs, so every figure can be regenerated from a fresh clone. A figure whose source file
is missing is skipped and reported, never drawn from partial numbers.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import config
from .paths import RESULTS, ROOT

log = logging.getLogger(__name__)
OUT = ROOT / "docs" / "figures"
DPI = 150
METHOD_ORDER = ("A", "B", "C", "C-ens", "CCD")
COLORS = {
    "A": "#9e9e9e",
    "B": "#6baed6",
    "C": "#08519c",
    "C-ens": "#31a354",
    "CCD": "#e6550d",
    "CCD2": "#e6550d",
}
SIG = "#c0392b"
NS = "#7f8c8d"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 10,
            "figure.dpi": DPI,
        }
    )
    return plt


def _load(rel: str) -> dict | None:
    p = RESULTS / rel
    return json.loads(p.read_text()) if p.exists() else None


def _save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, bbox_inches="tight", dpi=DPI, metadata={"Software": None})
    _plt().close(fig)
    return path


BETTER = "#1a9850"


SCENARIOS = ("full", "chan75", "chan50", "chan25", "limb6", "leadI", "block", "stale", "quant")


def _scenario_order(names) -> list[str]:
    return sorted(names, key=lambda n: SCENARIOS.index(n) if n in SCENARIOS else len(SCENARIOS))


def _forest(ax, labels, est, lo, hi, good, ref=0.0, min_effect=None, xlabel=""):
    """Significant estimates are green when above ``ref`` (method better), red when below."""
    y = np.arange(len(labels))[::-1]
    for yi, e, a, b, g in zip(y, est, lo, hi, good, strict=True):
        col = (BETTER if e > ref else SIG) if g else NS
        ax.plot([a, b], [yi, yi], color=col, lw=1.4)
        ax.plot(e, yi, "o", color=col, ms=4)
    ax.axvline(ref, color="black", lw=0.8)
    if min_effect is not None:
        ax.axvline(min_effect, color=BETTER, lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel(xlabel)


# ---------------------------------------------------------------- figures


def ccd1_family() -> Path | None:
    fam = _load("primary_family.json")
    if not fam:
        return None
    plt = _plt()
    keys = list(fam)
    # positive = CCD better (lower AURC)
    est = np.array([-fam[k]["diff"] for k in keys])
    lo = np.array([-fam[k]["ci"][1] for k in keys])
    hi = np.array([-fam[k]["ci"][0] for k in keys])
    sig = np.array([fam[k]["p_holm"] < 0.05 for k in keys])
    fig, ax = plt.subplots(figsize=(6.2, 0.19 * len(keys) + 1.0))
    _forest(ax, keys, est, lo, hi, sig, xlabel="AURC(C) - AURC(CCD v1)   (> 0: CCD v1 better)")
    better, worse = int(((est > 0) & sig).sum()), int(((est < 0) & sig).sum())
    ax.set_title(
        f"CCD v1 primary family: {better} better, {worse} worse, {len(keys) - better - worse} not different (Holm)"
    )
    return _save(fig, "ccd1_primary_family.png")


def ccd2_primary() -> Path | None:
    p = _load("ccd2/primary.json")
    if not p:
        return None
    plt = _plt()
    keys = list(p["tests"])
    t = p["tests"]
    fig, ax = plt.subplots(figsize=(6.0, 2.2))
    _forest(
        ax,
        [k.replace("ECG12/", "") for k in keys],
        [t[k]["gain"] for k in keys],
        [t[k]["ci"][0] for k in keys],
        [t[k]["ci"][1] for k in keys],
        [t[k]["success"] for k in keys],
        min_effect=p["min_effect"],
        xlabel="AURC(C) - AURC(CCD v2)   (> 0: CCD v2 better; dashed: pre-registered minimum)",
    )
    n = sum(t[k]["success"] for k in keys)
    ax.set_title(f"CCD v2 confirmation, simulated faults: {n} of {len(keys)} tests pass")
    return _save(fig, "ccd2_primary.png")


def ccd2_real() -> Path | None:
    ev = _load("ccd2_real/evaluation.json")
    if not ev:
        return None
    plt = _plt()
    panels = []
    for set_key, s in ev["sets"].items():
        for cname, row in s["contrasts"].items():
            if cname.endswith("/all"):
                panels.append((f"{set_key.split('/')[1]}: {cname[:-4].replace('_', ' ')}", row))
    methods = ["C", "C-mcd", "C-TTME", "CCD-v1", "CCD2", "C-P(noisy)", "missing-fraction"]
    # One row per method in every panel, so rows line up; a method a set lacks is marked n/a.
    ms = [m for m in methods if any(m in row["auroc"] for _, row in panels)]
    reference = ("C-P(noisy)", "missing-fraction")
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 2.8))
    y = np.arange(len(ms))[::-1]
    for i, (ax, (title, row)) in enumerate(zip(np.atleast_1d(axes), panels, strict=True)):
        for yi, m in zip(y, ms, strict=True):
            v = row["auroc"].get(m)
            if v is None:
                ax.text(0.32, yi, "n/a", va="center", fontsize=7, color=NS)
                continue
            col = "#636363" if m in reference else COLORS.get(m, "#bdbdbd")
            ax.barh(yi, v, color=col)
            ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=7)
        ax.axvline(0.5, color="black", lw=0.8, ls=":")
        ax.set_yticks(y)
        ax.set_yticklabels(ms if i == 0 else [])
        ax.set_xlim(0.3, 1.0)
        ax.set_xlabel("AUROC, faulty grade first")
        ax.set_title(f"{title}\n(faulty {row['n_positive']}, clean {row['n_negative']})", fontsize=8)
    prim = ev["primary"]["tests"]
    n = sum(v["success"] for v in prim.values())
    fig.suptitle(f"CCD v2 on real sensor faults: {n} of {len(prim)} pre-registered tests pass", y=1.04)
    return _save(fig, "ccd2_real_faults.png")


def aurc_by_scenario() -> Path | None:
    tasks = [t for t in config.task_names() if (RESULTS / f"{t}.json").exists()]
    if not tasks:
        return None
    plt = _plt()
    cols = 4
    rows = int(np.ceil(len(tasks) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, t in zip(axes, tasks, strict=False):
        sc = json.loads((RESULTS / f"{t}.json").read_text())["test"]["scenarios"]
        names = list(sc)
        x = np.arange(len(names))
        for m in METHOD_ORDER:
            if all(m in sc[s]["methods"] for s in names):
                v = [sc[s]["methods"][m]["aurc"]["mean"] for s in names]
                ax.plot(x, v, "-o", ms=2.5, lw=1.1, color=COLORS[m], label=m)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
        ax.set_title(t)
        ax.set_ylabel("AURC (lower is better)", fontsize=7)
    for ax in axes[len(tasks) :]:
        ax.axis("off")
    from matplotlib.lines import Line2D

    seen = {lab for ax in axes for lab in ax.get_legend_handles_labels()[1]}
    handles = [Line2D([], [], color=COLORS[m], marker="o", ms=3, label=m) for m in METHOD_ORDER if m in seen]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Selective risk by missingness scenario (held-out subjects)", y=1.0)
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    return _save(fig, "aurc_by_scenario.png")


def full_coverage() -> Path | None:
    tasks = [t for t in config.task_names() if (RESULTS / f"{t}.json").exists()]
    rows = []
    for t in tasks:
        r = json.loads((RESULTS / f"{t}.json").read_text())
        c = r["test"]["scenarios"]["full"]["methods"]["C"]
        if "acc" in c:
            rows.append((t, c["acc"]["mean"], c["acc"]["ci"], "accuracy"))
    if not rows:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.0, 0.32 * len(rows) + 0.8))
    y = np.arange(len(rows))[::-1]
    for yi, (_, m, ci, _) in zip(y, rows, strict=True):
        ax.plot(ci, [yi, yi], color=COLORS["C"], lw=1.6)
        ax.plot(m, yi, "o", color=COLORS["C"], ms=4)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("accuracy of C at full coverage (95% subject-bootstrap CI)")
    ax.set_title("Mask-aware model C, classification tasks")
    return _save(fig, "full_coverage_accuracy.png")


def pooling() -> Path | None:
    pool = _load("pooling.json")
    if not pool:
        return None
    plt = _plt()
    panels = [(pair, ds, row) for pair, r in pool.items() for ds, row in r["shared"].items()]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 2.6), sharey=True)
    for ax, (pair, ds, row) in zip(np.atleast_1d(axes), panels, strict=True):
        names = _scenario_order(row["scenarios"])
        cell = [row["scenarios"][s]["C"]["diff_acc"] for s in names]
        y = np.arange(len(names))[::-1]
        for yi, c in zip(y, cell, strict=True):
            sig = c["ci"][0] > 0 or c["ci"][1] < 0
            col = (BETTER if c["value"] > 0 else SIG) if sig else NS
            ax.plot(c["ci"], [yi, yi], color=col, lw=1.4)
            ax.plot(c["value"], yi, "o", color=col, ms=4)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.set_xlabel("accuracy, pooled - base (C)")
        ax.set_title(f"{ds} ({row['windows']} windows)\n{pair}", fontsize=8)
    fig.suptitle("Does pooling new datasets help the original ones? (identical windows)", y=1.05)
    return _save(fig, "pooling.png")


def edge_export() -> Path | None:
    ex = _load("export.json")
    if not ex:
        return None
    plt = _plt()
    tasks = list(ex)
    kb = [ex[t]["bytes"] / 1024 for t in tasks]
    p50 = [ex[t]["latency_ms_p50"] for t in tasks]
    p95 = [ex[t]["latency_ms_p95"] for t in tasks]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 2.4))
    x = np.arange(len(tasks))
    a1.bar(x, kb, color=COLORS["C"])
    a1.set_ylabel("TFLite size (KB)")
    a2.bar(x, p50, color=COLORS["C"], label="median")
    a2.scatter(x, p95, color="black", s=8, zorder=3, label="p95")
    a2.set_yscale("log")
    a2.set_ylabel("latency, 1 CPU thread (ms, log)")
    a2.legend(frameon=False, fontsize=7)
    for a in (a1, a2):
        a.set_xticks(x)
        a.set_xticklabels(tasks, rotation=45, ha="right", fontsize=7)
    fig.suptitle("Edge deployment of the exported models", y=1.02)
    fig.tight_layout()
    return _save(fig, "edge_export.png")


def _v2_delta(name, pairs, metric, xlabel):
    tasks = []
    for task in config.task_names():
        result = _load(f"v2/{task}.json")
        if result is None or (metric == "acc" and result["kind"] != "cls"):
            continue
        full = result["test"]["scenarios"]["full"]["comparisons"]
        tasks.append((task, full))
    if not tasks:
        return None
    rows = [
        (task, comparison, full[comparison][metric])
        for task, full in tasks
        for comparison in pairs
        if comparison in full
    ]
    if not rows:
        return None
    fig, ax = _plt().subplots(figsize=(8, max(2.2, 0.25 * len(rows) + 1.0)))
    for y, (_, _, item) in enumerate(reversed(rows)):
        lo, hi = item["ci"]
        point = item["diff"]
        improve = point > 0 if metric == "acc" else point < 0
        color = NS if lo <= 0 <= hi else (BETTER if improve else SIG)
        ax.plot([lo, hi], [y, y], color=color)
        ax.plot(point, y, "o", color=color, ms=4)
    ax.set_yticks(range(len(rows)), [f"{task}   {comparison}" for task, comparison, _ in reversed(rows)])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(xlabel)
    fig.tight_layout()
    return _save(fig, f"{name}.png")


def v2_vs_v1_accuracy() -> Path | None:
    return _v2_delta("v2_vs_v1_accuracy", ("V2-Distill - C",), "acc", "Paired accuracy difference at full input")


def v2_ablation_ladder() -> Path | None:
    return _v2_delta(
        "v2_ablation_ladder",
        ("V2-Distill - V2-Raw", "V2-Causal - V2-Distill", "V2-Seq - V2-Distill"),
        "acc",
        "Paired accuracy difference at full input",
    )


def v2_aurc_gain() -> Path | None:
    return _v2_delta(
        "v2_aurc_gain", ("V2-Distill - C",), "aurc", "Paired AURC difference at full input (lower is better)"
    )


def v2_teacher_edge_gap() -> Path | None:
    return _v2_delta(
        "v2_teacher_edge_gap",
        ("T-Unc - V2-Distill",),
        "aurc",
        "Teacher minus distilled edge AURC at full input",
    )


FIGURES: dict[str, Callable[[], Path | None]] = {
    "ccd1_primary_family": ccd1_family,
    "ccd2_primary": ccd2_primary,
    "ccd2_real_faults": ccd2_real,
    "aurc_by_scenario": aurc_by_scenario,
    "full_coverage_accuracy": full_coverage,
    "pooling": pooling,
    "edge_export": edge_export,
    "v2_vs_v1_accuracy": v2_vs_v1_accuracy,
    "v2_ablation_ladder": v2_ablation_ladder,
    "v2_aurc_gain": v2_aurc_gain,
    "v2_teacher_edge_gap": v2_teacher_edge_gap,
}


def render(names: list[str] | None = None) -> dict[str, str | None]:
    out = {}
    for name in names or list(FIGURES):
        path = FIGURES[name]()
        out[name] = (str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)) if path else None
        if path is None:
            log.warning("%s skipped: its results file is missing", name)
    return out
