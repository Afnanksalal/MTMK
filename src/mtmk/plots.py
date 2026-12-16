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


# MoE product groups (same catalog as deploy). Research experts stay visible but ship tasks are marked.
GROUP_COLORS = {
    "sleep": "#2c7fb8",
    "state": "#41ab5d",
    "trends": "#fe9929",
    "ecg": "#c51b8a",
    "metabolic": "#7a0177",
}
PARAM_BUDGET = 100_000
LATENCY_BUDGET_MS = 10.0


def _group_for_task(task: str) -> str:
    from .moe.groups import GROUPS

    for name, spec in GROUPS.items():
        if task in spec.tasks:
            return name
    return "other"


def _v2_export_rows() -> list[dict] | None:
    ex = _load("v2/export.json")
    if not ex:
        return None
    from .moe.groups import SHIP_TASKS

    ship = set(SHIP_TASKS)
    rows = []
    for task, row in ex.items():
        group = _group_for_task(task)
        rows.append(
            {
                "task": task,
                "group": group,
                "ship": task in ship,
                "params": int(row["params"]),
                "kib": row["bytes"] / 1024,
                "p50": float(row["latency_ms_p50"]),
                "p95": float(row["latency_ms_p95"]),
            }
        )
    rows.sort(key=lambda r: (list(GROUP_COLORS).index(r["group"]) if r["group"] in GROUP_COLORS else 99, r["task"]))
    return rows


def v2_edge_specs() -> Path | None:
    """Parameters, TFLite size, and 1-thread latency for every V2-Distill export, colored by MoE group."""
    rows = _v2_export_rows()
    if not rows:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    x = np.arange(len(rows))
    labels = [config.task_label(r["task"]) for r in rows]
    colors = [GROUP_COLORS.get(r["group"], NS) for r in rows]
    hatch = ["" if r["ship"] else "//" for r in rows]

    params = [r["params"] / 1000 for r in rows]
    kib = [r["kib"] for r in rows]
    p50 = [r["p50"] for r in rows]
    p95 = [r["p95"] for r in rows]

    for ax, vals, ylabel, budget in (
        (axes[0], params, "parameters (thousands)", PARAM_BUDGET / 1000),
        (axes[1], kib, "TFLite size (KiB)", None),
        (axes[2], p50, "median latency (ms, log)", LATENCY_BUDGET_MS),
    ):
        bars = ax.bar(x, vals, color=colors, edgecolor="black", lw=0.4)
        for bar, h in zip(bars, hatch, strict=True):
            bar.set_hatch(h)
        if budget is not None:
            ax.axhline(budget, color=SIG, lw=1.0, ls="--", label="D2 budget")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=6)

    axes[2].scatter(x, p95, color="black", s=10, zorder=3, label="p95")
    axes[2].set_yscale("log")
    axes[2].set_ylim(0.02, max(LATENCY_BUDGET_MS * 1.2, max(p95) * 1.4))
    axes[2].legend(frameon=False, fontsize=7, loc="upper left")

    from matplotlib.patches import Patch

    present = {r["group"] for r in rows}
    handles = [Patch(facecolor=GROUP_COLORS[g], edgecolor="black", label=g) for g in GROUP_COLORS if g in present]
    handles.append(Patch(facecolor="white", edgecolor="black", hatch="//", label="research (not shipped)"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.suptitle("V2-Distill edge exports by MoE group (1 CPU thread)", y=1.02)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return _save(fig, "v2_edge_specs.png")


def v2_edge_by_group() -> Path | None:
    """Per-group max parameters, total TFLite footprint, and slowest median latency (ship + research)."""
    rows = _v2_export_rows()
    if not rows:
        return None
    from collections import defaultdict

    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["group"]].append(r)
    groups = [g for g in GROUP_COLORS if g in by]
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.8))
    x = np.arange(len(groups))
    cols = [GROUP_COLORS[g] for g in groups]
    max_params = [max(r["params"] for r in by[g]) / 1000 for g in groups]
    sum_kib = [sum(r["kib"] for r in by[g]) for g in groups]
    max_p50 = [max(r["p50"] for r in by[g]) for g in groups]
    ship_p50 = [max((r["p50"] for r in by[g] if r["ship"]), default=float("nan")) for g in groups]

    axes[0].bar(x, max_params, color=cols, edgecolor="black", lw=0.4)
    axes[0].axhline(PARAM_BUDGET / 1000, color=SIG, lw=1.0, ls="--")
    axes[0].set_ylabel("max params / expert (k)")
    axes[0].set_title("Capacity", fontsize=9)

    axes[1].bar(x, sum_kib, color=cols, edgecolor="black", lw=0.4)
    axes[1].set_ylabel("sum of TFLite sizes (KiB)")
    axes[1].set_title("Footprint if all experts loaded", fontsize=9)

    # Log-scale bars hide the fast groups; markers keep every group readable.
    axes[2].scatter(x, max_p50, s=70, c=cols, edgecolors="black", lw=0.5, zorder=3, label="group max")
    axes[2].scatter(x, ship_p50, s=36, c="none", edgecolors="black", lw=1.2, marker="D", zorder=4, label="ship max")
    for xi, yi in zip(x, max_p50, strict=True):
        axes[2].vlines(xi, 0.02, yi, colors=NS, lw=1.0, zorder=1)
    axes[2].axhline(LATENCY_BUDGET_MS, color=SIG, lw=1.0, ls="--")
    axes[2].set_yscale("log")
    axes[2].set_ylim(0.02, LATENCY_BUDGET_MS * 1.2)
    axes[2].set_ylabel("max median latency (ms)")
    axes[2].set_title("Speed", fontsize=9)
    axes[2].legend(frameon=False, fontsize=7)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(groups)
    fig.suptitle("Edge budgets rolled up by MoE group", y=1.03)
    fig.tight_layout()
    return _save(fig, "v2_edge_by_group.png")


def v2_accuracy_by_group() -> Path | None:
    """V2-Distill full-coverage accuracy (cls) and MAE (reg), colored by MoE group."""
    from .moe.groups import SHIP_TASKS

    ship = set(SHIP_TASKS)
    cls_rows, reg_rows = [], []
    for task in config.task_names():
        result = _load(f"v2/{task}.json")
        if result is None:
            continue
        method = result["test"]["scenarios"]["full"]["methods"].get("V2-Distill")
        if method is None:
            continue
        group = _group_for_task(task)
        meta = {"task": task, "group": group, "ship": task in ship}
        if result["kind"] == "cls" and "acc" in method:
            cls_rows.append({**meta, "mean": method["acc"]["mean"], "ci": method["acc"]["ci"]})
        elif result["kind"] == "reg" and "mae" in method:
            reg_rows.append({**meta, "mean": method["mae"]["mean"], "ci": method["mae"]["ci"]})
    if not cls_rows and not reg_rows:
        return None

    def _order(rows: list[dict]) -> list[dict]:
        def key(r):
            order = list(GROUP_COLORS).index(r["group"]) if r["group"] in GROUP_COLORS else 99
            return order, r["task"]

        return sorted(rows, key=key)

    cls_rows, reg_rows = _order(cls_rows), _order(reg_rows)
    plt = _plt()
    n_panels = int(bool(cls_rows)) + int(bool(reg_rows))
    height = max(2.6, 0.28 * max(len(cls_rows), len(reg_rows), 1) + 1.0)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.2 * n_panels + 1.5, height))
    axes = list(np.atleast_1d(axes))

    def _panel(ax, rows, xlabel, title, xlim=None):
        y = np.arange(len(rows))[::-1]
        for yi, r in zip(y, rows, strict=True):
            col = GROUP_COLORS.get(r["group"], NS)
            ax.plot(r["ci"], [yi, yi], color=col, lw=1.6)
            marker = "o" if r["ship"] else "D"
            ax.plot(r["mean"], yi, marker, color=col, ms=5, markeredgecolor="black", markeredgewidth=0.4)
        ax.set_yticks(y)
        ax.set_yticklabels([config.task_label(r["task"]) for r in rows], fontsize=7)
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=9)
        if xlim:
            ax.set_xlim(*xlim)

    i = 0
    if cls_rows:
        _panel(
            axes[i],
            cls_rows,
            "accuracy (95% subject-bootstrap CI)",
            "Classification · V2-Distill",
            (0.5, 1.02),
        )
        i += 1
    if reg_rows:
        _panel(axes[i], reg_rows, "MAE (lower is better)", "Regression · V2-Distill")

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    present = {r["group"] for r in cls_rows + reg_rows}
    handles = [Patch(facecolor=GROUP_COLORS[g], edgecolor="black", label=g) for g in GROUP_COLORS if g in present]
    handles += [
        Line2D([], [], marker="o", color="black", lw=0, label="ship"),
        Line2D([], [], marker="D", color="black", lw=0, label="research"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=min(6, len(handles)),
        bbox_to_anchor=(0.5, -0.02),
        frameon=False,
    )
    fig.suptitle("Held-out full-coverage quality by MoE group", y=1.02)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return _save(fig, "v2_accuracy_by_group.png")


def v2_int8_comparison() -> Path | None:
    """Float32 vs int8 PTQ accuracy/MAE delta and size for every V2-Distill task."""
    ptq = _load("v2/ptq_int8.json")
    if not ptq:
        return None
    # Task config order when available; otherwise sorted keys.
    try:
        order = [t for t in config.task_names() if t in ptq]
    except Exception:
        order = sorted(ptq)
    if not order:
        return None

    plt = _plt()
    fig, (ax_delta, ax_size) = plt.subplots(1, 2, figsize=(max(8.5, 0.55 * len(order) + 3.5), 3.4))
    x = np.arange(len(order))
    deltas, colors = [], []
    for t in order:
        d = ptq[t]["delta_primary"]
        # Classification: Δacc (higher better). Regression: −Δmae so "up" still means better.
        if ptq[t]["primary_metric"] == "mae":
            d = -d
        deltas.append(d)
        colors.append(BETTER if d >= -0.01 else (NS if d >= -0.02 else SIG))

    ax_delta.bar(x, deltas, color=colors, edgecolor="black", lw=0.4)
    ax_delta.axhline(0, color="black", lw=0.8)
    ax_delta.axhline(-0.01, color=NS, lw=0.7, ls="--")
    labels = [config.task_label(t) for t in order]
    ax_delta.set_xticks(x)
    ax_delta.set_xticklabels(labels, rotation=55, ha="right", fontsize=7)
    ax_delta.set_ylabel("quality vs float32 (fold 0)\nΔacc or −ΔMAE")
    ax_delta.set_title("Int8 PTQ quality change", fontsize=9)
    for xi, d in enumerate(deltas):
        va = "bottom" if d >= 0 else "top"
        ax_delta.text(xi, d + (0.008 if d >= 0 else -0.012), f"{d:+.0%}", ha="center", va=va, fontsize=6)

    kib_f = [ptq[t]["bytes_float32"] / 1024 for t in order]
    kib_q = [ptq[t]["bytes_int8"] / 1024 for t in order]
    w = 0.38
    ax_size.bar(x - w / 2, kib_f, w, color=COLORS["C"], edgecolor="black", lw=0.4, label="float32")
    ax_size.bar(x + w / 2, kib_q, w, color="#fdae61", edgecolor="black", lw=0.4, label="int8 PTQ")
    ax_size.set_xticks(x)
    ax_size.set_xticklabels(labels, rotation=55, ha="right", fontsize=7)
    ax_size.set_ylabel("TFLite size (KiB)")
    ax_size.set_title("Footprint (~½ with int8)", fontsize=9)
    ax_size.legend(frameon=False, fontsize=7)

    from .quantize_v2 import PTQ_KEEP

    n_keep = sum(1 for t in order if t in PTQ_KEEP)
    fig.suptitle(
        f"V2-Distill int8 PTQ (fold 0): keep int8 for {n_keep} OK/soft tasks; others stay float32",
        y=1.02,
    )
    fig.tight_layout()
    return _save(fig, "v2_int8_comparison.png")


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
    "v2_edge_specs": v2_edge_specs,
    "v2_edge_by_group": v2_edge_by_group,
    "v2_accuracy_by_group": v2_accuracy_by_group,
    "v2_int8_comparison": v2_int8_comparison,
}


def render(names: list[str] | None = None) -> dict[str, str | None]:
    out = {}
    for name in names or list(FIGURES):
        path = FIGURES[name]()
        out[name] = (str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)) if path else None
        if path is None:
            log.warning("%s skipped: its results file is missing", name)
    return out
