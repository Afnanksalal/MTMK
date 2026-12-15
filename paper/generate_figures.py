"""Generate manuscript figures and tables from the public MTMK aggregates."""

import json
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

PAPER = Path(__file__).resolve().parent
RESULTS = PAPER.parent / "results"
FIGURES = PAPER / "figures"
TASKS = ("E1", "E1eeg", "E1multi", "E2", "E2multi", "E2act", "E2cap", "E3", "ECG1", "ECG12", "E4", "E4fit")
BLUE, TEAL, GRAY = "#285c96", "#167966", "#506070"
plt.rcParams.update(
    {
        "font.size": 8,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def load(path):
    return json.loads((RESULTS / path).read_text())


def save(fig, name):
    fig.savefig(
        FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=0.05, metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


def pipeline():
    fig, ax = plt.subplots(figsize=(7.15, 2.25))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.04, top=0.98)
    ax.set(xlim=(0, 10), ylim=(0, 3.6))
    ax.axis("off")
    columns = (0.12, 3.62, 7.12)
    width, height = 2.76, 0.70
    labels = []

    def box(x, y, title, subtitle, color):
        patch = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0,rounding_size=.07",
            edgecolor=color,
            facecolor="white",
            linewidth=1.05,
        )
        ax.add_patch(patch)
        center = x + width / 2
        heading = ax.text(center, y + 0.47, title, va="center", ha="center", weight="bold")
        detail = ax.text(center, y + 0.22, subtitle, va="center", ha="center")
        labels.append((patch, heading, detail))

    def arrows(y):
        for start, end in pairwise(columns):
            ax.annotate(
                "",
                (end - 0.05, y),
                (start + width + 0.05, y),
                arrowprops={"arrowstyle": "->", "color": GRAY, "shrinkA": 0, "shrinkB": 0},
            )

    ax.text(columns[0], 3.37, "Training fold", color=BLUE, weight="bold", fontsize=9)
    training = (
        ("Training windows", "Values and sensor mask"),
        ("Teacher models", "Targets from original inputs"),
        ("Compact student", "Labels and teacher targets"),
    )
    for x, (title, subtitle) in zip(columns, training):
        box(x, 2.48, title, subtitle, BLUE)
    arrows(2.83)
    first, _, last = (x + width / 2 for x in columns)
    ax.plot([first, first, last], [2.48, 2.13, 2.13], color=BLUE, linewidth=0.9)
    ax.annotate(
        "", (last, 2.45), (last, 2.13), arrowprops={"arrowstyle": "->", "color": BLUE, "shrinkA": 0, "shrinkB": 0}
    )
    ax.text(5, 1.94, "Corrupted training inputs", ha="center", va="center", color=BLUE)

    ax.text(columns[0], 1.38, "Held-out evaluation with the exported student", color=TEAL, weight="bold", fontsize=9)
    inference = (
        ("Test window", "Values and sensor mask"),
        ("Exported student", "Conditioning and prediction"),
        ("Prediction and confidence", "Task error and selective risk"),
    )
    for x, (title, subtitle) in zip(columns, inference):
        box(x, 0.48, title, subtitle, TEAL)
    arrows(0.83)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for patch, *texts in labels:
        frame = patch.get_window_extent(renderer).padded(-3)
        for item in texts:
            bounds = item.get_window_extent(renderer)
            if not (frame.contains(bounds.x0, bounds.y0) and frame.contains(bounds.x1, bounds.y1)):
                raise ValueError(f"Pipeline label does not fit: {item.get_text()}")
    save(fig, "pipeline")


def block_effects(results):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.15, 3.0), gridspec_kw={"width_ratios": [1.45, 1]})
    for ax, names, metric, scale, label in (
        (a, TASKS[:10], "acc", 100, "Accuracy change (percentage points)"),
        (b, TASKS[10:], "mae", 1, "MAE change (scaled units)"),
    ):
        for i, name in enumerate(names):
            for j, (scenario, color, marker) in enumerate((("full", GRAY, "o"), ("block", BLUE, "s"))):
                entry = results[name]["test"]["scenarios"][scenario]["comparisons"]["V2-Distill - C"][metric]
                point, (lo, hi) = entry["diff"], entry["ci"]
                yy = i + (-0.15 if j == 0 else 0.15)
                ax.plot([lo * scale, hi * scale], [yy, yy], color=color, linewidth=1.15)
                ax.plot(
                    point * scale,
                    yy,
                    color=color,
                    marker=marker,
                    markersize=3.4,
                    linestyle="none",
                    label=scenario.capitalize() if i == 0 else None,
                )
        ax.axvline(0, color="#9ca3af", linewidth=0.8, linestyle="--")
        ax.set_yticks(range(len(names)), names)
        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.grid(axis="x", color="#e4e9ef", linewidth=0.6)
    a.legend(loc="lower right", frameon=False, fontsize=7)
    b.set_ylim(1.65, -0.65)
    fig.subplots_adjust(wspace=0.46)
    save(fig, "paired_effects")


def failure_modes(real_v2):
    cases = (
        ("CinC 2011\nunacceptable", "cinc2011", "unacceptable_vs_acceptable/all", "missing-fraction"),
        ("Noise Holter\nheavy noise", "noise-holter", "N2_vs_clean/all", "V2-Distill-P(noisy)"),
        ("Noise Holter\nlight noise", "noise-holter", "N1_vs_clean/all", "V2-Distill-P(noisy)"),
    )
    fig, ax = plt.subplots(figsize=(3.48, 2.35))
    methods = ("C", "CCD2", "V2-Distill", "reference")
    for i, (label, color, marker) in enumerate(zip(methods, (GRAY, TEAL, BLUE, "#945a20"), ("o", "^", "s", "D"))):
        points = [
            real_v2["real_faults"][data][split]["auroc"][ref if label == "reference" else label]
            for _, data, split, ref in cases
        ]
        ax.plot(
            np.arange(3) + (i - 1.5) * 0.10,
            points,
            marker=marker,
            color=color,
            markersize=4,
            linestyle="none",
            label={"C": "Frozen C", "CCD2": "CCD v2", "V2-Distill": "MTMK v2", "reference": "Reference score"}[label],
        )
    ax.axhline(0.5, color="#9ca3af", linestyle="--", linewidth=0.8)
    ax.set_xticks(range(3), [case[0] for case in cases], fontsize=7)
    ax.set(ylim=(0.45, 1.04), ylabel="Fault-ranking AUROC")
    ax.grid(axis="y", color="#e4e9ef", linewidth=0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.29), ncol=2, frameon=False, fontsize=7)
    save(fig, "fault_ranking")


def table_rows(results):
    rows = []
    for name in TASKS:
        data = results[name]
        cls = data["kind"] == "cls"
        key, scale, precision = ("acc", 100, 1) if cls else ("mae", 1, 3)
        full = data["test"]["scenarios"]["full"]["methods"]
        block = data["test"]["scenarios"]["block"]["comparisons"]["V2-Distill - C"]
        shown = [f"{full[method][key]['mean'] * scale:.{precision}f}" for method in ("C", "V2-Raw", "V2-Distill")]
        delta = block[key]["diff"] * scale
        lo, hi = (x * scale for x in block[key]["ci"])
        aurc = block["aurc"]["diff"]
        fields = [
            name,
            f"{data['test']['units']:,}",
            "Acc." if cls else "MAE",
            *shown,
            f"{delta:+.{precision}f} [{lo:+.{precision}f}, {hi:+.{precision}f}]",
            f"{aurc:+.3f}",
        ]
        rows.append(" & ".join(fields) + r" \\")
    (PAPER / "benchmark_rows.tex").write_text("\n".join([*rows, r"\bottomrule"]) + "\n")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    aggregate = {task: load(f"v2/{task}.json") for task in TASKS}
    pipeline()
    block_effects(aggregate)
    failure_modes(load("v2/confirmation.json"))
    table_rows(aggregate)
