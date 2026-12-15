"""Render v2 benchmark tables from the committed aggregate results."""

from __future__ import annotations

import json

from . import config
from .paths import RESULTS_V2, ROOT


def render(out_path=ROOT / "docs" / "RESULTS_V2_TABLES.md", task_names=None):
    if task_names is None:
        task_names = [name for name in config.task_names() if (RESULTS_V2 / f"{name}.json").exists()]
    if not task_names:
        raise FileNotFoundError("No v2 task results. Run mtmk v2-aggregate first.")
    lines = [
        "# MTMK v2 results tables",
        "",
        "Metrics use frozen subject splits. Intervals resample subjects and pair identical scored windows.",
        "Regression MAE and AURC use the original benchmark's training-fold scaled units.",
    ]
    for name in task_names:
        result = json.loads((RESULTS_V2 / f"{name}.json").read_text())
        keys = ("acc", "bal_acc", "macro_f1") if result["kind"] == "cls" else ("mae",)
        for set_name in ("test", "external"):
            subset = result[set_name]
            if subset is None:
                continue
            lines += [
                "",
                f"## {name} {set_name}",
                "",
                f"{subset['units']:,} evaluation units from {subset['subjects']:,} subjects.",
                "",
                "| Scenario | Method | " + " | ".join(keys) + " | AURC | AURC 95% CI |",
                "|---|---|" + "---:|" * (len(keys) + 2),
            ]
            for scenario, values in subset["scenarios"].items():
                for method, scores in values["methods"].items():
                    lo, hi = scores["aurc"]["ci"]
                    point = " | ".join(f"{scores[key]['mean']:.3f}" for key in keys)
                    lines.append(
                        f"| {scenario} | {method} | {point} | {scores['aurc']['mean']:.3f} | [{lo:.3f}, {hi:.3f}] |"
                    )
    text = "\n".join(lines) + "\n"
    out_path.write_text(text)
    return text


def render_summary(out_path=ROOT / "docs" / "RESULTS_V2.md", task_names=None):
    names = config.task_names() if task_names is None else task_names
    results = [json.loads((RESULTS_V2 / f"{name}.json").read_text()) for name in names]
    lines = [
        "# MTMK v2 dual-track results",
        "",
        f"Evaluated {len(results)} of {len(config.task_names())} configured tasks.",
        "",
        "Models use deterministic signal cleaning, masked pretraining, and privileged distillation.",
        "Each student learns from the high-capacity teachers trained on its fold's training subjects.",
        "These retrospective comparisons use the frozen v1 evaluation windows and missingness draws.",
        "Intervals are paired 95% subject-cluster bootstrap intervals. Comparisons are exploratory.",
        "See [methods](METHODS.md) and [full tables](RESULTS_V2_TABLES.md).",
        "",
        "## Performance on the held-out folds",
        "",
        "| Task | Metric | Frozen C | Edge baseline | Distilled edge | Teacher | Distilled − C (95% CI) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for item in results:
        key = "acc" if item["kind"] == "cls" else "mae"
        full = item["test"]["scenarios"]["full"]
        score = full["methods"]
        delta = full["comparisons"]["V2-Distill - C"][key]
        lo, hi = delta["ci"]
        vals = " | ".join(f"{score[m][key]['mean']:.3f}" for m in ("C", "V2-Raw", "V2-Distill", "T-Unc"))
        lines.append(f"| {item['task']} | {key} | {vals} | {delta['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    lines += [
        "",
        "## Selective prediction",
        "",
        "| Task | Full input ΔAURC | Block missingness ΔAURC |",
        "|---|---:|---:|",
    ]
    for item in results:
        scenarios = item["test"]["scenarios"]
        cells = []
        for name in ("full", "block"):
            delta = scenarios[name]["comparisons"]["V2-Distill - C"]["aurc"]
            lo, hi = delta["ci"]
            cells.append(f"{delta['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        lines.append(f"| {item['task']} | {' | '.join(cells)} |")
    lines += ["", "Negative differences indicate lower selective risk.", ""]
    external = [
        (item["task"], cohort, scores)
        for item in results
        if item["external"] is not None
        for cohort, scores in item["external"]["scenarios"]["full"]["per_dataset"].items()
    ]
    if external:
        lines += [
            "## External cohorts",
            "",
            "| Task | Cohort | Frozen C accuracy | Distilled accuracy | Distilled balanced accuracy | Distilled AURC |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for task, cohort, scores in external:
            distilled = scores["V2-Distill"]
            lines.append(
                f"| {task} | {cohort} | {scores['C']['acc']:.3f} | {distilled['acc']:.3f} | "
                f"{distilled['bal_acc']:.3f} | {distilled['aurc']:.3f} |"
            )
        lines.append("")
    exports = RESULTS_V2 / "export.json"
    if exports.exists():
        lines += [
            "## Edge exports",
            "",
            "| Task | Parameters | KiB | Median / p95, ms (one CPU thread) |",
            "|---|---:|---:|---:|",
        ]
        for task, result in json.loads(exports.read_text()).items():
            lines.append(
                f"| {task} | {result['params']:,} | {result['bytes'] / 1024:.1f} | "
                f"{result['latency_ms_p50']:.3f} / {result['latency_ms_p95']:.3f} |"
            )
        lines += ["", "The E1multi export is local under D34.", ""]
    if (RESULTS_V2 / "confirmation.json").exists():
        lines += [
            "## ECG confirmation",
            "",
            "The [confirmation results](../results/v2/confirmation.json) cover diagnostic readout errors under "
            "simulated faults and alignment of deferral scores with real sensor-fault grades. "
            "These are retrospective comparisons on the CCD cohorts.",
            "",
        ]
    text = "\n".join(lines).rstrip() + "\n"
    out_path.write_text(text)
    return text
