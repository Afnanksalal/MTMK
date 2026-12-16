"""Command line interface: ``mtmk <command> [tasks...]``."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from . import config, log


def _tasks(names: list[str]) -> list[str]:
    known = config.task_names()
    if not names:
        return known
    bad = [n for n in names if n not in known]
    if bad:
        raise SystemExit(f"unknown task(s) {bad}; known: {known}")
    return names


def cmd_check(args) -> int:
    from .check import check_data

    return check_data()


def cmd_build(args) -> int:
    from .build import build

    for t in _tasks(args.tasks):
        s = build(t, workers=args.workers)
        print(json.dumps({k: s[k] for k in ("task", "samples", "shape", "subjects")}))
    return 0


def cmd_run(args) -> int:
    from .runner import run_all

    run_all(_tasks(args.tasks), workers=args.workers, threads=args.threads)
    return 0


def cmd_aggregate(args) -> int:
    from .aggregate import aggregate, primary_family, update_primary

    for t in _tasks(args.tasks):
        if args.primary_only:
            update_primary(t)
        else:
            aggregate(t)
    primary_family([t for t in config.primary_family_tasks() if _has_result(t)])
    return 0


def _has_result(t: str) -> bool:
    from .paths import RESULTS

    return (RESULTS / f"{t}.json").exists()


def cmd_reliability(args) -> int:
    from . import reliability
    from .paths import RESULTS, ensure

    res = {"mitdb": reliability.mitdb(), "bidmc": reliability.bidmc()}
    ensure(RESULTS)
    (RESULTS / "reliability.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"mitdb": res["mitdb"]["all"], "bidmc_hr": res["bidmc"]["hr_ecg_vs_ppg_bpm"]}))
    return 0


def cmd_export(args) -> int:
    from .export import export_all

    print(json.dumps(export_all(_tasks(args.tasks)), indent=1))
    return 0


def cmd_report(args) -> int:
    from .report import render

    render()
    print("wrote docs/RESULTS_TABLES.md")
    return 0


def cmd_build_confirm(args) -> int:
    from .build import build_confirmation

    for task, sets in config.ccd2_settings()["confirmation"].items():
        if args.tasks and task not in args.tasks:
            continue
        for ds in sets:
            print(json.dumps(build_confirmation(task, ds, workers=args.workers)))
    return 0


def cmd_ccd2_run(args) -> int:
    from .ccd2_run import run_all

    run_all(_tasks(args.tasks), workers=args.workers, threads=args.threads)
    return 0


def cmd_ccd2_hash(args) -> int:
    from .aggregate_ccd2 import score_hashes

    print(f"{len(score_hashes(_tasks(args.tasks)))} score files hashed into results/ccd2/score_hashes.json")
    return 0


def cmd_ccd2_eval(args) -> int:
    from .aggregate_ccd2 import evaluate, primary
    from .report_ccd2 import render

    for t in _tasks(args.tasks):
        evaluate(t)
    print(json.dumps(primary(), indent=1))
    render()
    return 0


def cmd_real_build(args) -> int:
    from .ccd2_real import build

    for s in build(workers=args.workers):
        print(json.dumps(s))
    return 0


def cmd_real_run(args) -> int:
    from .ccd2_real import run_all

    run_all(workers=args.workers, threads=args.threads)
    return 0


def cmd_real_hash(args) -> int:
    from .ccd2_real import score_hashes

    print(f"{len(score_hashes())} score files hashed into results/ccd2_real/score_hashes.json")
    return 0


def cmd_real_eval(args) -> int:
    from .ccd2_real import evaluate
    from .report_ccd2_real import render

    print(json.dumps(evaluate()["primary"], indent=1))
    render()
    return 0


def cmd_pooling(args) -> int:
    from . import pooling

    ready = [p for p in pooling.pairs() if all(_has_result(t) for t in p)]
    if not ready:
        print("no pooling pair has results for both tasks yet")
        return 1
    res = pooling.run(ready)
    print(f"wrote results/pooling.json ({', '.join(res)})")
    return 0


def cmd_plots(args) -> int:
    from .plots import render

    for name, path in render(args.tasks or None).items():
        print(f"{name}: {path or 'skipped (results missing)'}")
    return 0


def cmd_all(args) -> int:
    args.primary_only = False
    for fn in (cmd_build, cmd_run, cmd_aggregate, cmd_reliability, cmd_export, cmd_report):
        rc = fn(args)
        if rc:
            return rc
    return 0


def cmd_v2_run(args) -> int:
    from .runner_v2 import run_all

    names = _tasks(args.tasks)
    ecg = [name for name in names if name.startswith("ECG")]
    run_all([name for name in names if name not in ecg], workers=args.workers, threads=args.threads)
    run_all(ecg, workers=1, threads=args.threads)
    return 0


def cmd_v2_aggregate(args) -> int:
    from .aggregate_v2 import aggregate_all

    aggregate_all(_tasks(args.tasks))
    return 0


def cmd_v2_export(args) -> int:
    from .export_v2 import export_all

    print(json.dumps(export_all(_tasks(args.tasks)), indent=2))
    return 0


def cmd_v2_ptq(args) -> int:
    from .quantize_v2 import evaluate_tasks

    names = _tasks(args.tasks)  # default: every configured task
    print(json.dumps(evaluate_tasks(names, fold=args.fold), indent=2))
    return 0


def cmd_v2_qat(args) -> int:
    from .qat_v2 import evaluate_tasks

    names = _tasks(args.tasks) if args.tasks else ["E1", "ECG12"]
    print(json.dumps(evaluate_tasks(names, fold=args.fold), indent=2))
    return 0


def cmd_v2_confirm(args) -> int:
    from .confirm_v2 import evaluate

    evaluate()
    return 0


def cmd_v2_report(args) -> int:
    from .paths import RESULTS_V2
    from .report_v2 import render, render_summary

    names = (
        _tasks(args.tasks) if args.tasks else [name for name in _tasks([]) if (RESULTS_V2 / f"{name}.json").exists()]
    )
    render(task_names=names)
    render_summary(task_names=names)
    return 0


def cmd_v2_all(args) -> int:
    from .plots import render

    logger = logging.getLogger(__name__)
    logger.info("MTMK v2 training and holdout scoring")
    cmd_v2_run(args)
    stages = [cmd_v2_aggregate, cmd_v2_export]
    if not args.tasks or {"ECG12", "ECG1"} <= set(args.tasks):
        stages.append(cmd_v2_confirm)
    stages.append(cmd_v2_report)
    failures = []
    for stage in stages:
        logger.info("MTMK v2 stage %s", stage.__name__)
        try:
            stage(args)
        except Exception as exc:
            logger.exception("MTMK v2 stage failed: %s", stage.__name__)
            failures.append(exc)
    render([f"v2_{key}" for key in ("vs_v1_accuracy", "ablation_ladder", "aurc_gain", "teacher_edge_gap")])
    if failures:
        raise ExceptionGroup("MTMK v2 benchmark stages failed", failures)
    return 0


def _moe_groups(names: list[str], research: bool = False) -> list[str]:
    from .moe.groups import group_names

    known = group_names(research)
    if not names:
        return known
    bad = [n for n in names if n not in known]
    if bad:
        raise SystemExit(f"unknown MoE group(s) {bad}; known: {known}")
    return names


def _moe_call(module: str, args) -> int:
    """Import ``mtmk.moe.<module>`` lazily and call its ``run(groups, folds, seeds, research)``."""
    import importlib

    groups = _moe_groups(args.groups, args.research)
    try:
        mod = importlib.import_module(f"mtmk.moe.{module}")
    except ModuleNotFoundError as exc:
        if exc.name != f"mtmk.moe.{module}":
            raise
        raise SystemExit(
            f"mtmk moe-{module}: module mtmk.moe.{module} is not implemented yet (see docs/MOE.md)"
        ) from None
    if not callable(getattr(mod, "run", None)):
        raise SystemExit(f"mtmk.moe.{module} must define run(groups, folds, seeds) (see docs/MOE.md)")
    out = mod.run(groups=groups, folds=args.fold or None, seeds=args.seed or None, research=args.research)
    if out is not None:
        print(json.dumps(out, indent=1, default=str))
    return 0


def cmd_moe_train(args) -> int:
    return _moe_call("train", args)


def cmd_moe_eval(args) -> int:
    return _moe_call("eval", args)


def cmd_deploy_export(args) -> int:
    from .deploy import export_gates

    print(export_gates(args.fold, args.seed))
    return 0


def cmd_deploy_predict(args) -> int:
    from .deploy import DeployRuntime

    runtime = DeployRuntime(args.bundle, fold=args.fold, seed=args.seed)
    source = "ECG12" if args.ecg else args.processed or args.task or "E1"
    if source not in runtime.contracts:
        raise SystemExit(f"unknown ship task {source!r}; choose from {list(runtime.contracts)}")
    if args.ecg:
        from .deploy.ingest import EcgFileAdapter

        pair = EcgFileAdapter().load(args.ecg).tensors()
    else:
        from .deploy.ingest import ReplayAdapter

        replay = ReplayAdapter(
            source,
            synthetic=args.processed is None,
            indices=[args.index] if args.processed else None,
            limit=1,
            seed=args.seed,
        )
        pair = replay.window(0).tensors()
    window = {runtime.buffer_keys[source]: pair}
    print(json.dumps(runtime.predict_window(window, task=args.task), indent=2, allow_nan=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mtmk", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn, help_ in (
        ("check-data", cmd_check, "verify data/ against the audit"),
        ("build", cmd_build, "build task sample files"),
        ("run", cmd_run, "train and evaluate every fold and seed"),
        ("aggregate", cmd_aggregate, "pool predictions, bootstrap CIs, paired tests"),
        ("reliability", cmd_reliability, "validate the signal pipeline on MIT-BIH and BIDMC"),
        ("export", cmd_export, "export TFLite models and measure latency"),
        ("report", cmd_report, "render docs/RESULTS_TABLES.md"),
        ("all", cmd_all, "build, run, aggregate, reliability, export, report"),
        ("build-confirm", cmd_build_confirm, "CCD v2: build the untouched confirmation sets (labels kept apart)"),
        ("ccd2-run", cmd_ccd2_run, "CCD v2: score dev folds and confirmation sets from the saved models"),
        ("ccd2-hash", cmd_ccd2_hash, "CCD v2: hash every score file before labels are joined"),
        ("ccd2-eval", cmd_ccd2_eval, "CCD v2: join labels, evaluate, primary tests, render tables"),
        ("v2-run", cmd_v2_run, "train the v2 teacher and both edge students"),
        ("v2-aggregate", cmd_v2_aggregate, "evaluate paired v2 and frozen v1 predictions"),
        ("v2-export", cmd_v2_export, "export and verify distilled v2 TFLite models"),
        ("v2-ptq", cmd_v2_ptq, "int8 PTQ of V2-Distill TFLite; compare held-out accuracy to float32"),
        ("v2-qat", cmd_v2_qat, "QAT fine-tune V2-Distill then int8 TFLite (default: E1 ECG12)"),
        ("v2-confirm", cmd_v2_confirm, "score the frozen ECG confirmation cohorts with v2 students"),
        ("v2-report", cmd_v2_report, "render docs/RESULTS_V2_TABLES.md"),
        ("v2-all", cmd_v2_all, "train, evaluate, confirm, export, and report v2"),
        ("plots", cmd_plots, "draw docs/figures/*.png from results/ (names as arguments, default all)"),
        ("pooling", cmd_pooling, "pooled vs base training on the datasets both tasks share"),
        ("ccd2-real-build", cmd_real_build, "CCD v2 real faults: build graded sets (grades kept apart)"),
        ("ccd2-real-run", cmd_real_run, "CCD v2 real faults: score graded sets from the saved models"),
        ("ccd2-real-hash", cmd_real_hash, "CCD v2 real faults: hash every score file before grades are joined"),
        ("ccd2-real-eval", cmd_real_eval, "CCD v2 real faults: verify hashes, join grades, primary tests, tables"),
    ):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("tasks", nargs="*", help="task names (default: all)")
        sp.add_argument("--workers", type=int, default=4)
        sp.add_argument("--threads", type=int, default=1)
        if name == "aggregate":
            sp.add_argument(
                "--primary-only",
                action="store_true",
                help="recompute only the primary CCD - C test in existing results",
            )
        if name in ("v2-ptq", "v2-qat"):
            sp.add_argument("--fold", type=int, default=0, help="fold whose V2-Distill checkpoint is quantized")
        sp.set_defaults(fn=fn)
    for name, fn, help_ in (
        ("moe-train", cmd_moe_train, "MoE package: train the tiny gates over frozen V2-Distill experts"),
        ("moe-eval", cmd_moe_eval, "MoE package: evaluate the gated package against its experts"),
    ):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("groups", nargs="*", help="MoE group names (default: all ship groups)")
        sp.add_argument(
            "--research",
            action="store_true",
            help="full research package (E1multi soft set, E2multi, ECG1, E3) under moe/research/",
        )
        sp.add_argument("--fold", type=int, action="append", help="fold index; repeatable (default: all folds)")
        sp.add_argument("--seed", type=int, action="append", help="seed; repeatable (default: configured seeds)")
        sp.set_defaults(fn=fn)
    for name, fn, help_ in (
        ("deploy-export", cmd_deploy_export, "export and verify the ship-only MoE bundle"),
        ("deploy-predict", cmd_deploy_predict, "run one window through a deployed bundle (default: synthetic E1)"),
    ):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--fold", type=int, default=0)
        sp.add_argument("--seed", type=int, default=0)
        sp.set_defaults(fn=fn)
        if name == "deploy-predict":
            sp.add_argument("--bundle", help="bundle directory (overrides fold and seed)")
            sp.add_argument("--task", help="pin one compatible specialist")
            sp.add_argument("--index", type=int, default=0, help="processed sample index")
            source = sp.add_mutually_exclusive_group()
            source.add_argument("--processed", metavar="TASK", help="replay one processed task window")
            source.add_argument("--ecg", help="100 Hz ECG12 .npy file, shape [1000,12]")
            source.add_argument("--synthetic", action="store_true", help="use a deterministic synthetic window")
    args = p.parse_args(argv)
    log.setup(logging.DEBUG if args.verbose else logging.INFO)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
