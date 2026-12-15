"""TDD end-to-end tests for export_v2 TFLite parity across all 4 regimes and runner/aggregate/report v2."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from mtmk import aggregate_v2, config, export_v2, plots, postproc_v2, report_v2, runner_v2, train_v2
from mtmk import models_v2 as mv2


@pytest.mark.export
@pytest.mark.parametrize("task_name", ["ECG12", "E1", "E2", "E4fit"])
def test_tflite_export_v2_matches_pytorch_across_all_four_regimes(task_name: str):
    pytest.importorskip("tensorflow")
    tc = config.load(task_name)
    c = tc.spec.n_channels
    rng = np.random.RandomState(31)
    med = rng.uniform(-1.0, 1.0, size=c).astype(np.float32)
    iqr = rng.uniform(0.5, 2.0, size=c).astype(np.float32)
    obs = np.ones(c, dtype=bool)
    if c > 2:
        obs[-1] = False

    torch.manual_seed(17)
    net = mv2.for_task_v2("edge", tc, med, iqr, observed=obs, flat_win=48).eval()

    if tc.kind == "reg":
        with torch.no_grad():
            net.head[-1].bias[tc.n_out : tc.n_out + 2] = torch.tensor([-12.0, 12.0])
    cal = (
        train_v2.CalibrationV2(temperature=1.25, tau=0.15, log_prior=tuple(np.log(np.full(tc.n_out, 1.0 / tc.n_out))))
        if tc.kind == "cls"
        else None
    )
    slots = tuple(range(min(3, tc.n_out))) if tc.kind == "reg" else ()
    defer = postproc_v2.DeferralV2(kind=tc.kind, lambda_cov=0.15, target_slots=slots)
    meta = {
        "scaler": {"median": med.tolist(), "iqr": iqr.tolist(), "observed": obs.tolist()},
        "flat_win": 48,
        "calibration": cal.to_dict() if cal is not None else None,
        "deferral": defer.to_dict(),
        "target_slots": list(slots),
    }

    blob = export_v2.convert_tflite_v2(tc, net, meta)
    interp = export_v2.make_interpreter(blob)
    runner = interp.get_signature_runner()

    X = rng.randn(8, tc.spec.steps, c).astype(np.float32)
    M = (rng.rand(8, tc.spec.steps, c) > 0.25).astype(np.float32)
    # Exercise channel dropout, DC drift, and flatline cleaning simultaneously
    M[0, :, 1:] = 0.0
    if tc.input.startswith("ECG"):
        X[1, 100:220, 0] = 2.5
        X[1] += 3.0
    M[2] = 0.0  # completely empty window edge case

    ref = export_v2.reference_v2(tc, net, meta, X, M)
    if tc.kind == "reg":
        np.testing.assert_allclose(ref["std"][:, :2], np.broadcast_to(np.exp([-4.0, 4.0]) * iqr[:2], (len(X), 2)))
    for i in range(len(X)):
        got = runner(values=X[i : i + 1], mask=M[i : i + 1])
        for k, ref_arr in ref.items():
            diff = float(np.max(np.abs(np.asarray(got[k]).ravel() - np.asarray(ref_arr[i]).ravel())))
            tol = 2e-6 if k == "probabilities" else 1.5e-5
            assert diff < tol, f"{task_name} sample {i} key {k}: max abs diff {diff} >= {tol}"


def test_mini_v2_runner_aggregator_and_report_side_by_side(tmp_path, monkeypatch):
    # Create a tiny synthetic 2-fold sequential task dataset in isolated tmp dirs
    proc = tmp_path / "processed"
    runs_v1 = tmp_path / "runs"
    runs_v2 = tmp_path / "runs_v2"
    models_v2_dir = tmp_path / "models_v2"
    res_v1 = tmp_path / "results"
    res_v2 = res_v1 / "v2"
    for d in (proc, runs_v1 / "E2", runs_v2, models_v2_dir, res_v1, res_v2):
        d.mkdir(parents=True, exist_ok=True)

    tc = config.load("E2")
    rng = np.random.RandomState(11)
    n = 40
    X = np.full((n, tc.spec.steps, tc.spec.n_channels), np.nan, dtype=np.float32)
    y = (rng.rand(n) > 0.5).astype(np.int64)
    X[:, -3:, :4] = rng.randn(n, 3, 4).astype(np.float32) + 1.8 * y[:, None, None]
    subj = np.array([f"wesad:S{i // 4}" for i in range(n)])
    fold = np.array([(i // 4) % 5 for i in range(n)], dtype=np.int64)
    np.savez(
        proc / "E2.npz",
        X=X,
        y=y,
        subject=subj,
        dataset=np.full(n, "wesad"),
        record=subj,
        start=np.arange(n, dtype=np.float64) * 60.0,
        role=np.full(n, "cv"),
        fold=fold,
    )

    from mtmk import data as data_mod

    data_mod.load.cache_clear()
    monkeypatch.setattr(data_mod, "PROCESSED", proc)
    monkeypatch.setattr("mtmk.pretrain_v2.PROCESSED", proc)
    monkeypatch.setattr("mtmk.pretrain_v2.MODELS_V2", models_v2_dir)
    monkeypatch.setattr(runner_v2, "RUNS_V2", runs_v2)
    monkeypatch.setattr(runner_v2, "MODELS_V2", models_v2_dir)
    monkeypatch.setattr(aggregate_v2, "RUNS_V2", runs_v2)
    monkeypatch.setattr(aggregate_v2, "RUNS", runs_v1)
    monkeypatch.setattr(aggregate_v2, "RESULTS_V2", res_v2)
    monkeypatch.setattr(report_v2, "RESULTS_V2", res_v2)

    # Run fold 0 seed 0 with fast test epochs
    msg = runner_v2.run_job("E2", fold=0, seed=0, threads=1, max_epochs=2, pretrain_epochs=1)
    assert msg.startswith("done E2")
    npz_path = runs_v2 / "E2" / "f0_s0_e2_p1.npz"
    assert npz_path.exists()
    npz_path = npz_path.rename(runs_v2 / "E2" / "f0_s0.npz")
    saved = np.load(npz_path)
    metadata = json.loads(str(saved["meta"]))
    assert metadata["teacher_seeds"] == list(tc.protocol.seeds)
    assert metadata["fits"]["V2-Distill"]["distilled"]
    for m in ("V2-Raw", "V2-Distill", "T-Unc"):
        assert f"test/full/{m}/pred" in saved.files
        assert f"test/full/{m}/score" in saved.files

    # Copy synthetic run across remaining folds/seeds to exercise full aggregation & table rendering
    td = data_mod.load("E2")
    for f in range(5):
        fi = data_mod.fold_index(td, f)
        nt = len(fi.test)
        p_dummy = np.column_stack([1.0 - 0.8 * y[fi.test], 0.8 * y[fi.test]]).astype(np.float32)
        p_dummy = np.clip(p_dummy, 0.1, 0.9)
        p_dummy /= p_dummy.sum(1, keepdims=True)
        v1_arrs = {"test/index": fi.test, "test/y": y[fi.test]}
        v2_arrs = {"test/index": fi.test, "test/y": y[fi.test]}
        for sc in tc.scenarios:
            v1_arrs[f"test/{sc}/coverage"] = np.ones(nt, np.float32)
            for v in ("A", "B", "C"):
                v1_arrs[f"test/{sc}/{v}/pred"] = p_dummy
                v1_arrs[f"test/{sc}/{v}/conf"] = p_dummy.max(1)
            v1_arrs[f"test/{sc}/C/defer"] = p_dummy.max(1)
            v1_arrs[f"test/{sc}/C/pred_ts"] = p_dummy
            v1_arrs[f"test/{sc}/C/mcd_pred"] = p_dummy
            v1_arrs[f"test/{sc}/C/mcd_conf"] = p_dummy.max(1)
            v1_arrs[f"test/{sc}/CCD/pred"] = p_dummy
            v1_arrs[f"test/{sc}/CCD/sel"] = p_dummy.max(1)
            for m in ("V2-Raw", "V2-Distill", "T-Unc"):
                v2_arrs[f"test/{sc}/{m}/pred"] = p_dummy
                v2_arrs[f"test/{sc}/{m}/score"] = p_dummy.max(1)
        for s in tc.protocol.seeds:
            np.savez(runs_v1 / "E2" / f"f{f}_s{s}.npz", meta=np.array("{}"), **v1_arrs)
            if not (f == 0 and s == 0):
                meta0 = str(saved["meta"])
                (runs_v2 / "E2").mkdir(parents=True, exist_ok=True)
                np.savez(runs_v2 / "E2" / f"f{f}_s{s}.npz", meta=np.array(meta0), **v2_arrs)

    agg = aggregate_v2.aggregate_task("E2", resamples=50)
    assert "V2-Distill" in agg["test"]["scenarios"]["full"]["methods"]
    assert "V2-Distill - C" in agg["test"]["scenarios"]["full"]["comparisons"]
    assert (res_v2 / "E2.json").exists()

    out_md = tmp_path / "RESULTS_V2_TABLES.md"
    txt = report_v2.render(out_path=out_md, task_names=["E2"])
    assert "V2-Distill" in txt and "T-Unc" in txt and out_md.exists()
    monkeypatch.setattr(plots, "RESULTS", res_v1)
    monkeypatch.setattr(plots, "OUT", tmp_path / "figures")
    figures = ["v2_vs_v1_accuracy", "v2_ablation_ladder", "v2_aurc_gain", "v2_teacher_edge_gap"]
    assert plots.render(figures) == {key: str(tmp_path / "figures" / f"{key}.png") for key in figures}
    data_mod.load.cache_clear()
