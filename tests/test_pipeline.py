"""End-to-end smoke tests on a built task with a 2-epoch budget (needs data)."""

import dataclasses
import json

import numpy as np
import pytest

from mtmk import config, data, runner
from mtmk.paths import PROCESSED

pytestmark = [pytest.mark.data, pytest.mark.slow]


@pytest.fixture
def quick_e2(tmp_path, monkeypatch):
    if not (PROCESSED / "E2.npz").exists():
        pytest.skip("E2 not built")
    real = config.load("E2")
    quick = dataclasses.replace(real, train=dataclasses.replace(real.train, epochs=2, patience=1))
    monkeypatch.setattr(config, "load", lambda name: quick if name == "E2" else real)
    monkeypatch.setattr(data.config, "load", config.load)
    monkeypatch.setattr(runner, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(runner, "MODELS", tmp_path / "models")
    data.load.cache_clear()
    yield tmp_path
    data.load.cache_clear()


def test_job_writes_every_scenario_and_method(quick_e2):
    msg = runner.run_job("E2", 0, 0)
    assert msg.startswith("done")
    out = np.load(quick_e2 / "runs" / "E2" / "f0_s0.npz")
    meta = json.loads(str(out["meta"]))
    assert {f["variant"] for f in meta["fits"]} == {"A", "B", "C", "CCD"}
    n = len(out["test/index"])
    for sc in config.load("E2").scenarios:
        for v in ("A", "B", "C", "CCD"):
            assert out[f"test/{sc}/{v}/pred"].shape == (n, 2)
        for k in ("C/defer", "C/pred_ts", "C/mcd_pred", "CCD/sel", "coverage"):
            assert np.isfinite(out[f"test/{sc}/{k}"]).all()
    assert runner.run_job("E2", 0, 0).startswith("skip")
    assert (quick_e2 / "models" / "E2" / "f0_s0" / "C.pt").exists()


@pytest.mark.export
def test_export_parity(quick_e2, monkeypatch):
    pytest.importorskip("tensorflow")
    from mtmk import export

    runner.run_job("E2", 0, 0)
    monkeypatch.setattr(export, "MODELS", quick_e2 / "models")
    monkeypatch.setattr(export, "EXPORT", quick_e2 / "export")
    rep = export.export("E2", n_check=16)
    assert max(rep["parity_max_abs"].values()) < 1e-4
    assert rep["latency_ms_p50"] < 10.0
    contract = json.loads((quick_e2 / "export" / "E2" / "contract.json").read_text())
    assert contract["inputs"]["values"] == [1, 24, 7]
