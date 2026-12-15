"""Cross-runtime feature, gate and bundle checks. Only the integration tests need local weights."""

import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mtmk import paths, schema
from mtmk.cli import main
from mtmk.deploy import DeployRuntime, LabelCatalog, WindowBuffer, export_gates, features
from mtmk.deploy.export import _export_expert, _export_gate
from mtmk.deploy.runtime import signature
from mtmk.moe import SHIP_GROUPS, SHIP_TASKS, MoEPackage, TinyRouter
from mtmk.moe import features as training


def window(name, batch=1):
    spec = schema.input_spec(name)
    rng = np.random.default_rng(9)
    shape = (batch, spec.steps, spec.n_channels)
    return rng.normal(size=shape).astype(np.float32), (rng.random(shape) > 0.4).astype(np.float32)


@pytest.mark.parametrize("names", [("E1",), ("E1eeg", "ECG12"), ("E1", "E1eeg", "E2", "E4", "ECG12")])
def test_float32_features_match_training(names):
    inputs = {name: window(name, 3) for name in names}
    for _, m in inputs.values():
        m[0] = 0
        m[1, :, 0] = 0.5
        m[2] = 1
        np.testing.assert_array_equal(features.coverage_summary(m), training.coverage_summary(torch.from_numpy(m)))
    tensors = {name: tuple(map(torch.from_numpy, pair)) for name, pair in inputs.items()}
    result = features.group_features(inputs)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, training.group_features(tensors))
    for spec in SHIP_GROUPS.values():
        for task in (None, *spec.tasks):
            result = features.expert_features(spec, inputs, task)
            assert result.dtype == np.float32
            np.testing.assert_array_equal(result, training.expert_features(spec, tensors, task))


def test_window_buffer_warmup_missing_and_rollover():
    buf = WindowBuffer({"inputs": {"values": [1, 3, 2]}, "slots": ["a", "b"], "step_s": 300, "fs": None})
    buf.push([1, np.nan])
    x, m = buf.window()
    assert not buf.ready and x.dtype == m.dtype == np.float32
    np.testing.assert_array_equal(x, [[[0, 0], [0, 0], [1, 0]]])
    np.testing.assert_array_equal(m, x)
    buf.push([[2, 3], [4, 5]], [[0, 1], [1, 1]])
    assert buf.ready
    buf.push([6, np.inf])
    np.testing.assert_array_equal(buf.window()[0], [[[0, 3], [4, 5], [6, 0]]])
    buf.push(np.arange(10).reshape(5, 2))
    np.testing.assert_array_equal(buf.window()[0], [[[4, 5], [6, 7], [8, 9]]])
    with pytest.raises(ValueError, match="channels"):
        buf.push([1])
    with pytest.raises(ValueError, match="identical"):
        buf.push([1, 2], [1])


def test_label_catalog_preserves_model_output_order():
    labels = LabelCatalog.from_contracts(
        {"c": {"kind": "cls", "classes": ["b", "a"]}, "r": {"kind": "reg", "slots": ["y", "x"]}}
    )
    assert labels == {"c": ["b", "a"], "r": ["y", "x"]}


def test_local_only_rejected_before_copy(tmp_path):
    (tmp_path / "contract.json").write_text(json.dumps({"task": "E1", "local_only": True}))
    with pytest.raises(ValueError, match="ship contract"):
        _export_expert(SimpleNamespace(name="E1"), tmp_path, tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()


def test_research_checkpoint_rejected_before_loading_experts(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ARTIFACTS", tmp_path)
    directory = tmp_path / "moe" / "f0_s0"
    directory.mkdir(parents=True)
    torch.save({"config": {"experts": dict.fromkeys((*SHIP_TASKS, "E1multi"))}}, directory / "package.pt")
    with pytest.raises(ValueError, match="ship-only"):
        export_gates()


def require_export():
    for name in ("tensorflow", "onnx", "onnxruntime"):
        pytest.importorskip(name)


@pytest.mark.export
@pytest.mark.parametrize("hidden", [0, 5])
def test_gate_logits_both_formats(tmp_path, hidden):
    require_export()
    import onnxruntime as ort

    gate = TinyRouter(13, 3, hidden).eval()
    _export_gate(gate, tmp_path / "gate")
    x = np.random.default_rng(4).random((1, 13), dtype=np.float32)
    expected = gate(torch.from_numpy(x)).detach().numpy()
    got = signature(tmp_path / "gate.tflite")(features=x)["logits"]
    np.testing.assert_allclose(got, expected, atol=2e-6, rtol=0)
    session = ort.InferenceSession(str(tmp_path / "gate.onnx"), providers=["CPUExecutionProvider"])
    np.testing.assert_allclose(session.run(["logits"], {"features": x})[0], expected, atol=2e-6, rtol=0)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    checkpoint = paths.ARTIFACTS / "moe" / "f0_s0" / "package.pt"
    if not checkpoint.is_file() or not all((paths.EXPORT_V2 / t / "model.tflite").is_file() for t in SHIP_TASKS):
        pytest.skip("requires local ship checkpoint and V2 exports")
    require_export()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(paths, "DEPLOY", tmp_path_factory.mktemp("deploy"))
        yield export_gates()


@pytest.mark.slow
@pytest.mark.export
def test_real_bundle_only_ships_verified_specialists(bundle):
    runtime = DeployRuntime(bundle)
    assert {p.name for p in (bundle / "experts").iterdir()} == set(SHIP_TASKS)
    assert set(runtime.labels) == set(SHIP_TASKS)
    assert set(runtime.groups) == set(SHIP_GROUPS)
    assert len(list((bundle / "gates").glob("*.onnx"))) == 1 + len(SHIP_GROUPS)
    assert len(list((bundle / "gates").glob("*.tflite"))) == 1 + len(SHIP_GROUPS)
    for task, contract in runtime.contracts.items():
        assert not contract["local_only"]
        for file in ("model.tflite", "contract.json"):
            assert (bundle / "experts" / task / file).read_bytes() == (paths.EXPORT_V2 / task / file).read_bytes()
        report = runtime.manifest["parity"]["experts"][task]
        assert report["tflite"]
        assert (bundle / "experts" / task / "model.onnx").is_file() == bool(report["onnx"])


@pytest.mark.slow
@pytest.mark.export
def test_real_gate_logits_and_one_specialist(bundle):
    runtime = DeployRuntime(bundle)
    package = MoEPackage.load(paths.ARTIFACTS / "moe" / "f0_s0" / "package.pt")
    inputs = {n: window(n) for n in ("E1", "E1eeg", "E2", "E4", "ECG12")}
    tensors = training.by_input(inputs)
    gates = {"group": (package.group_router.gate, training.group_features(tensors))}
    for name, router in package.expert_routers.items():
        gates[f"expert_{name}"] = (router.gate, training.expert_features(router.spec, tensors))
    for name, (gate, f) in gates.items():
        got = signature(bundle / "gates" / f"{name}.tflite")(features=f.numpy())["logits"]
        np.testing.assert_allclose(got, gate(f).detach().numpy(), rtol=0, atol=2e-6)
    # E2/E2act/E2cap share one input — free routing must pin task=. Omit E2 here.
    free = {n: inputs[n] for n in ("E1", "E1eeg", "E4", "ECG12")}
    result = runtime.predict_window(free)
    free_tensors = training.by_input(free)
    expected_group = package.group_router.names[
        package.group_router.gate(training.group_features(free_tensors)).argmax()
    ]
    assert result["group"] == expected_group
    assert [p for p in runtime._runners if p.startswith("experts/")] == [f"experts/{result['task']}/model.tflite"]
    with pytest.raises(ValueError, match="pass task="):
        runtime.predict_window({"E2": inputs["E2"]})


@pytest.mark.slow
@pytest.mark.export
def test_all_specialists_finite_with_missing_channels(bundle):
    runtime = DeployRuntime(bundle)
    for task, contract in runtime.contracts.items():
        key = runtime.buffer_keys[task]
        x, m = window(contract["input_name"])
        x[:, :, ::2] = np.nan
        for mask in (m, np.zeros_like(m)):
            result = runtime.predict_window({key: (x, mask)}, task=task)
            assert all(np.isfinite(result[k]).all() for k in contract["outputs"])
            if "probabilities" in result:
                assert sum(result["probabilities"]) == pytest.approx(1)
                assert result["label"] in contract["classes"]
    for task in ("E4", "E4fit"):
        assert runtime.predict_window({task: window("E4")})["task"] == task
    with pytest.raises(ValueError, match="unavailable"):
        runtime.predict_window({"E4": window("E4")}, task="E4fit")
    runtime.buffers["ECG12"].push(np.zeros(12))
    assert runtime.predict_window()["task"] == "ECG12"
    with pytest.raises(ValueError, match="expected one"):
        runtime.predict_window({"E1": window("E1", 2)})


@pytest.mark.slow
@pytest.mark.export
def test_cli_and_bundle_integrity(bundle, tmp_path, capsys, monkeypatch):
    assert main(["deploy-predict", "--bundle", str(bundle), "--synthetic"]) == 0
    assert json.loads(capsys.readouterr().out)["task"] == "E1"
    monkeypatch.setattr(paths, "PROCESSED", tmp_path)
    x, _ = window("E4", batch=2)
    np.savez(tmp_path / "E4fit.npz", X=x, role=["cv", "cv"])
    assert main(["deploy-predict", "--bundle", str(bundle), "--processed", "E4fit", "--index", "1"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == DeployRuntime(bundle).predict_window({"E4fit": (x[1], np.isfinite(x[1]))})
    ecg = tmp_path / "ecg.npy"
    np.save(ecg, window("ECG12")[0][0])
    assert main(["deploy-predict", "--bundle", str(bundle), "--ecg", str(ecg)]) == 0
    assert json.loads(capsys.readouterr().out)["task"] == "ECG12"
    copy = shutil.copytree(bundle, tmp_path / "copy")
    (copy / "gates" / "group.tflite").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        DeployRuntime(copy)
