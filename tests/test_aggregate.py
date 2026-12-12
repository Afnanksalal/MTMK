import json

import numpy as np

from mtmk import aggregate, config


def _fake_run(path, task, test_idx, ext_idx, rng):
    arrays = {"meta": np.array(json.dumps({}))}
    K = len(task.classes)
    for set_name, idx in (("test", test_idx), ("external", ext_idx)):
        arrays[f"{set_name}/index"] = idx
        arrays[f"{set_name}/y"] = rng.randint(0, K, len(idx))
        for sc in task.scenarios:
            k = f"{set_name}/{sc}"
            arrays[f"{k}/coverage"] = rng.rand(len(idx))
            for v in ("A", "B", "C", "CCD"):
                p = rng.dirichlet(np.ones(K), len(idx))
                arrays[f"{k}/{v}/pred"] = p
                arrays[f"{k}/{v}/conf"] = p.max(1)
            arrays[f"{k}/CCD/sel"] = rng.randn(len(idx))
            arrays[f"{k}/C/defer"] = rng.rand(len(idx))
            arrays[f"{k}/C/pred_ts"] = rng.dirichlet(np.ones(K), len(idx))
            arrays[f"{k}/C/mcd_pred"] = rng.dirichlet(np.ones(K), len(idx))
            arrays[f"{k}/C/mcd_conf"] = rng.rand(len(idx))
    np.savez(path, **arrays)
    return arrays


def test_test_folds_concatenate_and_external_averages(tmp_path, monkeypatch):
    task = config.load("E1eeg")
    rng = np.random.RandomState(0)
    ext = np.array([100, 101, 102])
    runs = {}
    for f, idx in enumerate((np.array([5, 1]), np.array([3, 0, 4]))):
        p = tmp_path / f"f{f}.npz"
        runs[(f, 0)] = (p, _fake_run(p, task, idx, ext, rng))
    monkeypatch.setattr(aggregate, "jobs_for", lambda name: [("E1eeg", f, 0) for f in (0, 1)])
    monkeypatch.setattr(aggregate, "run_path", lambda t, f, s: runs[(f, s)][0])
    test = aggregate._load_runs("E1eeg", "test")
    assert list(test.index) == [0, 1, 3, 4, 5]
    a0, a1 = runs[(0, 0)][1], runs[(1, 0)][1]
    want = np.concatenate([a0["test/full/C/pred"], a1["test/full/C/pred"]])[np.argsort([5, 1, 3, 0, 4])]
    assert np.allclose(test.data["full"]["C"][0][0], want)
    extp = aggregate._load_runs("E1eeg", "external")
    assert list(extp.index) == [100, 101, 102]
    assert np.allclose(extp.data["full"]["C"][0][0], (a0["external/full/C/pred"] + a1["external/full/C/pred"]) / 2)


def test_primary_family_uses_primary_tests_and_holm(tmp_path, monkeypatch):
    monkeypatch.setattr(aggregate, "RESULTS", tmp_path)
    (tmp_path / "T1.json").write_text(
        json.dumps(
            {
                "primary": {
                    "chan50": {"diff": -0.01, "ci": [-0.02, -0.001], "p": 0.001, "resamples": 10000},
                    "block": {"diff": 0.002, "ci": [-0.001, 0.004], "p": 0.4, "resamples": 10000},
                }
            }
        )
    )
    fam = aggregate.primary_family(["T1"])
    assert set(fam) == {"T1/chan50", "T1/block"}
    assert fam["T1/chan50"]["p_holm"] == 0.002 and fam["T1/block"]["p_holm"] == 0.4
    assert (tmp_path / "primary_family.json").exists()
