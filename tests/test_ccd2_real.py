"""Real-fault CCD v2 study: endpoint arithmetic and the blind-order guard."""

import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from mtmk import ccd2_real, config


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.RandomState(0)
    y = rng.randint(0, 2, 500)
    s = np.round(rng.randn(500) + y, 1)  # rounded: many ties
    assert ccd2_real.auroc(s, y) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_auroc_is_nan_without_both_classes():
    assert np.isnan(ccd2_real.auroc(np.arange(4.0), np.zeros(4)))


def test_contrast_selects_grades_and_marks_the_faulty_one_positive():
    u = ccd2_real.Units(
        group=np.array(list("aabbc")),
        grade=np.array([0, 1, 2, 0, 2]),
        complete=np.ones(5, bool),
        missing_frac=np.zeros(5),
        reduce=lambda a: a,
    )
    idx, t = ccd2_real._contrast(u, {"positive": [2], "negative": [0]})
    assert idx.tolist() == [0, 2, 3, 4]
    assert t.tolist() == [0, 1, 0, 1]


def test_settings_are_consistent_with_the_tasks():
    st = ccd2_real.settings()
    for task_name, sets in st["sets"].items():
        task = config.load(task_name)
        assert task.kind == "cls"
        for spec in sets.values():
            for c in spec["contrasts"].values():
                assert not set(c["positive"]) & set(c["negative"])
    for t, ds, cname, subset in st["primary"]:
        assert cname in st["sets"][t][ds]["contrasts"]
        assert subset in ("all", "complete")
    assert st["comparator"] == "C" and st["method"] == "CCD2"


def test_evaluation_refuses_changed_or_unhashed_score_files(tmp_path, monkeypatch):
    out, res = tmp_path / "scores", tmp_path / "results"
    monkeypatch.setattr(ccd2_real, "OUT", out)
    monkeypatch.setattr(ccd2_real, "RESULT_DIR", res)
    monkeypatch.setattr(ccd2_real, "jobs", lambda: [("ECG1", 0, 0)])
    p = ccd2_real.out_path("ECG1", 0, 0)
    p.parent.mkdir(parents=True)
    p.write_bytes(b"scores")
    with pytest.raises(RuntimeError, match="hash step"):
        ccd2_real.verify_hashes()
    ccd2_real.score_hashes()
    ccd2_real.verify_hashes()
    assert json.loads((res / "score_hashes.json").read_text())
    p.write_bytes(b"scores, edited after hashing")
    with pytest.raises(RuntimeError, match="changed"):
        ccd2_real.verify_hashes()


def test_hashing_requires_every_score_file(tmp_path, monkeypatch):
    monkeypatch.setattr(ccd2_real, "OUT", tmp_path)
    monkeypatch.setattr(ccd2_real, "RESULT_DIR", tmp_path / "r")
    monkeypatch.setattr(ccd2_real, "jobs", lambda: [("ECG1", 0, 0)])
    with pytest.raises(FileNotFoundError):
        ccd2_real.score_hashes()
