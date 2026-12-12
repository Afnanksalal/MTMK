"""Integration tests on the real data (skipped when a dataset is absent)."""

import numpy as np
import pytest

from mtmk import adapters, config, schema
from mtmk.adapters import e4common

from .conftest import need, require

pytestmark = pytest.mark.data

CASES = [
    ("E1", "sleepaccel", "sleepaccel"),
    ("E1", "hmc", "hmc"),
    ("E1eeg", "sleep-edfx-sc", "sleep-edfx"),
    ("E1eeg", "sleep-edfx-st", "sleep-edfx"),
    ("E2", "wesad", "wesad"),
    ("E2", "wearable-stress", "wearable-stress"),
    ("E2act", "ppg-dalia", "ppg-dalia"),
    ("E2cap", "capture24", "capture24"),
    ("E3", "nhanes", "nhanes"),
    ("E4", "nhanes", "nhanes"),
    ("ECG12", "ptb-xl", "ptb-xl"),
    ("ECG1", "cinc2017", "cinc2017"),
]


@pytest.mark.parametrize(("task_name", "dataset", "folder"), CASES)
def test_first_subject_respects_contract(task_name, dataset, folder):
    require(folder)
    task = config.load(task_name)
    a = adapters.get(dataset)
    subs = a.subjects()
    assert subs
    samples = []
    for s in subs[:3]:
        samples.extend(a.samples(task, s))
    assert samples, f"{dataset}: no samples from the first subjects"
    spec = task.spec
    for smp in samples:
        assert smp.x.shape == (spec.steps, spec.n_channels)
        assert smp.x.dtype == np.float32
        assert np.isfinite(smp.x).any()
        if task.kind == "cls":
            assert 0 <= int(smp.y) < len(task.classes)
        else:
            assert np.isfinite(smp.y).any()
    X = np.stack([s.x for s in samples])
    for j, slot in enumerate(spec.slots):
        v = X[:, :, j]
        v = v[np.isfinite(v)]
        if len(v):
            lo, hi = schema.valid_range(schema.channel_for_slot(spec, slot).name, task.units.get(slot))
            assert lo - 1e-6 <= v.min() and v.max() <= hi + 1e-6, slot


@need("wesad", "S2", "S2.pkl")
def test_wesad_crop_alignment_is_exact():
    import pickle
    import zipfile

    from mtmk.io import e4

    with open(adapters.get("wesad").root() / "S2" / "S2.pkl", "rb") as fh:
        d = pickle.load(fh, encoding="latin1")
    with zipfile.ZipFile(adapters.get("wesad").root() / "S2" / "S2_E4_Data.zip") as z:
        bvp = e4.read_signal(z.read("BVP.csv").decode())
    off = e4common.align_offset(d["signal"]["wrist"]["BVP"][:, 0], bvp.data[:, 0])
    seg = d["signal"]["wrist"]["BVP"][:1000, 0]
    assert np.allclose(bvp.data[off : off + 1000, 0], seg)


def test_align_offset_finds_segment():
    full = np.random.RandomState(0).randn(5000)
    assert e4common.align_offset(full[1234:3000], full) == 1234
    with pytest.raises(ValueError):
        e4common.align_offset(np.random.RandomState(1).randn(500), full)


@pytest.mark.parametrize("task_name", config.task_names())
def test_built_task_is_leak_free(task_name):
    from mtmk import data

    try:
        td = data.load(task_name)
    except FileNotFoundError:
        pytest.skip("task not built")
    for f in data.folds(td):
        fi = data.fold_index(td, f)
        for a, b in ((fi.train, fi.test), (fi.val, fi.test), (fi.train, fi.val)):
            assert not set(td.subject[a]) & set(td.subject[b])
        if len(fi.external):
            assert not set(td.subject[fi.external]) & set(td.subject[fi.train])
