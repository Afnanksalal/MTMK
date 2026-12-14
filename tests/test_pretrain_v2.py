"""TDD unit tests for open-licence cross-cohort self-supervised pretraining (pretrain_v2)."""

from __future__ import annotations

import numpy as np
import pytest

from mtmk import config, data
from mtmk import models_v2 as mv2
from mtmk import pretrain_v2 as pv2


def test_corrupt_mask_keeps_at_least_one_channel_and_creates_targets():
    rng = np.random.RandomState(0)
    M = np.ones((16, 24, 6), dtype=bool)
    mc, mt = pv2.corrupt_mask(M, rng, chan_keep_min=1, span_frac=0.30)
    assert mc.shape == M.shape and mt.shape == M.shape
    # Never adds observations, keeps >= 1 channel per window, and drops a non-empty target set
    assert (~M & mc).sum() == 0
    assert (mc.any(axis=1).sum(axis=1) >= 1).all()
    assert np.array_equal(mt, M & ~mc)
    assert mt.sum() > 0


def test_pretrain_scaler_isolation_on_zero_observed_target_slots():
    tc = config.load("E2cap")  # 7 slots; in real E2cap only activity + circadian exist
    c = tc.spec.n_channels
    # Supervised train_idx only observes slot 4 (activity) and slot 5 (circadian)
    med_sup = np.zeros(c, dtype=np.float32)
    iqr_sup = np.ones(c, dtype=np.float32)
    med_sup[4], iqr_sup[4] = 0.05, 0.04
    obs_sup = np.array([False, False, False, False, True, True, False])

    net = mv2.for_task_v2("edge", tc, med_sup, iqr_sup, observed=obs_sup)

    # Auxiliary pretraining pool populates rhr (slot 1 ~ 75 bpm) and skin_temp (slot 2 ~ 33 degC)
    rng = np.random.RandomState(7)
    X_pre = np.full((48, tc.spec.steps, c), np.nan, dtype=np.float32)
    X_pre[:, :, 1] = 75.0 + 8.0 * rng.randn(48, tc.spec.steps)
    X_pre[:, :, 2] = 33.0 + 1.2 * rng.randn(48, tc.spec.steps)
    X_pre[:, :, 4] = np.abs(0.05 + 0.03 * rng.randn(48, tc.spec.steps))
    M_pre = np.isfinite(X_pre)

    state, info = pv2.pretrain_backbone(net, X_pre, M_pre, epochs=4, batch=16, lr=3e-3, seed=0)
    assert info["loss_end"] < info["loss_start"]
    assert all(not k.startswith("conditioner.") for k in state)

    # Loading pretrained backbone weights into a fresh supervised net leaves supervised scaler untouched
    sup_net = mv2.for_task_v2("edge", tc, med_sup, iqr_sup, observed=obs_sup)
    sup_net.load_backbone_state_dict(state)
    assert np.allclose(sup_net.conditioner.med.numpy().ravel(), med_sup)
    assert np.allclose(sup_net.conditioner.iqr.numpy().ravel(), iqr_sup)


def test_leakage_and_dreamt_guards_reject_forbidden_rows():
    tc = config.load("E2")
    X = np.ones((6, tc.spec.steps, tc.spec.n_channels), dtype=np.float32)
    td_bad = data.TaskData(
        tc,
        X,
        np.ones_like(X, bool),
        np.zeros(6, np.int64),
        np.array(["wesad:S1", "wesad:S1", "dreamt:S002", "wesad:S2", "wesad:S3", "wesad:S4"]),
        np.array(["wesad", "wesad", "dreamt", "wesad", "wesad", "wesad"]),
        np.array(["r"] * 6),
        np.array(["cv"] * 6),
        np.array([0, 0, 0, 1, 1, 1]),
        np.full(tc.spec.n_channels, np.nan),
    )
    # 1. Held-out subject overlap must raise AssertionError
    with pytest.raises(AssertionError, match="overlap"):
        pv2.assert_corpus_clean("E2", np.array(["wesad:S1", "wesad:S9"]), np.array(["wesad", "wesad"]), {"wesad:S9"})

    # 2. DREAMT rows outside E1multi must raise AssertionError (D28, D34)
    with pytest.raises(AssertionError, match="dreamt"):
        pv2.assert_corpus_clean("E2", td_bad.subject[:3], td_bad.dataset[:3], {"wesad:S4"})
