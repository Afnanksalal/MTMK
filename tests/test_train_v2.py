"""TDD unit tests for Dual-Track curriculum, privileged distillation, and calibration (train_v2)."""

from __future__ import annotations

import numpy as np
import torch

from mtmk import config
from mtmk import models_v2 as mv2
from mtmk import train_v2 as tv2


def test_student_curriculum_includes_single_channel_and_stale_spans():
    tc = config.load("ECG12")
    rng = np.random.RandomState(123)
    t = np.linspace(0, 1, tc.spec.steps, dtype=np.float32)
    X = (np.sin(2 * np.pi * 5 * t)[None, :, None] + 0.1 * rng.randn(200, tc.spec.steps, 12)).astype(np.float32)
    M = np.ones_like(X, dtype=bool)

    Xc, Mc = tv2.curriculum_batch(tc, X, M, rng, mode="student")
    active_per_win = Mc.any(axis=1).sum(axis=1)
    assert (active_per_win == 1).any(), "student curriculum must exercise single-lead / 1-channel layouts"
    # At least some windows receive synthetic stale/freeze spans (X changed while M remained True)
    assert ((Xc != X) & Mc).any(), "student curriculum must include synthetic stale freeze spans"


def test_distill_loss_cls_and_reg_have_finite_gradients():
    # Classification
    s_cls = torch.randn(16, 4, requires_grad=True)
    t_cls = torch.randn(16, 4)
    y_cls = torch.randint(0, 4, (16,))
    loss_c = tv2.distill_loss("cls", s_cls, t_cls, y_cls, n_out=4)
    loss_c.backward()
    assert torch.isfinite(loss_c) and torch.isfinite(s_cls.grad).all()

    # Regression with partial NaN targets
    s_reg = torch.randn(16, 12, requires_grad=True)  # 6 means + 6 logvars
    t_reg = torch.randn(16, 12)
    y_reg = torch.randn(16, 6)
    y_reg[:, 3:] = float("nan")
    loss_r = tv2.distill_loss("reg", s_reg, t_reg, y_reg, n_out=6)
    loss_r.backward()
    assert torch.isfinite(loss_r) and torch.isfinite(s_reg.grad).all()


def test_fit_v2_teacher_and_distilled_student_end_to_end():
    tc = config.load("E2")
    rng = np.random.RandomState(9)
    n, steps, c = 64, tc.spec.steps, tc.spec.n_channels
    X = np.full((n, steps, c), np.nan, dtype=np.float32)
    y = (rng.rand(n) > 0.6).astype(np.int64)
    # Last 3 bins observed (fixed context_bins=3), class 1 shifted upward on slots 0 and 1
    X[:, -3:, :4] = rng.randn(n, 3, 4).astype(np.float32) + (2.0 * y[:, None, None])
    M = np.isfinite(X)
    train_idx = np.arange(0, 48)
    val_idx = np.arange(48, 64)

    med = np.zeros(c, dtype=np.float32)
    iqr = np.ones(c, dtype=np.float32)
    obs = np.array([True, True, True, True, False, False, False])

    teacher = mv2.for_task_v2("teacher", tc, med, iqr, observed=obs)
    teacher, t_info = tv2.fit_v2(tc, "teacher", teacher, X, M, y, train_idx, val_idx, seed=0, max_epochs=4)
    assert np.isfinite(t_info["val_objective"])

    t_out = tv2.predict_v2(teacher, X[train_idx], M[train_idx])[0]
    student = mv2.for_task_v2("edge", tc, med, iqr, observed=obs)
    student, s_info = tv2.fit_v2(
        tc, "edge", student, X, M, y, train_idx, val_idx, seed=0, teacher_out_train=t_out, max_epochs=4
    )
    assert np.isfinite(s_info["val_objective"])
    val_logits, val_obs = tv2.predict_v2(student, X[val_idx], M[val_idx])
    assert val_logits.shape == (len(val_idx), 2) and val_obs.shape == (len(val_idx),)


def test_calibration_v2_never_sacrifices_accuracy_for_tau():
    rng = np.random.RandomState(5)
    # Well-calibrated imbalanced binary predictions where large tau would flip accurate majority calls
    y = (rng.rand(300) > 0.80).astype(np.int64)
    logits = np.column_stack([np.where(y == 0, 1.4, -0.8), np.where(y == 1, 1.2, -1.0)]).astype(np.float32)
    logits += 0.6 * rng.randn(*logits.shape).astype(np.float32)
    pi = np.array([0.80, 0.20], dtype=np.float64)

    cal = tv2.fit_calibration_v2(logits, y, pi)
    p_raw = tv2.softmax_np(logits / cal.temperature)
    p_cal = cal.probs(logits)
    acc_raw = float((p_raw.argmax(1) == y).mean())
    acc_cal = float((p_cal.argmax(1) == y).mean())
    assert acc_cal >= acc_raw - 0.002
