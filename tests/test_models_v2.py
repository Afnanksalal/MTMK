"""TDD unit tests for MTMK v2 Dual-Track backbones, SignalConditioner, and TaskData.start."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mtmk import config, data, models
from mtmk import models_v2 as mv2


@pytest.mark.parametrize("task_name", config.task_names())
def test_parameter_budgets_across_all_12_tasks(task_name: str):
    tc = config.load(task_name)
    c = tc.spec.n_channels
    med = np.zeros(c, dtype=np.float32)
    iqr = np.ones(c, dtype=np.float32)
    obs = np.ones(c, dtype=bool)

    edge = mv2.for_task_v2("edge", tc, med, iqr, observed=obs)
    teacher = mv2.for_task_v2("teacher", tc, med, iqr, observed=obs)

    p_edge = models.n_params(edge)
    p_teacher = models.n_params(teacher)

    assert 40_000 <= p_edge < mv2.EDGE_MAX_PARAMS, f"{task_name} edge params={p_edge}"
    assert mv2.TEACHER_MIN_PARAMS <= p_teacher <= mv2.TEACHER_MAX_PARAMS, f"{task_name} teacher params={p_teacher}"


def test_waveform_conditioner_masks_flatline_and_removes_dc_offset():
    tc = config.load("ECG12")
    c = tc.spec.n_channels
    med = np.zeros(c, dtype=np.float32)
    iqr = np.full(c, 0.5, dtype=np.float32)
    net = mv2.for_task_v2("edge", tc, med, iqr, flat_win=64).eval()

    t = np.linspace(0, 10.0, tc.spec.steps, dtype=np.float32)
    wave = (0.8 * np.sin(2 * np.pi * 8.0 * t))[:, None] * np.ones((1, c), dtype=np.float32)
    x = wave[None, :, :].copy()  # [1, 1000, 12]
    m = np.ones_like(x, dtype=np.float32)

    # Inject a 150-sample dead flatline on lead 0 and a +3.5 mV DC offset on all leads
    x_fault = x.copy()
    x_fault[0, 200:350, 0] = 1.2345
    m_clean = net.conditioner.clean_mask(torch.from_numpy(x_fault), torch.from_numpy(m)).numpy()
    assert m_clean[0, 220:340, 0].sum() == 0.0
    assert m_clean[0, :180, 0].mean() == 1.0
    assert m_clean[0, :, 1].mean() == 1.0

    # Pure constant DC shift is removed by symmetric moving-average baseline detrending
    u_base, *_ = net.conditioner(torch.from_numpy(x), torch.from_numpy(m))
    u_dc, *_ = net.conditioner(torch.from_numpy(x + 3.5), torch.from_numpy(m))
    assert torch.max(torch.abs(u_base - u_dc)).item() < 1e-4


def test_all_missing_and_single_lead_produce_finite_outputs():
    tc = config.load("ECG12")
    c = tc.spec.n_channels
    net = mv2.for_task_v2("edge", tc, np.zeros(c, np.float32), np.ones(c, np.float32), flat_win=64).eval()

    x_empty = torch.zeros(2, tc.spec.steps, c)
    m_empty = torch.zeros(2, tc.spec.steps, c)
    out0, feat0, obs0 = net(x_empty, m_empty)
    assert torch.isfinite(out0).all()
    assert torch.isfinite(feat0).all()
    assert torch.isfinite(obs0).all()
    assert (obs0 > 0).all()

    # Single lead I active, other 11 leads NaN/0 with mask 0
    x_lead1 = torch.randn(2, tc.spec.steps, c)
    m_lead1 = torch.zeros(2, tc.spec.steps, c)
    m_lead1[:, :, 0] = 1.0
    out1, feat1, obs1 = net(x_lead1, m_lead1)
    assert torch.isfinite(out1).all()
    assert torch.isfinite(feat1).all()
    assert torch.allclose(obs1, torch.full_like(obs1, 1.0 / 12.0), atol=1e-4)


def test_partial_conv_preserves_activation_scale_under_channel_drop():
    layer = mv2.PartialConv1d(cin=12, cout=8, kernel=3, max_scale=12.0)
    with torch.no_grad():
        layer.conv.weight.fill_(0.25)
        layer.bias.zero_()

    x = torch.ones(1, 20, 12)
    m_full = torch.ones(1, 20, 12)
    m_one = torch.zeros(1, 20, 12)
    m_one[:, :, 0] = 1.0

    y_full, v_full = layer(x, m_full)
    y_one, v_one = layer(x, m_one)
    assert torch.allclose(y_full[:, 5:-5, :], y_one[:, 5:-5, :], atol=1e-5)
    assert (v_full == 1.0).all() and (v_one == 1.0).all()


def test_e4_diurnal_persistence_skip_recovers_observed_means():
    tc = config.load("E4fit")
    c = tc.spec.n_channels
    med = np.full(c, 10.0, dtype=np.float32)
    iqr = np.full(c, 2.0, dtype=np.float32)
    net = mv2.for_task_v2("edge", tc, med, iqr).eval()
    with torch.no_grad():
        for p in net.head.parameters():
            p.zero_()
        net.skip_w24.fill_(0.5)
        net.skip_w168.fill_(0.5)

    # Construct raw input whose first 144h have z=1.0 (raw=12) and last 24h have z=3.0 (raw=16)
    x = torch.full((1, 168, c), 12.0)
    x[:, -24:, :] = 16.0
    m = torch.ones(1, 168, c)
    out, _, _ = net(x, m)
    mean, _ = models.split_reg(out, tc.n_out)
    # z_168 = (144*1 + 24*3)/168 = 216/168, z_24 = 3.0 -> expected = 0.5 * (216/168 + 3.0)
    expected = 0.5 * (216.0 / 168.0 + 3.0)
    assert torch.allclose(mean, torch.full_like(mean, expected), atol=1e-4)


def test_fit_flatline_window_respects_floor_and_clean_quant_runs():
    rng = np.random.RandomState(42)
    X = rng.randn(40, 200, 2).astype(np.float32)
    M = np.ones_like(X, dtype=bool)
    quanta = np.array([0.2, np.nan], dtype=np.float32)
    w = mv2.fit_flatline_window(X, M, quanta, min_frac=0.10, pctl=99.5)
    assert 20 <= w <= 100


def test_taskdata_exposes_start_with_backward_compatible_default():
    tc = config.load("E2")
    X = np.zeros((4, tc.spec.steps, tc.spec.n_channels), dtype=np.float32)
    td = data.TaskData(
        tc,
        X,
        np.ones_like(X, bool),
        np.zeros(4, np.int64),
        np.array(["s0", "s0", "s1", "s1"]),
        np.array(["d"] * 4),
        np.array(["r0", "r0", "r1", "r1"]),
        np.array(["cv"] * 4),
        np.array([0, 0, 1, 1]),
        np.full(tc.spec.n_channels, np.nan),
    )
    assert np.array_equal(td.start, np.arange(4, dtype=np.float64))
