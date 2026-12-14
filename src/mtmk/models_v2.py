"""MTMK v2 Dual-Track architecture: in-graph SignalConditioner, PartialConv1d stem,
task-matched multi-scale bottleneck Squeeze-and-Excitation residual blocks, mask-aware
triple temporal pooling, and causal diurnal persistence skip for E4 regression.

Every operation uses standard 1-D pooling, standard dense 1-D convolutions (no grouped
dilated convolutions), and linear projections so ``export_v2.py`` builds a native XNNPACK
TFLite graph with numerical parity against PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import ccd2, missingness
from .config import TaskConfig
from .models import n_params

EDGE_MAX_PARAMS = 100_000
TEACHER_MIN_PARAMS = 300_000
TEACHER_MAX_PARAMS = 600_000
DETREND_WIN = 81  # 0.81 s symmetric moving-average baseline detrending at 100 Hz


def fit_flatline_window(
    X: np.ndarray, M: np.ndarray, quanta: np.ndarray, min_frac: float = 0.10, pctl: float = 99.5
) -> int:
    """Training-derived consecutive-equality run threshold (in samples) for waveform flatlines."""
    T = X.shape[1]
    floor = max(16, int(round(min_frac * T)))
    sample_n = min(len(X), 4096)
    if sample_n < len(X):
        idx = np.linspace(0, len(X) - 1, sample_n, dtype=int)
        Xs, Ms = X[idx], M[idx]
    else:
        Xs, Ms = X, M
    Xq = missingness.quantise(Xs, quanta)
    l_clean, _ = ccd2.repeat_runs(Xs, Ms)
    l_quant, _ = ccd2.repeat_runs(Xq, Ms)
    mx = np.concatenate([l_clean.max(axis=(1, 2)), l_quant.max(axis=(1, 2))])
    mx = mx[np.isfinite(mx)]
    est = int(np.ceil(np.percentile(mx, pctl))) + 4 if len(mx) else floor
    return int(min(max(floor, est), max(floor, T // 2)))


class SignalConditioner(nn.Module):
    """Deterministic in-graph cleaning and physiological multi-view feature expansion."""

    def __init__(
        self,
        n_channels: int,
        median: np.ndarray,
        iqr: np.ndarray,
        observed: np.ndarray | None = None,
        crop: int | None = None,
        waveform_clean: bool = False,
        flat_win: int = 96,
        detrend_win: int = DETREND_WIN,
    ):
        super().__init__()
        self.n_channels = int(n_channels)
        self.crop = crop
        self.waveform_clean = bool(waveform_clean)
        self.flat_win = max(4, int(flat_win))
        self.detrend_win = int(detrend_win) if detrend_win % 2 == 1 else int(detrend_win) + 1
        med = np.asarray(median, dtype=np.float32).reshape(1, 1, n_channels)
        iq = np.where(np.asarray(iqr, dtype=np.float32) > 1e-6, iqr, 1.0).astype(np.float32).reshape(1, 1, n_channels)
        obs = np.ones(n_channels, dtype=bool) if observed is None else np.asarray(observed, dtype=bool)
        obs_denom = max(float(obs.mean()), 1.0 / max(1, n_channels))
        self.register_buffer("med", torch.from_numpy(med))
        self.register_buffer("iqr", torch.from_numpy(iq))
        self.register_buffer("obs_denom", torch.tensor(obs_denom, dtype=torch.float32))
        self.out_channels = (2 if self.waveform_clean else 3) * n_channels

    def set_scaler(self, median: np.ndarray, iqr: np.ndarray, observed: np.ndarray | None = None) -> None:
        c = self.n_channels
        med = np.asarray(median, dtype=np.float32).reshape(1, 1, c)
        iq = np.where(np.asarray(iqr, dtype=np.float32) > 1e-6, iqr, 1.0).astype(np.float32).reshape(1, 1, c)
        self.med.copy_(torch.from_numpy(med))
        self.iqr.copy_(torch.from_numpy(iq))
        if observed is not None:
            obs_denom = max(float(np.asarray(observed, dtype=bool).mean()), 1.0 / max(1, c))
            self.obs_denom.fill_(obs_denom)

    def clean_mask(self, v: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """Mask with exact-repeat flatline runs >= ``flat_win`` zeroed out on waveform tasks."""
        mb = (m > 0.5).to(v.dtype)
        T = v.shape[1]
        if not self.waveform_clean or self.flat_win >= T:
            return mb
        w = self.flat_win
        k = w - 1
        eq = ((torch.abs(v[:, 1:, :] - v[:, :-1, :]) <= 1e-6) & (mb[:, 1:, :] > 0.5) & (mb[:, :-1, :] > 0.5)).to(
            v.dtype
        )
        neq = 1.0 - eq.transpose(1, 2)  # [B, C, T-1]
        any_neq = F.max_pool1d(neq, kernel_size=k, stride=1)  # [B, C, T-w+1]
        run_start = (any_neq < 0.5).to(v.dtype)
        padded = F.pad(run_start, (k, k))  # [B, C, T+w-1]
        flat = F.max_pool1d(padded, kernel_size=w, stride=1).transpose(1, 2)  # [B, T, C]
        return mb * (1.0 - flat)

    def forward(
        self, values: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        v = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        m = mask
        if self.crop is not None:
            v, m = v[:, -self.crop :, :], m[:, -self.crop :, :]
        mc = self.clean_mask(v, m)
        obs_frac = torch.clamp(mc.mean(dim=(1, 2)) / self.obs_denom, min=1e-4, max=1.0)

        if self.waveform_clean:
            pad = self.detrend_win // 2
            vo = (v * mc).transpose(1, 2)  # [B, C, T]
            mct = mc.transpose(1, 2)
            avg_v = F.avg_pool1d(F.pad(vo, (pad, pad)), kernel_size=self.detrend_win, stride=1)
            avg_m = F.avg_pool1d(F.pad(mct, (pad, pad)), kernel_size=self.detrend_win, stride=1)
            base = (avg_v / torch.clamp(avg_m, min=1.0 / self.detrend_win)).transpose(1, 2)
            z = torch.clamp((v - base) / self.iqr, -15.0, 15.0) * mc
            env = torch.abs(z) * mc
            u = torch.cat([z, env], dim=-1)
            mu = torch.cat([mc, mc], dim=-1)
            return u, mu, z, mc, obs_frac

        z_raw = torch.clamp((v - self.med) / self.iqr, -12.0, 12.0)
        z1 = z_raw * mc
        cnt = torch.clamp(mc.sum(dim=1, keepdim=True), min=1.0)
        win_mean = z1.sum(dim=1, keepdim=True) / cnt
        z2 = (z_raw - win_mean) * mc
        if v.shape[1] > 1:
            m_pair = mc[:, 1:, :] * mc[:, :-1, :]
            dz_body = (z_raw[:, 1:, :] - z_raw[:, :-1, :]) * m_pair
            dz = torch.cat([torch.zeros_like(z1[:, :1, :]), dz_body], dim=1)
            mdz = torch.cat([torch.zeros_like(mc[:, :1, :]), m_pair], dim=1)
        else:
            dz = torch.zeros_like(z1)
            mdz = torch.zeros_like(mc)
        u = torch.cat([z1, z2, dz], dim=-1)
        mu = torch.cat([mc, mc, mdz], dim=-1)
        return u, mu, z1, mc, obs_frac


class PartialConv1d(nn.Module):
    """Mask-normalized causal 1-D convolution stem without unconstrained mask bias shortcuts."""

    def __init__(self, cin: int, cout: int, kernel: int, stride: int = 1, max_scale: float = 12.0):
        super().__init__()
        self.cin = int(cin)
        self.cout = int(cout)
        self.kernel = int(kernel)
        self.stride = int(stride)
        self.pad = kernel - 1
        self.min_frac = 1.0 / max(1.0, float(max_scale))
        self.conv = nn.Conv1d(cin, cout, kernel_size=kernel, stride=stride, bias=False)
        self.bias = nn.Parameter(torch.zeros(1, cout, 1))
        self.register_buffer("mask_w", torch.full((1, cin, kernel), 1.0 / (cin * kernel), dtype=torch.float32))

    def forward(self, u: torch.Tensor, mu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # u, mu: [B, T, Cin]
        ut = (u * mu).transpose(1, 2)
        mt = mu.transpose(1, 2)
        up = F.pad(ut, (self.pad, 0))
        mp = F.pad(mt, (self.pad, 0))
        raw = self.conv(up)
        frac = F.conv1d(mp, self.mask_w, stride=self.stride)  # [B, 1, T_out]
        valid = (frac > 1e-6).to(u.dtype)
        scale = valid / torch.clamp(frac, min=self.min_frac)
        h = F.relu(raw * scale + self.bias) * valid
        return h, valid  # [B, Cout, T_out], [B, 1, T_out]


class CausalConv1d(nn.Module):
    def __init__(self, cin: int, cout: int, kernel: int, dilation: int = 1, stride: int = 1):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(cin, cout, kernel_size=kernel, dilation=dilation, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))


class SE1d(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        # x: [B, H, T], valid: [B, 1, T]
        denom = torch.clamp(valid.sum(dim=-1), min=1.0)  # [B, 1]
        s = (x * valid).sum(dim=-1) / denom  # [B, H]
        g = torch.sigmoid(self.fc2(F.relu(self.fc1(s)))).unsqueeze(-1)
        return x * g


class MSBottleneckSEBlock(nn.Module):
    """Multi-scale bottleneck residual block with Squeeze-and-Excitation using standard Conv1d."""

    def __init__(self, cin: int, cout: int, k1: int, k2: int, dilation: int = 1, stride: int = 1, dropout: float = 0.1):
        super().__init__()
        b = max(8, (cout // 2) - ((cout // 2) % 2))
        b2 = b // 2
        self.b2 = b2
        self.stride = stride
        self.pool_k = 2 * stride if stride > 1 else 1
        self.in_proj = nn.Conv1d(cin, b, kernel_size=1)
        self.branch1 = CausalConv1d(b2, b2, kernel=k1, dilation=dilation, stride=stride)
        self.branch2 = CausalConv1d(b2, b2, kernel=k2, dilation=dilation, stride=stride)
        self.out_proj = nn.Conv1d(b, cout, kernel_size=1)
        self.se = SE1d(cout, reduction=4)
        self.drop = nn.Dropout(dropout)
        self.skip = (
            nn.Conv1d(cin, cout, kernel_size=1, stride=stride) if (cin != cout or stride != 1) else nn.Identity()
        )

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.stride > 1:
            vp = F.pad(valid, (self.pool_k - 1, 0))
            v_out = F.max_pool1d(vp, kernel_size=self.pool_k, stride=self.stride)
        else:
            v_out = valid
        h = F.relu(self.in_proj(x))
        h1, h2 = h[:, : self.b2, :], h[:, self.b2 :, :]
        b = F.relu(torch.cat([self.branch1(h1), self.branch2(h2)], dim=1))
        out = self.drop(F.relu(self.out_proj(b)))
        out = self.se(out, v_out)
        res = F.relu(out + self.skip(x)) * v_out
        return res, v_out


@dataclass(frozen=True)
class ArchPreset:
    stem_h: int
    stem_k: int
    stem_stride: int
    stages: tuple[tuple[int, int, int, int, int], ...]  # (cout, k1, k2, dilation, stride)
    head_h: int
    dropout: float
    waveform_clean: bool
    persistence_skip: bool


def preset_for(track: str, task: TaskConfig) -> ArchPreset:
    if track not in ("edge", "teacher"):
        raise ValueError(f"track must be 'edge' or 'teacher', got {track!r}")
    is_teacher = track == "teacher"
    ecg = task.input.startswith("ECG")
    ctx = task.window.get("context_bins")
    short = ctx is not None and int(ctx) <= 4
    e4 = task.input == "E4"

    if ecg:
        if is_teacher:
            return ArchPreset(
                stem_h=64,
                stem_k=9,
                stem_stride=4,
                stages=(
                    (128, 5, 11, 1, 2),
                    (204, 3, 7, 1, 1),
                    (204, 3, 7, 2, 1),
                    (204, 3, 7, 4, 1),
                    (204, 3, 7, 8, 1),
                ),
                head_h=128,
                dropout=0.15,
                waveform_clean=True,
                persistence_skip=False,
            )
        return ArchPreset(
            stem_h=40,
            stem_k=9,
            stem_stride=4,
            stages=(
                (64, 5, 11, 1, 2),
                (72, 3, 7, 1, 1),
                (72, 3, 7, 2, 1),
                (72, 3, 7, 4, 1),
            ),
            head_h=64,
            dropout=0.10,
            waveform_clean=True,
            persistence_skip=False,
        )

    if short:
        h = 192 if is_teacher else 72
        n_blocks = 5 if is_teacher else 4
        return ArchPreset(
            stem_h=h,
            stem_k=2,
            stem_stride=1,
            stages=tuple((h, 1, 3, 1, 1) for _ in range(n_blocks)),
            head_h=128 if is_teacher else 64,
            dropout=0.15 if is_teacher else 0.10,
            waveform_clean=False,
            persistence_skip=False,
        )

    if e4:
        h = 176 if is_teacher else 68
        stages = (
            (h, 3, 7, 1, 2),
            (h, 3, 7, 1, 1),
            (h, 3, 5, 2, 1),
            (h, 3, 5, 4, 1),
            (h, 3, 5, 8, 1),
        )
        return ArchPreset(
            stem_h=h,
            stem_k=5,
            stem_stride=2,
            stages=stages,
            head_h=128 if is_teacher else 64,
            dropout=0.15 if is_teacher else 0.10,
            waveform_clean=False,
            persistence_skip=True,
        )

    # Sequence tasks (E1, E1eeg, E1multi, E2cap, E3)
    h = 184 if is_teacher else 68
    dils = (1, 2, 4, 8, 8) if is_teacher else (1, 2, 4, 8)
    return ArchPreset(
        stem_h=h,
        stem_k=3,
        stem_stride=1,
        stages=tuple((h, 3, 5, d, 1) for d in dils),
        head_h=128 if is_teacher else 64,
        dropout=0.15 if is_teacher else 0.10,
        waveform_clean=False,
        persistence_skip=False,
    )


class NetV2(nn.Module):
    """Dual-track v2 network with in-graph cleaning, mask-normalized stem, multi-scale SE blocks,
    mask-aware triple temporal pooling, and optional diurnal persistence skip."""

    def __init__(
        self,
        track: str,
        n_channels: int,
        n_out: int,
        preset: ArchPreset,
        median: np.ndarray,
        iqr: np.ndarray,
        observed: np.ndarray | None = None,
        kind: str = "cls",
        crop: int | None = None,
        flat_win: int = 96,
    ):
        super().__init__()
        self.track = track
        self.kind = kind
        self.n_channels = int(n_channels)
        self.n_out = int(n_out)
        self.crop = crop
        self.preset = preset

        self.conditioner = SignalConditioner(
            n_channels=n_channels,
            median=median,
            iqr=iqr,
            observed=observed,
            crop=crop,
            waveform_clean=preset.waveform_clean,
            flat_win=flat_win,
        )
        self.stem = PartialConv1d(
            self.conditioner.out_channels,
            preset.stem_h,
            kernel=preset.stem_k,
            stride=preset.stem_stride,
            max_scale=float(max(1, n_channels)),
        )
        blocks = []
        c = preset.stem_h
        for cout, k1, k2, dil, st in preset.stages:
            blocks.append(MSBottleneckSEBlock(c, cout, k1, k2, dilation=dil, stride=st, dropout=preset.dropout))
            c = cout
        self.blocks = nn.ModuleList(blocks)
        self.final_h = c
        self.attn_proj = nn.Linear(c, 1)
        self.feat_dim = 3 * c
        out_width = 2 * n_out if kind == "reg" else n_out
        self.head = nn.Sequential(
            nn.Linear(self.feat_dim, preset.head_h),
            nn.ReLU(),
            nn.Dropout(preset.dropout),
            nn.Linear(preset.head_h, out_width),
        )
        if preset.persistence_skip and kind == "reg":
            self.skip_w24 = nn.Parameter(torch.full((1, n_out), 0.5, dtype=torch.float32))
            self.skip_w168 = nn.Parameter(torch.full((1, n_out), 0.5, dtype=torch.float32))
        else:
            self.register_parameter("skip_w24", None)
            self.register_parameter("skip_w168", None)

    def _pool(self, h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        # h: [B, H, T], valid: [B, 1, T]
        h_last = h[:, :, -1]
        denom = torch.clamp(valid.sum(dim=-1), min=1.0)
        h_mean = (h * valid).sum(dim=-1) / denom
        scores = self.attn_proj(h.transpose(1, 2)).squeeze(-1)  # [B, T]
        vmask = valid.squeeze(1) > 0.5
        any_v = vmask.any(dim=1, keepdim=True)
        scores_masked = torch.where(vmask, scores, torch.full_like(scores, -1e9))
        w = torch.softmax(scores_masked, dim=1)
        w = torch.where(any_v, w, torch.zeros_like(w))
        h_attn = (h * w.unsqueeze(1)).sum(dim=-1)
        return torch.cat([h_last, h_mean, h_attn], dim=1)

    def encode(
        self, values: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run conditioner + stem + blocks + pooling. Returns (h_seq [B,H,T'], valid [B,1,T'],
        pooled_feat [B,3H], z_obs [B,T_c,C], m_clean [B,T_c,C], obs_frac [B])."""
        u, mu, z_obs, mc, obs_frac = self.conditioner(values, mask)
        h, valid = self.stem(u, mu)
        for blk in self.blocks:
            h, valid = blk(h, valid)
        feat = self._pool(h, valid)
        return h, valid, feat, z_obs, mc, obs_frac

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, feat, z_obs, mc, obs_frac = self.encode(values, mask)
        out = self.head(feat)
        if self.skip_w24 is not None and self.skip_w168 is not None:
            cnt_all = torch.clamp(mc.sum(dim=1), min=1.0)
            has_all = (mc.sum(dim=1) > 0.5).to(out.dtype)
            mean_all = (z_obs.sum(dim=1) / cnt_all) * has_all
            tail_n = min(24, z_obs.shape[1])
            mc_24 = mc[:, -tail_n:, :]
            z_24 = z_obs[:, -tail_n:, :]
            has_24 = mc_24.sum(dim=1) > 0.5
            mean_24 = torch.where(has_24, z_24.sum(dim=1) / torch.clamp(mc_24.sum(dim=1), min=1.0), mean_all)
            skip = self.skip_w24 * mean_24 + self.skip_w168 * mean_all
            out = torch.cat([out[:, : self.n_out] + skip, out[:, self.n_out :]], dim=1)
        return out, feat, obs_frac

    def backbone_state_dict(self) -> dict[str, torch.Tensor]:
        """Weights transferable from self-supervised pretraining (excludes task scaler & output head)."""
        keep_prefixes = ("stem.", "blocks.", "attn_proj.")
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items() if k.startswith(keep_prefixes)}

    def load_backbone_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        own = self.state_dict()
        for k, v in state.items():
            if k in own and own[k].shape == v.shape:
                own[k].copy_(v)


def for_task_v2(
    track: str,
    task: TaskConfig,
    median: np.ndarray,
    iqr: np.ndarray,
    observed: np.ndarray | None = None,
    flat_win: int = 96,
) -> NetV2:
    spec = task.spec
    ctx = task.window.get("context_bins")
    crop = int(ctx) if ctx is not None and int(ctx) < spec.steps else None
    preset = preset_for(track, task)
    net = NetV2(
        track=track,
        n_channels=spec.n_channels,
        n_out=task.n_out,
        preset=preset,
        median=median,
        iqr=iqr,
        observed=observed,
        kind=task.kind,
        crop=crop,
        flat_win=flat_win,
    )
    p = n_params(net)
    if track == "edge" and p >= EDGE_MAX_PARAMS:
        raise ValueError(f"{task.name} edge NetV2 has {p} params >= {EDGE_MAX_PARAMS}")
    if track == "teacher" and not (TEACHER_MIN_PARAMS <= p <= TEACHER_MAX_PARAMS):
        raise ValueError(
            f"{task.name} teacher NetV2 has {p} params outside [{TEACHER_MIN_PARAMS}, {TEACHER_MAX_PARAMS}]"
        )
    return net
