"""Sleep-EDF Expanded (Kemp et al. 2000) -> E1eeg.

Cassette (SC, healthy, 20 h ambulatory recordings) and telemetry (ST, in-hospital,
temazepam study) are separate adapters so ST can be an external shift test.
Slots: relative EEG band powers of Fpz-Cz (30 s epochs averaged per 5-min bin, >= 5 valid
epochs), emg_log (SC: 1 Hz EMG envelope, mean; ST: 100 Hz raw EMG, RMS), resp_proxy (SC:
oro-nasal respiration rate; ST has no respiration channel), tod_sin from the clock time.
R&K stages map to 4 classes (S1-S2 light, S3-S4 deep); movement and '?' are unscored.
SC nights are trimmed to 30 min before sleep onset and after the last sleep epoch.
Subject id = 2-digit subject number; a subject's two nights share it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import binning, schema
from ..config import TaskConfig
from ..io import edf
from ..paths import DATA
from ..signal import eeg, resp
from ..windows import Sample
from .sleepcommon import EPOCH_S, bin_labels, long_enough, night_windows, stage_code

TRIM_S = 1800.0
MIN_EPOCHS_PER_BIN = 5


def _root() -> Path:
    return DATA / "sleep-edfx"


def _pairs(folder: str, prefix: str) -> dict[str, list[tuple[Path, Path]]]:
    out: dict[str, list[tuple[Path, Path]]] = {}
    d = _root() / folder
    hyps = {p.name[:6]: p for p in d.glob(f"{prefix}*-Hypnogram.edf")}
    for psg in sorted(d.glob(f"{prefix}*-PSG.edf")):
        key = psg.name[:6]
        if key in hyps:
            out.setdefault(psg.name[3:5], []).append((psg, hyps[key]))
    return out


def _epochs(hyp: Path) -> tuple[np.ndarray, np.ndarray]:
    onset, dur, desc, _ = edf.read_annotations(hyp)
    ts, ls = [], []
    for o, d, s in zip(onset, dur, desc):
        n = int(round(d / EPOCH_S))
        if n <= 0:
            continue
        ts.append(o + EPOCH_S * np.arange(n))
        ls.append(np.full(n, stage_code(s), dtype=np.int64))
    return np.concatenate(ts), np.concatenate(ls)


def _night(task: TaskConfig, psg: Path, hyp: Path, cassette: bool) -> list[Sample]:
    ep_t, ep_l = _epochs(hyp)
    t0 = 0.0
    if cassette:
        sleep = np.flatnonzero(ep_l >= 1)
        if len(sleep) == 0:
            return []
        t0 = max(0.0, ep_t[sleep[0]] - TRIM_S)
        t1 = ep_t[sleep[-1]] + EPOCH_S + TRIM_S
        keep = (ep_t >= t0) & (ep_t < t1)
        ep_t, ep_l = ep_t[keep] - t0, ep_l[keep]
    if not long_enough(ep_l):
        return []
    spec = task.spec
    step = spec.step_s
    nb = int(np.ceil((ep_t.max() + EPOCH_S) / step))
    series = schema.blank(spec, nb)
    sl = spec.slots
    e = edf.read_signal(psg, "EEG Fpz-Cz")
    i0 = int(round(t0 * e.fs))
    bp = eeg.epoch_band_powers(e.data[i0:], e.fs)
    m = edf.read_signal(psg, "EMG submental")
    emg = eeg.epoch_emg_log(m.data[int(round(t0 * m.fs)) :], m.fs, envelope=cassette)
    ep_idx = np.arange(len(bp)) * EPOCH_S
    for j, name in enumerate(eeg.BANDS):
        series[:, sl.index(name)] = binning.mean(ep_idx, bp[:, j], 0.0, step, nb, min_count=MIN_EPOCHS_PER_BIN)
    series[:, sl.index("emg_log")] = schema.clip_to_range(
        "emg_log", binning.mean(np.arange(len(emg)) * EPOCH_S, emg, 0.0, step, nb, min_count=MIN_EPOCHS_PER_BIN)
    )
    if cassette:
        r = edf.read_signal(psg, "Resp oro-nasal")
        edges = np.arange(nb + 1) * step
        series[:, sl.index("resp_proxy")] = schema.clip_to_range(
            "resp_proxy", resp.rate_from_signal(r.data, r.fs, edges, t0=-t0)
        )
    st = e.start
    start_h = st.hour + st.minute / 60 + st.second / 3600 + t0 / 3600.0
    tod, _ = binning.clock_features(start_h + (np.arange(nb) * step + step / 2) / 3600.0)
    series[:, sl.index("tod_sin")] = tod
    labels = bin_labels(ep_t, ep_l, step, nb)
    return night_windows(task, series, labels, record=psg.name[:6])


def make(folder: str, prefix: str, cassette: bool):
    def subjects() -> list[str]:
        return sorted(_pairs(folder, prefix))

    def samples(task: TaskConfig, subject: str) -> list[Sample]:
        out: list[Sample] = []
        for psg, hyp in _pairs(folder, prefix)[subject]:
            out.extend(_night(task, psg, hyp, cassette))
        return out

    return subjects, samples
