"""HMC sleep staging database (Alvarez-Estevez and Rijsman 2021) -> E1.

151 clinical PSG nights scored in AASM stages, ECG at 256 Hz. Channels: rhr, rmssd and
sdnn from ECG R-peaks (Pan-Tompkins detector, cleaned IBIs, >= 10 valid beats per bin),
resp_proxy from ECG-derived respiration, tod_sin from the recording's clock time (dates
are anonymised, times are not). No wrist motion or skin temperature: activity,
movement_var and skin_temp stay NaN.
"""

from __future__ import annotations

import numpy as np

from .. import binning, schema
from ..config import TaskConfig
from ..io import edf
from ..paths import DATA
from ..signal import ecg, hrv, resp
from ..signal.filters import bandpass
from ..windows import Sample
from .sleepcommon import EPOCH_S, bin_labels, long_enough, night_windows, stage_code

NAME = "hmc"


def root():
    return DATA / "hmc" / "recordings"


def subjects() -> list[str]:
    return sorted(p.stem for p in root().glob("SN[0-9][0-9][0-9].edf"))


def samples(task: TaskConfig, subject: str) -> list[Sample]:
    onset, dur, desc, _ = edf.read_annotations(root() / f"{subject}_sleepscoring.edf")
    stage = np.array([stage_code(d) for d in desc])
    is_stage = (dur == EPOCH_S) & np.char.startswith(desc.astype(str), "Sleep stage")
    ep_t, ep_l = onset[is_stage], stage[is_stage]
    if not long_enough(ep_l):
        return []
    sig = edf.read_signal(root() / f"{subject}.edf", "ECG")
    spec = task.spec
    step = spec.step_s
    nb = int(np.ceil((ep_t.max() + EPOCH_S) / step))
    edges = np.arange(nb + 1) * step
    peaks = ecg.detect_r_peaks(sig.data, sig.fs)
    stats = hrv.window_stats(hrv.from_peaks(peaks, sig.fs), edges, min_beats=10)
    filt = bandpass(sig.data, sig.fs, 5.0, 15.0)
    rr = resp.rate_from_rpeaks(filt, peaks, sig.fs, edges)
    start_h = sig.start.hour + sig.start.minute / 60 + sig.start.second / 3600
    tod, _ = binning.clock_features(start_h + (edges[:-1] + step / 2) / 3600.0)
    series = schema.blank(spec, nb)
    sl = spec.slots
    series[:, sl.index("rhr")] = schema.clip_to_range("rhr", stats[:, 0])
    series[:, sl.index("rmssd")] = schema.clip_to_range("rmssd", stats[:, 1])
    series[:, sl.index("sdnn")] = schema.clip_to_range("sdnn", stats[:, 2])
    series[:, sl.index("resp_proxy")] = schema.clip_to_range("resp_proxy", rr)
    series[:, sl.index("tod_sin")] = tod
    labels = bin_labels(ep_t, ep_l, step, nb)
    return night_windows(task, series, labels, record=subject)
