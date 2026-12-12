"""St Vincent's University Hospital / UCD sleep apnea database -> E1 confirmation samples.

25 overnight PSGs of adults referred for suspected sleep-disordered breathing. Stages
(R&K, 30 s, from the first epoch of the recording): 0 wake, 1 REM, 2 S1, 3 S2, 4 S3,
5 S4, 6 artefact, 7 indeterminate -> wake, REM, light, light, deep, deep, unscored,
unscored. Channels: rhr, rmssd, sdnn and resp_proxy from the ECG (128 Hz), exactly as
for HMC. The database states that recording dates and times are not available, so
tod_sin stays NaN; there is no wrist motion or skin temperature.
"""

from __future__ import annotations

import numpy as np

from .. import schema
from ..config import TaskConfig
from ..io import edf
from ..paths import DATA
from ..signal import ecg, hrv, resp
from ..signal.filters import bandpass
from ..windows import Sample
from .sleepcommon import EPOCH_S, bin_labels, long_enough, night_windows

NAME = "ucddb"
STAGE_MAP = {0: 0, 1: 3, 2: 1, 3: 1, 4: 2, 5: 2}


def root():
    return DATA / "ucddb"


def subjects() -> list[str]:
    return sorted(p.stem for p in root().glob("ucddb[0-9][0-9][0-9].rec"))


def samples(task: TaskConfig, subject: str) -> list[Sample]:
    codes = [int(t) for t in (root() / f"{subject}_stage.txt").read_text().split() if t.strip().lstrip("-").isdigit()]
    ep_l = np.array([STAGE_MAP.get(c, -1) for c in codes], dtype=np.int64)
    ep_t = np.arange(len(ep_l)) * EPOCH_S
    if not long_enough(ep_l):
        return []
    sig = edf.read_signal(root() / f"{subject}.rec", "ECG")
    spec = task.spec
    step = spec.step_s
    nb = int(np.ceil((ep_t.max() + EPOCH_S) / step))
    edges = np.arange(nb + 1) * step
    peaks = ecg.detect_r_peaks(sig.data, sig.fs)
    stats = hrv.window_stats(hrv.from_peaks(peaks, sig.fs), edges, min_beats=10)
    rr = resp.rate_from_rpeaks(bandpass(sig.data, sig.fs, 5.0, 15.0), peaks, sig.fs, edges)
    series = schema.blank(spec, nb)
    sl = spec.slots
    series[:, sl.index("rhr")] = schema.clip_to_range("rhr", stats[:, 0])
    series[:, sl.index("rmssd")] = schema.clip_to_range("rmssd", stats[:, 1])
    series[:, sl.index("sdnn")] = schema.clip_to_range("sdnn", stats[:, 2])
    series[:, sl.index("resp_proxy")] = schema.clip_to_range("resp_proxy", rr)
    labels = bin_labels(ep_t, ep_l, step, nb)
    return night_windows(task, series, labels, record=subject)
