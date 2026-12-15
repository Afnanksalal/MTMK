"""On-device ingest: wearable metrics, ECG files and replayed task windows -> masked [T, C] inputs."""

from .base import IngestAdapter, SlotSample, SlotWindowAdapter, Update
from .ecg_file import LEADS, EcgFileAdapter, EcgShapeError
from .health_connect_map import (
    ALL_MAPS,
    BY_SOURCE,
    MAPPED,
    UNSUPPORTED,
    Kind,
    MetricMap,
    Resolution,
    SlotSupport,
    resolve,
    support_matrix,
)
from .replay import ReplayAdapter, synthesize
from .slots import (
    CLOCK_SLOTS,
    CONSUMER_TASKS,
    DEPLOY_TASKS,
    E4FIT_UNITS,
    TRAINED_SLOTS,
    Profile,
    consumer_profile,
    profile,
    profile_for_input,
)
from .wearable import WearableAdapter

__all__ = [
    "ALL_MAPS",
    "BY_SOURCE",
    "CLOCK_SLOTS",
    "CONSUMER_TASKS",
    "DEPLOY_TASKS",
    "E4FIT_UNITS",
    "LEADS",
    "MAPPED",
    "TRAINED_SLOTS",
    "UNSUPPORTED",
    "EcgFileAdapter",
    "EcgShapeError",
    "IngestAdapter",
    "Kind",
    "MetricMap",
    "Profile",
    "ReplayAdapter",
    "Resolution",
    "SlotSample",
    "SlotSupport",
    "SlotWindowAdapter",
    "Update",
    "WearableAdapter",
    "consumer_profile",
    "profile",
    "profile_for_input",
    "resolve",
    "support_matrix",
    "synthesize",
]
