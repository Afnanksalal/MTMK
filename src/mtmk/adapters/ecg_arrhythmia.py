"""Chapman-Shaoxing and Ningbo 12-lead ECG (PhysioNet ecg-arrhythmia 1.0.0). See ``challenge12``."""

from ..paths import DATA
from .challenge12 import make

NAME = "ecg-arrhythmia"


def root():
    return DATA / "ecg-arrhythmia" / "WFDBRecords"


subjects, samples = make(root, "*/*/JS*.hea")
