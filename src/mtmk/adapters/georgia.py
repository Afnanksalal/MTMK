"""Georgia 12-lead ECG (Challenge 2021 public training slice). See ``challenge12``."""

from ..paths import DATA
from .challenge12 import make

NAME = "georgia"


def root():
    return DATA / "georgia"


subjects, samples = make(root, "g*/E*.hea")
