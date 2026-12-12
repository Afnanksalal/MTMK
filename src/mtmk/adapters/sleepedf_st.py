"""Sleep-EDF telemetry nights (in-hospital; external shift test). See ``sleepedf``."""

from .sleepedf import make

NAME = "sleep-edfx-st"
subjects, samples = make("sleep-telemetry", "ST7", cassette=False)
