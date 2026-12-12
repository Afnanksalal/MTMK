"""Sleep-EDF cassette nights (healthy, ambulatory). See ``sleepedf``."""

from .sleepedf import make

NAME = "sleep-edfx-sc"
subjects, samples = make("sleep-cassette", "SC4", cassette=True)
