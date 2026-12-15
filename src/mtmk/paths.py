"""Filesystem locations. Override with MTMK_DATA and MTMK_ARTIFACTS."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
DATA = Path(os.environ.get("MTMK_DATA", ROOT / "data"))
ARTIFACTS = Path(os.environ.get("MTMK_ARTIFACTS", ROOT / "artifacts"))
PROCESSED = ARTIFACTS / "processed"
RUNS = ARTIFACTS / "runs"
MODELS = ARTIFACTS / "models"
EXPORT = ARTIFACTS / "export"
RUNS_V2 = ARTIFACTS / "runs_v2"
MODELS_V2 = ARTIFACTS / "models_v2"
EXPORT_V2 = ARTIFACTS / "export_v2"
DEPLOY = ARTIFACTS / "deploy"
RESULTS = ROOT / "results"
RESULTS_V2 = RESULTS / "v2"


def ensure(*dirs: Path) -> None:
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
