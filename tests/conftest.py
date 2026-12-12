import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mtmk.paths import DATA  # noqa: E402


def need(*parts: str):
    """Decorator: skip the test when a data path is absent."""
    path = DATA.joinpath(*parts)
    return pytest.mark.skipif(not path.exists(), reason=f"needs {path}")


def require(*parts: str) -> None:
    """Inside a test: skip it when a data path is absent."""
    path = DATA.joinpath(*parts)
    if not path.exists():
        pytest.skip(f"needs {path}")
