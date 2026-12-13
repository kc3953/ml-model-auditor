import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def no_real_key(monkeypatch):
    """Tests must never reach the API."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
