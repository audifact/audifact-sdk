"""Keep pytest off the hosted API and off the user's signing keys."""

import os
import tempfile

import pytest

OFFLINE_BASE_URL = "http://127.0.0.1:9"

# Applied before test modules are imported, so collection cannot reach production.
os.environ["HOME"] = tempfile.mkdtemp(prefix="audifact-pytest-home-")
os.environ["AUDIFACT_BASE_URL"] = OFFLINE_BASE_URL


@pytest.fixture(autouse=True)
def audifact_offline_env(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AUDIFACT_BASE_URL", OFFLINE_BASE_URL)
    for name in (
        "AUDIFACT_API_KEY",
        "API_KEY",
        "AUDIFACT_PRIVATE_KEY_B64",
        "PRIVATE_KEY_B64",
        "AUDIFACT_LIVE_TESTS",
    ):
        monkeypatch.delenv(name, raising=False)
