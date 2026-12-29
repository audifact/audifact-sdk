"""Keep pytest off the hosted API and off the user's signing keys.

When AUDIFACT_LIVE_TESTS=1, tests under test/integration/ keep the caller's
base URL, home, and API key. Every other test stays offline.
"""

import atexit
import importlib.util
import os
import tempfile
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "audifact_offline_env",
    Path(__file__).resolve().parent / "offline_env.py",
)
_offline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_offline)
keep_caller_env = _offline.keep_caller_env
remove_tree = _offline.remove_tree

OFFLINE_BASE_URL = "http://127.0.0.1:9"
_PRESERVED_ENV = (
    "HOME",
    "AUDIFACT_BASE_URL",
    "AUDIFACT_API_KEY",
    "API_KEY",
    "AUDIFACT_PRIVATE_KEY_B64",
    "PRIVATE_KEY_B64",
)
# Snapshot before the offline redirect, so live tests can restore the caller.
_ORIGINAL_ENV = {name: os.environ.get(name) for name in _PRESERVED_ENV}
_LIVE_TESTS = os.environ.get("AUDIFACT_LIVE_TESTS") == "1"
_OFFLINE_HOME = tempfile.mkdtemp(prefix="audifact-pytest-home-")

# Applied before test modules are imported, so collection cannot reach production.
os.environ["HOME"] = _OFFLINE_HOME
os.environ["AUDIFACT_BASE_URL"] = OFFLINE_BASE_URL


def _cleanup_offline_home() -> None:
    remove_tree(_OFFLINE_HOME)


def pytest_sessionfinish(session, exitstatus):
    _cleanup_offline_home()


atexit.register(_cleanup_offline_home)


def _restore_caller_env(monkeypatch) -> None:
    for name, value in _ORIGINAL_ENV.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


@pytest.fixture(autouse=True)
def audifact_offline_env(monkeypatch, tmp_path, request):
    node_path = getattr(request.node, "path", "")
    if keep_caller_env(_LIVE_TESTS, node_path):
        _restore_caller_env(monkeypatch)
        return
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
