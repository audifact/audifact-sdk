"""Decisions shared by the pytest offline guard. No environment changes on import."""

import shutil
from pathlib import Path


def keep_caller_env(live_tests: bool, test_path) -> bool:
    """Live opt-in applies only to tests under test/integration/."""
    parts = Path(str(test_path)).parts
    return bool(live_tests) and "test" in parts and "integration" in parts


def remove_tree(path) -> None:
    shutil.rmtree(path, ignore_errors=True)
