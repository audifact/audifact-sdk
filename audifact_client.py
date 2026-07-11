"""Backward-compatible import path for the main Audifact monorepo."""

from pathlib import Path
import sys

_sdk_dir = Path(__file__).resolve().parent
if str(_sdk_dir) not in sys.path:
    sys.path.insert(0, str(_sdk_dir))

from audifact.client import AudifactClient, AudifactError, __version__

__all__ = ["AudifactClient", "AudifactError", "__version__"]