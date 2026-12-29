"""Live framework scripts. Collected only when AUDIFACT_LIVE_TESTS=1."""

import os

if os.getenv("AUDIFACT_LIVE_TESTS") != "1":
    collect_ignore_glob = ["*.py"]
