"""Helpers for opt-in live framework scripts. No network on import."""

import os


def require_api_key() -> str:
    """Return AUDIFACT_API_KEY, or skip (pytest) / exit (script) if it is missing."""
    key = (os.getenv("AUDIFACT_API_KEY") or "").strip()
    if key:
        return key
    message = "Set AUDIFACT_API_KEY to run this live Audifact test."
    if os.environ.get("PYTEST_CURRENT_TEST"):
        import pytest

        pytest.skip(message)
    raise SystemExit(message)


def require_groq_key() -> str:
    """Return GROQ_API_KEY for the Grok-via-Groq live script."""
    key = (os.getenv("GROQ_API_KEY") or "").strip()
    if key:
        return key
    message = "Set GROQ_API_KEY to run this live Audifact test."
    if os.environ.get("PYTEST_CURRENT_TEST"):
        import pytest

        pytest.skip(message)
    raise SystemExit(message)


def watch_event_hashes(tracer):
    """Record event hashes returned by this tracer's client.log_decision."""
    accepted = []
    client = getattr(tracer, "client", None)
    log_decision = getattr(client, "log_decision", None)
    if log_decision is None:
        return accepted

    def wrapped(*args, **kwargs):
        result = log_decision(*args, **kwargs)
        if isinstance(result, dict) and result.get("event_hash"):
            accepted.append(result["event_hash"])
        return result

    client.log_decision = wrapped
    return accepted


def assert_event_accepted(tracer, accepted) -> None:
    """Fail when the run did not get an accepted event back from Audifact."""
    warned = getattr(tracer, "_audifact_warned", None) or set()
    if "send" in warned:
        raise AssertionError(
            "Audifact send failed, so no event was accepted. "
            "Check AUDIFACT_API_KEY and AUDIFACT_BASE_URL."
        )
    if not accepted:
        raise AssertionError(
            "No Audifact event hash came back. The run did not record an event."
        )
