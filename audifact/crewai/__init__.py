"""
Audifact CrewAI integration.

Provides AudifactTracer to automatically log CrewAI executions
as auditable decision/outcome events.
"""

__all__ = ["AudifactTracer"]

def __getattr__(name):
    if name == "AudifactTracer":
        try:
            from .tracer import AudifactTracer as _Tracer
            return _Tracer
        except ImportError as e:
            raise ImportError(
                "Audifact CrewAI support requires extra dependencies.\n"
                "Install with: pip install 'git+https://github.com/audifact/audifact-sdk.git@v0.5.1[crewai]'"
            ) from e
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
