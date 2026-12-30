"""
Audifact AutoGen integration.

Provides AudifactTracer to automatically log AutoGen (GroupChat / agents) executions
as auditable decision/outcome events.
"""

__all__ = ["AudifactTracer", "AudifactTracerAG2"]

def __getattr__(name):
    if name == "AudifactTracer":
        try:
            from .tracer import AudifactTracer as _Tracer
            return _Tracer
        except ImportError as e:
            raise ImportError(
                "Audifact AutoGen support requires extra dependencies.\n"
                "Install with: pip install 'git+https://github.com/audifact/audifact-sdk.git@v0.6.0[autogen]'"
            ) from e
    if name == "AudifactTracerAG2":
        try:
            from .tracer_ag2 import AudifactTracerAG2 as _TracerAG2
            return _TracerAG2
        except ImportError as e:
            raise ImportError(
                "Audifact AG2 (modern) support requires extra dependencies.\n"
                "Install with: pip install 'git+https://github.com/audifact/audifact-sdk.git@v0.6.0[autogen]' 'autogen-agentchat>=0.7' 'autogen-ext[openai]>=0.7'"
            ) from e
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
