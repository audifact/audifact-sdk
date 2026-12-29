"""
Audifact LlamaIndex integration.

Provides AudifactLlamaIndexTracer to automatically log LlamaIndex
QueryEngine, Retriever, and Agent executions as auditable decision/outcome events.
"""
__all__ = ["AudifactLlamaIndexTracer"]

def __getattr__(name):
    if name == "AudifactLlamaIndexTracer":
        try:
            from .tracer import AudifactLlamaIndexTracer as _Tracer
            return _Tracer
        except ImportError as e:
            raise ImportError(
                "Audifact LlamaIndex support requires extra dependencies.\n"
                "Install with: pip install 'git+https://github.com/audifact/audifact-sdk.git@v0.5.3[llamaindex]'"
            ) from e
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
