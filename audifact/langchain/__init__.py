"""
Audifact LangChain (core) integration.

Provides AudifactLangChainTracer to automatically log LangChain LCEL chains,
retrievers, and agent executors as auditable decision/outcome events.
"""
__all__ = ["AudifactLangChainTracer"]

def __getattr__(name):
    if name == "AudifactLangChainTracer":
        try:
            from .tracer import AudifactLangChainTracer as _Tracer
            return _Tracer
        except ImportError as e:
            raise ImportError(
                "Audifact LangChain support requires extra dependencies.\n"
                "Install with: pip install 'git+https://github.com/audifact/audifact-sdk.git@v0.6.0[langchain]'"
            ) from e
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")