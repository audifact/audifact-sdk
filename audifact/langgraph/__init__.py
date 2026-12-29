"""
Audifact LangGraph integration.

Provides AudifactTracer to automatically log LangGraph executions
as auditable decision/outcome events.

Example:
    from audifact.langgraph import AudifactTracer
    from langgraph.graph import StateGraph

    graph = StateGraph(...)
    # Simple for users with API key from signup (recommended)
    traced = AudifactTracer(api_key="af_YOUR_API_KEY_HERE").wrap(graph.compile())
    result = traced.invoke({"input": "..."})
"""

__all__ = ["AudifactTracer"]

def __getattr__(name):
    if name == "AudifactTracer":
        try:
            from .tracer import AudifactTracer as _Tracer
            return _Tracer
        except ImportError as e:
            raise ImportError(
                "Audifact LangGraph support requires extra dependencies.\n"
                "Install with: pip install 'git+https://github.com/audifact/audifact-sdk.git@v0.5.2[langgraph]'"
            ) from e
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
