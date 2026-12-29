"""Live framework script. Not collected unless AUDIFACT_LIVE_TESTS=1.

Running this file directly also requires AUDIFACT_LIVE_TESTS=1.
"""

import os

def test_live_langgraph():
    from langgraph.graph import StateGraph, END
    from typing import TypedDict, Annotated
    import operator
    from audifact.langgraph import AudifactTracer

    # Simple state
    class State(TypedDict):
        messages: Annotated[list, operator.add]
        next: str

    # Nodes
    def call_llm(state: State):
        print("LLM called")
        return {"messages": ["LLM response"]}

    def call_tool(state: State):
        print("Tool called")
        return {"messages": ["Tool result"]}

    def route(state: State):
        print("Route decision")
        return "tool" if "tool" in state.get("messages", [""])[-1] else "end"

    # Build graph
    graph = StateGraph(State)
    graph.add_node("llm", call_llm)
    graph.add_node("tool", call_tool)
    graph.add_conditional_edges("llm", route, {"tool": "tool", "end": END})
    graph.add_edge("tool", END)
    graph.set_entry_point("llm")

    compiled = graph.compile()

    # Use the adapter
    tracer = AudifactTracer(
        api_key="af_YOUR_API_KEY_HERE",
        debug=True
    )
    traced_app = tracer.wrap(compiled)

    # Run a flow that hits multiple paths
    result = traced_app.invoke({"messages": ["Hello"]})
    print("Final result:", result)

    # Run another with tool path
    result2 = traced_app.invoke({"messages": ["Use tool"]})
    print("Tool path result:", result2)


if __name__ == "__main__":
    if os.getenv("AUDIFACT_LIVE_TESTS") != "1":
        raise SystemExit("Set AUDIFACT_LIVE_TESTS=1 to run this script.")
    test_live_langgraph()
