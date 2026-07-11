"""
LangChain (core) + Audifact tracer example (LCEL chains + Agents).

Demonstrates:
- Wrapping LCEL / Runnable chains (chain_execution + chain_response)
- Wrapping tool-using agents (agent_execution + agent_response + tool_calls)
- Structured Pydantic outputs in output_json
- include_context=True for inputs, documents, and tool observations

Uses duck-typed stand-ins so it runs without a real LLM.
Submits real signed events when AUDIFACT_API_KEY is set.

Install:
    pip install "audifact-sdk[langchain]" "langchain-core>=0.3.0"

Demo mode (no API key — nothing written to ledger):
    python sdk/examples/enterprise/langchain_basic_and_agent.py

Real mode:
    AUDIFACT_API_KEY=af_YOUR_API_KEY_HERE
    AUDIFACT_BASE_URL=https://api.audifact.io   # optional; defaults to http://localhost:8000 for local dev
"""

import json
import os
from typing import Any, List, Optional

from pydantic import BaseModel, Field

from audifact.langchain import AudifactLangChainTracer


class Answer(BaseModel):
    answer: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    sources: List[str] = Field(default_factory=list)


class MockDocument:
    def __init__(self, page_content: str, metadata: Optional[dict] = None):
        self.page_content = page_content
        self.metadata = metadata or {"source": "policy.pdf"}


class MockChain:
    """Duck-typed LCEL-style Runnable."""

    name = "contract-summary-chain"

    def invoke(self, input: Any, **kwargs) -> dict:
        return {
            "output": "Liability is capped at 12 months fees; indemnification survives 24 months.",
            "source_documents": [
                MockDocument("Liability capped at 12 months of fees per MSA §8.2."),
                MockDocument("Indemnification survives 24 months after termination."),
            ],
        }


class MockStructuredChain(MockChain):
    def invoke(self, input: Any, **kwargs):
        return Answer(
            answer="Liability capped; indemnification survives 24 months.",
            confidence=0.92,
            sources=["MSA §8.2", "Indemnification clause"],
        )


class MockAgent:
    """Duck-typed AgentExecutor-style agent."""

    name = "research-agent"
    tools = ["web_search", "summarize"]

    def invoke(self, input: Any, **kwargs) -> dict:
        query = input.get("input", str(input)) if isinstance(input, dict) else str(input)
        action = type(
            "AgentAction",
            (),
            {"tool": "web_search", "tool_input": query, "log": f"Searching: {query[:50]}"},
        )()
        return {
            "output": "RAG agent adoption grew 47% YoY; three notable papers in 2025–2026.",
            "intermediate_steps": [
                (action, "Found 3 papers on retrieval-augmented agents."),
                (
                    type("A2", (), {"tool": "summarize", "tool_input": "papers", "log": "summarize"})(),
                    "Key trend: enterprise RAG + agents converging.",
                ),
            ],
        }


class EventCollector:
    def __init__(self):
        self.decisions: List[dict] = []
        self.outcomes: List[dict] = []

    def submit_decision(self, **kwargs):
        rec = dict(kwargs)
        rec["_event_hash"] = "demo-" + str(abs(hash(json.dumps(rec, sort_keys=True, default=str))))[:12]
        self.decisions.append(rec)
        return {"event_hash": rec["_event_hash"]}

    def submit_outcome(self, **kwargs):
        rec = dict(kwargs)
        self.outcomes.append(rec)
        return {"status": "ok"}

    def ensure_agent(self, name: str):
        return "demo-agent-id"


class EventRecorder:
    def __init__(self, inner: Any):
        self._inner = inner
        self.decisions: List[dict] = []
        self.outcomes: List[dict] = []

    def submit_decision(self, **kwargs):
        result = self._inner.submit_decision(**kwargs)
        rec = dict(kwargs)
        rec["_event_hash"] = result.get("event_hash")
        self.decisions.append(rec)
        return result

    def submit_outcome(self, **kwargs):
        result = self._inner.submit_outcome(**kwargs)
        rec = dict(kwargs)
        rec["_event_hash"] = result.get("event_hash")
        self.outcomes.append(rec)
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _is_demo_mode() -> bool:
    return not os.getenv("AUDIFACT_API_KEY", "").strip()


def _build_tracer() -> tuple[AudifactLangChainTracer, Any, bool]:
    demo = _is_demo_mode()
    agent_name = "langchain-demo"
    include_context = True

    if demo:
        print("DEMO MODE — no events written to the ledger.")
        print("Set AUDIFACT_API_KEY=af_YOUR_API_KEY_HERE")
        collector = EventCollector()
        tracer = AudifactLangChainTracer(
            client=collector,
            debug=True,
            agent_name=agent_name,
            include_context=include_context,
        )
        return tracer, collector, True

    print("REAL MODE — submitting signed events to Audifact.\n")
    tracer = AudifactLangChainTracer(
        api_key=os.environ["AUDIFACT_API_KEY"].strip(),
        base_url=os.getenv("AUDIFACT_BASE_URL", "http://localhost:8000"),
        debug=True,
        agent_name=agent_name,
        include_context=include_context,
    )
    recorder = EventRecorder(tracer.client)
    tracer.client = recorder
    return tracer, recorder, False


def _print_events(recorder: Any, tracer: AudifactLangChainTracer, demo: bool) -> None:
    agent_id = None
    try:
        inner = getattr(tracer.client, "_inner", tracer.client)
        agent_id = getattr(inner, "_agent_id_cache", None)
    except Exception:
        pass

    base = os.getenv("AUDIFACT_BASE_URL", "http://localhost:8000").rstrip("/")
    label = "DEMO MODE — no events written" if demo else "REAL MODE — submitted to ledger"
    print(f"\n=== Events ({label}) — {len(recorder.decisions)} decisions, {len(recorder.outcomes)} outcomes ===\n")

    for i, d in enumerate(recorder.decisions, 1):
        eh = d.get("_event_hash")
        print(f"DECISION #{i}")
        print(f"  event_hash     : {eh}")
        print(f"  decision_type  : {d.get('decision_type')}")
        print(f"  public_decision: {d.get('public_decision')}")
        if not demo and agent_id and eh and not str(eh).startswith("demo-"):
            print(f"  explorer       : {base}/dashboard/explorer?agent_id={agent_id}&event_hash={eh}")
        print()

    for i, o in enumerate(recorder.outcomes, 1):
        print(f"OUTCOME #{i}")
        print(f"  outcome_type   : {o.get('outcome_type')}")
        print(f"  public_decision: {o.get('public_decision')}")
        print(f"  linked_decision: {o.get('decision_event_hash')}")
        if o.get("output_json"):
            oj = o["output_json"]
            print(f"  output_json    : {list(oj.keys())}")
            if "tool_calls" in oj:
                print(f"  tool_calls sample: {oj['tool_calls'][:1]}")
            if "documents" in oj:
                print(f"  documents sample: {oj['documents'][:1]}")
        print()

    if demo:
        print("DEMO MODE — re-run with AUDIFACT_API_KEY=af_YOUR_API_KEY_HERE")
    else:
        print("REAL MODE — check Explorer for chain_execution, agent_execution, and linked outcomes.")


def main():
    tracer, recorder, demo = _build_tracer()
    print("=== Audifact LangChain Tracer Demo ===\n")

    print("--- Basic LCEL chain ---")
    traced_chain = tracer.wrap(MockChain())
    traced_chain.invoke({"input": "What is the liability cap and survival period?"})
    print()

    print("--- Structured output (Pydantic) ---")
    tracer.wrap(MockStructuredChain()).invoke("Give me a structured summary")
    print()

    print("--- Agent with tools ---")
    tracer.wrap(MockAgent()).invoke({"input": "Research RAG agent growth and summarize."})
    print()

    _print_events(recorder, tracer, demo)


if __name__ == "__main__":
    main()
