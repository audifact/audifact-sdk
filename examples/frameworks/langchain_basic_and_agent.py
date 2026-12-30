#!/usr/bin/env python3
"""
LangChain (core) + Audifact tracer example (LCEL chains + Agents).

Demonstrates:
- Wrapping LCEL / Runnable chains (chain_execution + chain_response)
- Wrapping tool-using agents (agent_execution + agent_response + tool_calls)
- Structured Pydantic outputs in output_json
- include_context=True for private inputs, documents, and tool observations
- include_public_labels and include_public_context stay off. Nothing is public unless you turn them on.

Uses duck-typed stand-ins so it runs without a real LLM.
Submits real signed events when AUDIFACT_API_KEY is set.

Install (from monorepo):
    pip install -e "./sdk[langchain]"

Demo mode (no API key - nothing written to the ledger):
    python sdk/examples/frameworks/langchain_basic_and_agent.py

Local ledger:
    export AUDIFACT_API_KEY=af_...
    export AUDIFACT_BASE_URL=http://localhost:8000
    export AUDIFACT_PUBLIC_BASE_URL=http://localhost:8000   # proof/explorer links
    python sdk/examples/frameworks/langchain_basic_and_agent.py

Production:
    export AUDIFACT_API_KEY=af_...
    export AUDIFACT_BASE_URL=https://api.audifact.io
    export AUDIFACT_PUBLIC_BASE_URL=https://audifact.io
    python sdk/examples/frameworks/langchain_basic_and_agent.py

Agent name (SDK / account label only; public explorer filters by agent id): langchain-demo
"""

from __future__ import annotations

import json
import os
from typing import Any, List, Optional

from pydantic import BaseModel, Field

from audifact.langchain import AudifactLangChainTracer

# Stable agent id for explorer filters / marketing links
AGENT_NAME = os.getenv("AUDIFACT_AGENT_NAME", "langchain-demo")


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
            "output": "RAG agent adoption grew 47% YoY; three notable papers in 2025-2026.",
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

    def log_decision(self, **kwargs):
        rec = dict(kwargs)
        rec["_event_hash"] = "demo-" + str(abs(hash(json.dumps(rec, sort_keys=True, default=str))))[:12]
        self.decisions.append(rec)
        return {"event_hash": rec["_event_hash"]}

    def log_outcome(self, **kwargs):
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

    def log_decision(self, **kwargs):
        result = self._inner.log_decision(**kwargs)
        rec = dict(kwargs)
        rec["_event_hash"] = result.get("event_hash")
        self.decisions.append(rec)
        return result

    def log_outcome(self, **kwargs):
        result = self._inner.log_outcome(**kwargs)
        rec = dict(kwargs)
        rec["_event_hash"] = result.get("event_hash")
        self.outcomes.append(rec)
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _is_demo_mode() -> bool:
    return not os.getenv("AUDIFACT_API_KEY", "").strip()


def _api_base() -> str:
    from audifact.client import DEFAULT_BASE_URL
    return os.getenv("AUDIFACT_BASE_URL", DEFAULT_BASE_URL).rstrip("/")


def _public_base() -> str:
    """Browser URLs (explorer / proofs). Strip api. subdomain when present."""
    explicit = os.getenv("AUDIFACT_PUBLIC_BASE_URL", "").strip()
    if explicit:
        return explicit.rstrip("/")
    api = _api_base()
    # api.audifact.io → audifact.io; localhost unchanged
    if "://" in api:
        scheme, rest = api.split("://", 1)
        host = rest.split("/")[0]
        if host.startswith("api."):
            return f"{scheme}://{host[4:]}"
    return api


def _build_tracer() -> tuple[AudifactLangChainTracer, Any, bool]:
    demo = _is_demo_mode()
    include_context = True
    # Nothing is public unless you turn a public flag on.
    include_public_labels = False
    include_public_context = False

    if demo:
        print("DEMO MODE - no events written to the ledger.")
        print("Set AUDIFACT_API_KEY=af_... to submit signed events.\n")
        collector = EventCollector()
        tracer = AudifactLangChainTracer(
            client=collector,
            debug=True,
            agent_name=AGENT_NAME,
            include_context=include_context,
            include_public_labels=include_public_labels,
            include_public_context=include_public_context,
        )
        return tracer, collector, True

    print(f"REAL MODE - submitting signed events to {_api_base()}")
    print(f"Agent name: {AGENT_NAME}\n")
    tracer = AudifactLangChainTracer(
        api_key=os.environ["AUDIFACT_API_KEY"].strip(),
        base_url=_api_base(),
        debug=True,
        agent_name=AGENT_NAME,
        include_context=include_context,
        include_public_labels=include_public_labels,
        include_public_context=include_public_context,
    )
    recorder = EventRecorder(tracer.client)
    tracer.client = recorder
    return tracer, recorder, False


def _print_events(recorder: Any, demo: bool, *, agent_id: str | None = None) -> None:
    pub = _public_base()
    label = "DEMO MODE - no events written" if demo else "REAL MODE - submitted to ledger"
    print(f"\n=== Events ({label}) - {len(recorder.decisions)} decisions, {len(recorder.outcomes)} outcomes ===\n")

    for i, d in enumerate(recorder.decisions, 1):
        eh = d.get("_event_hash")
        print(f"DECISION #{i}")
        print(f"  event_hash              : {eh}")
        print(f"  decision_type           : {d.get('decision_type')}")
        print(f"  public_decision_label   : {d.get('public_decision_label') or d.get('public_decision')}")
        if not demo and eh and not str(eh).startswith("demo-"):
            print(f"  public proof            : {pub}/e/{eh}")
        print()

    for i, o in enumerate(recorder.outcomes, 1):
        eh = o.get("_event_hash")
        print(f"OUTCOME #{i}")
        print(f"  event_hash              : {eh}")
        print(f"  outcome_type            : {o.get('outcome_type')}")
        print(f"  public_outcome_label    : {o.get('public_outcome_label') or o.get('public_decision')}")
        print(f"  linked_decision         : {o.get('decision_event_hash')}")
        if not demo and eh and not str(eh).startswith("demo-"):
            print(f"  public proof            : {pub}/e/{eh}")
        if o.get("output_json"):
            oj = o["output_json"]
            print(f"  output_json keys        : {list(oj.keys())}")
        print()

    if demo:
        print("DEMO MODE - re-run with AUDIFACT_API_KEY set to write the ledger.")
    else:
        print("REAL MODE - open the public explorer (filter by agent id):")
        if agent_id:
            print(f"  {pub}/explorer?agent_id={agent_id}")
        else:
            print(f"  {pub}/explorer  (use Agent id from a proof page; names are not public)")
        print("  Look for chain_execution / agent_execution and linked outcomes.")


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

    agent_id = None
    if not demo:
        try:
            client = getattr(tracer, "client", None)
            ensure = getattr(client, "ensure_agent", None) if client else None
            if callable(ensure):
                agent_id = ensure(AGENT_NAME)
            # EventRecorder wraps the real client
            if agent_id is None and hasattr(client, "client"):
                ensure = getattr(client.client, "ensure_agent", None)
                if callable(ensure):
                    agent_id = ensure(AGENT_NAME)
            if agent_id is not None:
                agent_id = str(agent_id)
        except Exception:
            agent_id = None

    _print_events(recorder, demo, agent_id=agent_id)


if __name__ == "__main__":
    main()
