"""
LlamaIndex + Audifact tracer example (RAG + Agentic).

Demonstrates the initial LlamaIndex tracer support:

- Wrapping QueryEngine for retrieval-augmented queries (retrieval + response)
- Wrapping Agents (chat / run) with tool call capture
- Structured Pydantic outputs captured in output_json
- include_context=True to include retrieved nodes + tool details
- Sensible public_decision values visible in the explorer

This example uses lightweight duck-typed stand-ins for QueryEngine / Agent so it
runs without a real LLM or vector DB - but still submits *real* signed events to
your Audifact ledger when an API key is provided (same pattern as autogen_ag2_structured.py).

Install (SDK; LlamaIndex optional for real engines):
    pip install "git+https://github.com/audifact/audifact-sdk.git@v0.5.1[llamaindex]"

Demo mode (no API key required - events recorded locally, nothing written to ledger):
    python sdk/examples/frameworks/llamaindex_rag_and_agent.py

Real mode (submits signed events to your Audifact ledger / explorer):
    AUDIFACT_API_KEY=af_YOUR_API_KEY_HERE

Optional:
    AUDIFACT_BASE_URL=http://localhost:8000   # optional; default is https://api.audifact.io

Real LlamaIndex usage (swap mocks for your stack):
    documents = SimpleDirectoryReader(...).load_data()
    index = VectorStoreIndex.from_documents(documents)
    qe = index.as_query_engine(output_cls=Answer)  # optional structured output
    tracer = AudifactLlamaIndexTracer(api_key=..., agent_name="contract-rag", include_context=True)
    traced_qe = tracer.wrap(qe)
    resp = traced_qe.query("Summarize the liability clause...")
"""

import json
import os
from typing import Any, List, Optional

from pydantic import BaseModel, Field

from audifact.client import DEFAULT_BASE_URL, DEFAULT_SITE_URL
from audifact.llamaindex import AudifactLlamaIndexTracer


# -----------------------------
# Example Pydantic models (structured outputs)
# -----------------------------

class RetrievedFact(BaseModel):
    claim: str = Field(..., description="Key fact extracted from source")
    source_id: str = Field(..., description="Node / document id")
    confidence: float = Field(0.8, ge=0.0, le=1.0)


class Answer(BaseModel):
    """Structured final answer for a RAG query."""
    answer: str = Field(..., description="Concise final answer")
    confidence: float = Field(..., ge=0.0, le=1.0)
    key_facts: List[RetrievedFact] = Field(default_factory=list)


# -----------------------------
# Lightweight duck-typed stand-ins (no real LlamaIndex needed)
# -----------------------------

class MockNode:
    def __init__(self, node_id: str, content: str, metadata: Optional[dict] = None):
        self.node_id = node_id
        self._content = content
        self.metadata = metadata or {"source": "contract.pdf", "page": 3}

    def get_content(self) -> str:
        return self._content


class MockSourceNode:
    def __init__(self, node: MockNode, score: float):
        self.node = node
        self.score = score


class MockQueryResponse:
    def __init__(self, text: str, source_nodes: List[MockSourceNode], structured: Optional[BaseModel] = None):
        self.response = structured if structured is not None else text
        self.source_nodes = source_nodes


class MockAgentResponse:
    def __init__(self, text: str, sources: Optional[List[Any]] = None, structured: Optional[BaseModel] = None):
        self.response = structured if structured is not None else text
        self.sources = sources or []


class MockToolOutput:
    def __init__(self, tool_name: str, content: str, raw_output: Any = None):
        self.tool_name = tool_name
        self.content = content
        self.raw_output = raw_output


class MockQueryEngine:
    def __init__(self, name: str = "mock-qe"):
        self.name = name

    def query(self, query_str: str, **kwargs) -> MockQueryResponse:
        n1 = MockNode("node-42", "Liability is capped at 12 months of fees per the MSA section 8.2.")
        n2 = MockNode("node-43", "Indemnification survives termination for 24 months.")
        return MockQueryResponse(
            text="Liability is limited to 12 months fees; indemnification survives 24 months.",
            source_nodes=[MockSourceNode(n1, 0.91), MockSourceNode(n2, 0.84)],
        )

    async def aquery(self, query_str: str, **kwargs) -> MockQueryResponse:
        return self.query(query_str, **kwargs)


class MockAgent:
    def __init__(self, name: str = "research-agent"):
        self.name = name

    def chat(self, message: str, **kwargs) -> MockAgentResponse:
        t1 = MockToolOutput("web_search", "Found 3 recent papers on topic X (2025-2026).", {"hits": 3})
        t2 = MockToolOutput("summarize", "Key trend: adoption of retrieval-augmented agents up 47% YoY.", {"tokens": 184})
        return MockAgentResponse(
            text="RAG agent usage is growing rapidly; three notable papers in the last year.",
            sources=[t1, t2],
        )

    async def achat(self, message: str, **kwargs) -> MockAgentResponse:
        return self.chat(message, **kwargs)


# -----------------------------
# Event recording (demo collector OR live wrapper)
# -----------------------------

class EventCollector:
    """Offline demo mode: records events locally without ledger writes."""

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
        rec["_event_hash"] = "demo-outcome"
        self.outcomes.append(rec)
        return {"status": "ok"}

    def ensure_agent(self, name: str):
        return "demo-agent-id"


class EventRecorder:
    """Wraps a real AudifactClient; forwards submits and records payloads + hashes."""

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
    """Real mode when AUDIFACT_API_KEY is set; otherwise demo (no ledger writes)."""
    return not os.getenv("AUDIFACT_API_KEY", "").strip()


def _build_tracer() -> tuple[AudifactLlamaIndexTracer, Any, bool]:
    """Return (tracer, recorder, is_demo)."""
    demo = _is_demo_mode()
    agent_name = "llamaindex-rag-agent"
    include_context = False

    if demo:
        print("DEMO MODE - no events written to the ledger.")
        print("Set AUDIFACT_API_KEY=af_YOUR_API_KEY_HERE")
        collector = EventCollector()
        tracer = AudifactLlamaIndexTracer(
            client=collector,
            debug=True,
            agent_name=agent_name,
            include_context=include_context,
        )
        return tracer, collector, True

    print("REAL MODE - submitting signed events to Audifact.\n")
    api_key = os.environ["AUDIFACT_API_KEY"].strip()
    base_url = os.getenv("AUDIFACT_BASE_URL", DEFAULT_BASE_URL)

    tracer = AudifactLlamaIndexTracer(
        api_key=api_key,
        base_url=base_url,
        debug=True,
        agent_name=agent_name,
        include_context=include_context,
    )
    recorder = EventRecorder(tracer.client)
    tracer.client = recorder
    return tracer, recorder, False


def _proof_base() -> str:
    """Public proof pages live on the site, not the API host."""
    explicit = (os.getenv("AUDIFACT_PUBLIC_BASE_URL") or "").strip()
    if explicit:
        return explicit.rstrip("/")
    return DEFAULT_SITE_URL.rstrip("/")


def _print_submitted_events(recorder: Any, tracer: AudifactLlamaIndexTracer, demo: bool) -> None:
    agent_id = None
    try:
        agent_id = tracer.client._inner._agent_id_cache if hasattr(tracer.client, "_inner") else tracer.client._agent_id_cache
    except Exception:
        pass
    if not agent_id and hasattr(tracer.client, "ensure_agent"):
        try:
            agent_id = tracer.client.ensure_agent(tracer.agent_name)
        except Exception:
            pass

    proof_base = _proof_base()
    mode_label = "DEMO MODE - no events written" if demo else "REAL MODE - submitted to ledger"

    print(f"\n=== Events ({mode_label}) - {len(recorder.decisions)} decisions, {len(recorder.outcomes)} outcomes ===\n")

    for i, d in enumerate(recorder.decisions, 1):
        eh = d.get("_event_hash")
        print(f"DECISION #{i}")
        print(f"  event_hash     : {eh}")
        print(f"  decision_type  : {d.get('decision_type')}")
        print(f"  public_decision: {d.get('public_decision')}")
        print(f"  context_json   : {list((d.get('context_json') or {}).keys())}")
        if not demo and eh and not str(eh).startswith("demo-"):
            print(f"  proof          : {proof_base}/e/{eh}")
        print()

    for i, o in enumerate(recorder.outcomes, 1):
        eh = o.get("_event_hash")
        print(f"OUTCOME #{i}")
        print(f"  event_hash     : {eh}")
        print(f"  outcome_type   : {o.get('outcome_type')}")
        print(f"  public_decision: {o.get('public_decision')}")
        print(f"  linked_decision: {o.get('decision_event_hash')}")
        if o.get("output_json"):
            oj = o["output_json"]
            print(f"  output_json    : {list(oj.keys())}")
            if "retrieved_nodes" in oj:
                print(f"  retrieved_nodes sample: {oj['retrieved_nodes'][:1]}")
            if "tool_calls" in oj:
                print(f"  tool_calls sample: {oj['tool_calls'][:1]}")
        print()

    if demo:
        print("DEMO MODE - no events written. Re-run with AUDIFACT_API_KEY=af_YOUR_API_KEY_HERE")
    else:
        print("REAL MODE - events submitted. Check your Audifact dashboard / explorer.")
        print("Look for retrieval + response pairs (RAG) and agent_execution + agent_response (agent).")


def main():
    tracer, recorder, demo = _build_tracer()

    print("=== Audifact LlamaIndex Tracer Demo ===\n")

    # 1) Basic RAG (QueryEngine)
    print("--- Basic RAG (QueryEngine) ---")
    traced_qe = tracer.wrap(MockQueryEngine())
    resp1 = traced_qe.query("What is the liability cap and survival period?")
    print("Response (truncated):", str(getattr(resp1, "response", resp1))[:90], "...\n")

    # 2) Structured Pydantic output
    print("--- Structured output (Pydantic via output_cls simulation) ---")
    facts = [
        RetrievedFact(claim="Liability capped at 12 months fees", source_id="node-42", confidence=0.93),
        RetrievedFact(claim="Indemnification survives 24 months after term", source_id="node-43", confidence=0.88),
    ]
    structured_resp = Answer(
        answer="Liability is capped; indemnification survives termination.",
        confidence=0.91,
        key_facts=facts,
    )

    class StructuredQE(MockQueryEngine):
        def query(self, query_str: str, **kwargs):
            n = MockNode("node-42", "Liability...")
            return MockQueryResponse(
                text="ignored-when-structured",
                source_nodes=[MockSourceNode(n, 0.9)],
                structured=structured_resp,
            )

    r2 = tracer.wrap(StructuredQE()).query("Give me a structured summary")
    print("Structured answer:", str(r2.response)[:120], "\n")

    # 3) Agentic workflow (tools)
    print("--- Agentic workflow with tools ---")
    traced_agent = tracer.wrap(MockAgent(name="research-agent"))
    resp3 = traced_agent.chat("Research growth of RAG agents and summarize findings with sources.")
    print("Agent response (truncated):", str(getattr(resp3, "response", resp3))[:90], "...\n")

    _print_submitted_events(recorder, tracer, demo)


if __name__ == "__main__":
    main()
