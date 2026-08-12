"""Lightweight LangChain tracer tests (no real LLM)."""

import json
from typing import Any, List

from pydantic import BaseModel, Field

from audifact.langchain import AudifactLangChainTracer


class _Collector:
    def __init__(self):
        self.decisions: List[dict] = []
        self.outcomes: List[dict] = []

    def log_decision(self, **kwargs):
        self.decisions.append(dict(kwargs))
        h = "test-" + str(abs(hash(json.dumps(kwargs, sort_keys=True, default=str))))[:10]
        return {"event_hash": h}

    def log_outcome(self, **kwargs):
        self.outcomes.append(dict(kwargs))
        return {"status": "ok"}


class _MockChain:
    name = "mock-chain"

    def invoke(self, input: Any, **kwargs):
        return {"output": f"answer:{str(input)[:20]}"}


class _MockAgent:
    name = "research-agent"
    tools = ["web_search"]

    def invoke(self, input: Any, **kwargs):
        return {
            "output": "Agent synthesized findings from three sources.",
            "intermediate_steps": [
                (type("A", (), {"tool": "web_search", "tool_input": "RAG trends", "log": "search"})(), "3 papers found"),
            ],
        }


class _MockRetriever:
    def invoke(self, query: str, **kwargs):
        return [
            type("D", (), {"page_content": "Liability capped at 12 months.", "metadata": {"page": 3}})(),
        ]


class _StructuredAnswer(BaseModel):
    answer: str
    confidence: float = Field(0.9, ge=0.0, le=1.0)


def test_chain_invoke_emits_chain_execution():
    collector = _Collector()
    tracer = AudifactLangChainTracer(client=collector, include_context=True)
    traced = tracer.wrap(_MockChain())
    traced.invoke("What is the liability cap?")

    assert len(collector.decisions) == 1
    assert collector.decisions[0]["decision_type"] == "chain_execution"
    assert len(collector.outcomes) == 1
    assert collector.outcomes[0]["outcome_type"] == "chain_response"
    assert collector.outcomes[0].get("decision_event_hash")


def test_agent_invoke_emits_agent_execution_and_tool_calls():
    collector = _Collector()
    tracer = AudifactLangChainTracer(client=collector, include_context=True)
    traced = tracer.wrap(_MockAgent())
    traced.invoke({"input": "Research RAG adoption"})

    assert collector.decisions[0]["decision_type"] == "agent_execution"
    assert collector.outcomes[0]["outcome_type"] == "agent_response"
    out = collector.outcomes[0]["output_json"]
    assert out is not None
    assert "tool_calls" in out
    assert out["tool_calls"][0]["tool_name"] == "web_search"


def test_retriever_emits_retrieval():
    collector = _Collector()
    tracer = AudifactLangChainTracer(client=collector, include_context=False)
    traced = tracer.wrap(_MockRetriever())
    traced.invoke("liability cap")

    assert collector.decisions[0]["decision_type"] == "retrieval"
    assert collector.outcomes[0]["outcome_type"] == "retrieved"
    assert collector.outcomes[0].get("output_json") is None


def test_chain_response_public_decision_is_clean_and_short():
    collector = _Collector()
    tracer = AudifactLangChainTracer(client=collector, include_context=False)
    traced = tracer.wrap(_MockChain())
    traced.invoke("What is the liability cap?")

    dec_pub = collector.decisions[0].get("public_decision_label") or ""
    assert dec_pub.startswith("Chain run ·")
    assert len(dec_pub) <= 90
    assert collector.decisions[0].get("public_context_json")
    assert collector.decisions[0]["public_context_json"].get("framework") == "langchain"

    pub = collector.outcomes[0].get("public_outcome_label") or ""
    assert pub.startswith("Chain result:")
    assert len(pub) <= 90
    assert "liability" in pub.lower() or "answer" in pub.lower() or "capped" in pub.lower()
    assert collector.outcomes[0].get("public_output_json")
    assert collector.outcomes[0]["public_output_json"].get("result_preview")


def test_structured_pydantic_output():
    collector = _Collector()

    class StructuredChain(_MockChain):
        def invoke(self, input: Any, **kwargs):
            return _StructuredAnswer(answer="capped at 12 months", confidence=0.94)

    tracer = AudifactLangChainTracer(client=collector, include_context=True)
    traced = tracer.wrap(StructuredChain())
    traced.invoke("structured")

    out = collector.outcomes[0]["output_json"]
    assert out["answer"] == "capped at 12 months"
    assert out["confidence"] == 0.94
    pub_out = collector.outcomes[0]["public_output_json"]
    assert pub_out.get("confidence") == 0.94


if __name__ == "__main__":
    test_chain_invoke_emits_chain_execution()
    test_agent_invoke_emits_agent_execution_and_tool_calls()
    test_retriever_emits_retrieval()
    test_chain_response_public_decision_is_clean_and_short()
    test_structured_pydantic_output()
    print("All LangChain tracer tests passed.")