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

    dec = collector.decisions[0]
    assert not any(key.startswith("public_") for key in dec)
    assert dec["decision_value"] == "mock-chain"
    assert "liability" not in dec["decision_label"].lower()
    assert dec["decision_label"].startswith("Chain run ·")

    out = collector.outcomes[0]
    assert not any(key.startswith("public_") for key in out)
    assert out["outcome_label"] == "Chain result"
    assert "liability" not in out["outcome_label"].lower()


def test_structured_pydantic_output():
    collector = _Collector()

    class StructuredChain(_MockChain):
        def invoke(self, input: Any, **kwargs):
            return _StructuredAnswer(answer="capped at 12 months", confidence=0.94)

    tracer = AudifactLangChainTracer(
        client=collector,
        include_context=True,
        include_public_context=True,
    )
    traced = tracer.wrap(StructuredChain())
    traced.invoke("structured")

    out = collector.outcomes[0]["output_json"]
    assert out["answer"] == "capped at 12 months"
    assert out["confidence"] == 0.94
    pub_out = collector.outcomes[0]["public_output_json"]
    assert pub_out.get("confidence") == 0.94


QUESTION = "What is the liability cap?"


def _public_keys(payload):
    return {key for key in payload if key.startswith("public_")}


def _run_chain(**flags):
    collector = _Collector()
    tracer = AudifactLangChainTracer(client=collector, **flags)
    tracer.wrap(_MockChain()).invoke(QUESTION)
    return collector.decisions[0], collector.outcomes[0]


def test_include_context_alone_publishes_nothing():
    dec, out = _run_chain(include_context=True)
    assert _public_keys(dec) == set()
    assert _public_keys(out) == set()
    assert "liability" in dec["decision_value"].lower()
    assert dec["context_json"]["input"]


def test_defaults_publish_nothing_and_keep_private_text_out():
    dec, out = _run_chain()
    assert _public_keys(dec) == set()
    assert _public_keys(out) == set()
    assert "liability" not in dec["decision_value"].lower()
    assert "liability" not in dec["decision_label"].lower()
    assert "liability" not in out["outcome_label"].lower()
    assert "input" not in dec["context_json"]


def test_include_public_labels_publishes_labels_only():
    dec, out = _run_chain(include_public_labels=True)
    assert dec["public_decision_label"].startswith("Chain run ·")
    assert "public_decision_value" in dec
    assert "public_decision_type" in dec
    assert "public_context_json" not in dec
    assert out["public_outcome_label"].startswith("Chain result")
    assert "public_output_json" not in out
    assert "liability" not in dec["decision_value"].lower()


def test_include_public_context_publishes_json_only():
    dec, out = _run_chain(include_public_context=True)
    assert _public_keys(dec) == {"public_context_json"}
    assert dec["public_context_json"]["framework"] == "langchain"
    assert "input_preview" in dec["public_context_json"]
    assert _public_keys(out) == {"public_output_json"}
    assert out["public_output_json"].get("result_preview")


def test_tracer_inherits_client_flags_and_explicit_false_wins():
    class _Flagged(_Collector):
        include_public_labels = True
        include_public_context = True

    inherited = _Flagged()
    AudifactLangChainTracer(client=inherited).wrap(_MockChain()).invoke(QUESTION)
    assert "public_decision_label" in inherited.decisions[0]
    assert "public_context_json" in inherited.decisions[0]

    overridden = _Flagged()
    AudifactLangChainTracer(
        client=overridden,
        include_public_labels=False,
        include_public_context=False,
    ).wrap(_MockChain()).invoke(QUESTION)
    assert _public_keys(overridden.decisions[0]) == set()
    assert _public_keys(overridden.outcomes[0]) == set()


if __name__ == "__main__":
    test_chain_invoke_emits_chain_execution()
    test_agent_invoke_emits_agent_execution_and_tool_calls()
    test_retriever_emits_retrieval()
    test_chain_response_public_decision_is_clean_and_short()
    test_structured_pydantic_output()
    print("All LangChain tracer tests passed.")