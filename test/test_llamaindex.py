"""Lightweight LlamaIndex tracer tests (no real LLM or vector DB)."""

import json
from typing import Any, List, Optional

import pytest
from pydantic import BaseModel, Field

from audifact.llamaindex import AudifactLlamaIndexTracer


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


class _MockQE:
    def query(self, query_str: str, **kwargs):
        return type("R", (), {"response": f"answer:{query_str[:20]}", "source_nodes": []})()

    async def aquery(self, query_str: str, **kwargs):
        return self.query(query_str, **kwargs)


class _MockAgent:
    name = "test-agent"

    def chat(self, message: str, **kwargs):
        return type("R", (), {"response": f"done:{message[:15]}", "sources": []})()

    def run(self, message: str, **kwargs):
        return self.chat(message, **kwargs)


class _StructuredAnswer(BaseModel):
    answer: str
    confidence: float = Field(0.9, ge=0.0, le=1.0)


def test_query_error_outcome_send_failure_warns_and_reraises(capsys):
    class FrameworkBroke(RuntimeError):
        pass

    class _Client:
        base_url = "http://127.0.0.1:9"

        def log_decision(self, **kwargs):
            return {"event_hash": "dh-accepted"}

        def log_outcome(self, **kwargs):
            raise RuntimeError("ledger down")

    class _Engine:
        def query(self, query_str, **kwargs):
            raise FrameworkBroke("model exploded")

    tracer = AudifactLlamaIndexTracer(client=_Client())
    tracer.debug = False
    traced = tracer.wrap(_Engine())
    with pytest.raises(FrameworkBroke, match="model exploded") as raised:
        traced.query("What failed?")
    assert str(raised.value) == "model exploded"
    out = capsys.readouterr().out
    assert out.count("WARNING: send failed") == 1
    assert "[AudifactLlamaIndex]" in out
    assert "ledger down" in out


def test_query_engine_emits_retrieval_and_response():
    collector = _Collector()
    tracer = AudifactLlamaIndexTracer(client=collector, include_context=True)
    traced = tracer.wrap(_MockQE())
    traced.query("What is the liability cap?")

    assert len(collector.decisions) == 1
    assert collector.decisions[0]["decision_type"] == "retrieval"
    assert len(collector.outcomes) == 1
    assert collector.outcomes[0]["outcome_type"] == "response"
    assert collector.outcomes[0].get("decision_event_hash")


def test_agent_run_emits_agent_execution():
    collector = _Collector()
    tracer = AudifactLlamaIndexTracer(client=collector, include_context=False)
    traced = tracer.wrap(_MockAgent())
    traced.run("Research topic X")

    assert len(collector.decisions) == 1
    assert collector.decisions[0]["decision_type"] == "agent_execution"
    assert len(collector.outcomes) == 1
    assert collector.outcomes[0]["outcome_type"] == "agent_response"
    assert collector.outcomes[0].get("output_json") is None  # include_context=False


def test_structured_pydantic_in_output_json():
    collector = _Collector()

    class StructuredQE(_MockQE):
        def query(self, query_str: str, **kwargs):
            return type(
                "R",
                (),
                {
                    "response": _StructuredAnswer(answer="capped at 12 months", confidence=0.95),
                    "source_nodes": [],
                },
            )()

    tracer = AudifactLlamaIndexTracer(client=collector, include_context=True)
    traced = tracer.wrap(StructuredQE())
    traced.query("structured please")

    out = collector.outcomes[0]["output_json"]
    assert out is not None
    assert out["answer"] == "capped at 12 months"
    assert out["confidence"] == 0.95


if __name__ == "__main__":
    test_query_engine_emits_retrieval_and_response()
    test_agent_run_emits_agent_execution()
    test_structured_pydantic_in_output_json()
    print("All LlamaIndex tracer tests passed.")