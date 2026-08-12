# LangGraph Integration with Audifact

Audifact provides first-class tracing for LangGraph agents with cryptographic auditability and a tamper-evident ledger.

## Quick Start

```bash
pip install "git+https://github.com/audifact/audifact-sdk.git@v0.5.0[langgraph]"
```

```python
from audifact.langgraph import AudifactTracer
from langgraph.graph import StateGraph, END

# ... build and compile your graph ...
app = graph.compile()

tracer = AudifactTracer(
    api_key="af_YOUR_API_KEY_HERE",
    agent_name="financial-compliance-agent",
    debug=True,
)
traced_app = tracer.wrap(app)
result = traced_app.invoke({"query": "..."})
```

Hosted API (machine traffic): `https://api.audifact.io`. Public proofs live on the site host: `https://audifact.io/e/...`. For local dev, set `AUDIFACT_BASE_URL=http://localhost` (API and site can share the origin).

## Full Example

```python
from typing import Annotated, TypedDict
import operator

from audifact.langgraph import AudifactTracer
from langgraph.graph import END, StateGraph


class AgentState(TypedDict):
    query: str
    market_data: dict
    risk_assessment: dict
    compliance_check: dict
    final_recommendation: str
    messages: Annotated[list, operator.add]


def get_market_data(state: AgentState):
    return {"market_data": {"asset": "AAPL", "price": 245.67, "trend": "bullish"}}


def assess_risk(state: AgentState):
    return {"risk_assessment": {"risk_level": "medium", "confidence": 0.87}}


def compliance_check(state: AgentState):
    return {"compliance_check": {"approved": True, "notes": "SEC compliant"}}


def financial_analyst(state: AgentState):
    return {"final_recommendation": "HOLD on AAPL with medium risk profile."}


def build_financial_agent():
    graph = StateGraph(AgentState)
    graph.add_node("market_data", get_market_data)
    graph.add_node("risk_assessment", assess_risk)
    graph.add_node("compliance", compliance_check)
    graph.add_node("analyst", financial_analyst)

    graph.set_entry_point("market_data")
    graph.add_edge("market_data", "risk_assessment")
    graph.add_edge("risk_assessment", "compliance")
    graph.add_edge("compliance", "analyst")
    graph.add_edge("analyst", END)

    return graph.compile()


if __name__ == "__main__":
    app = build_financial_agent()
    tracer = AudifactTracer(
        api_key="af_YOUR_API_KEY_HERE",
        agent_name="financial-compliance-agent",
    )
    traced_app = tracer.wrap(app)
    result = traced_app.invoke({
        "query": "Should we increase exposure to AAPL given current market conditions?"
    })
    print("Recommendation:", result.get("final_recommendation"))
```

See also `examples/frameworks/langgraph_financial_decision_agent.py`.