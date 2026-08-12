"""
Enterprise Financial Decision Agent with Audifact
- High-stakes decisions requiring immutable audit trail
- Multi-step reasoning with tools (market data, risk calc, compliance check)
- Full traceability for regulators / internal audit

WARNING on include_context:
    The AudifactTracer supports include_context=True (opt-in, default=False).
    When enabled it will include full graph inputs in context_json (on decisions)
    and full outputs/results via output_json (on outcomes, stored in event_blobs).
    Small metadata (run ids, durations, token_usage, hashes) stays in metadata_json.
    This is OFF by default precisely to avoid leaking raw/sensitive prompts or state.
    Only enable this for non-sensitive workloads where you explicitly need
    the richer data in the ledger.
"""

from typing import TypedDict, Annotated, Literal
import operator
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from audifact.langgraph import AudifactTracer

# -------------------------------------------------
# State
# -------------------------------------------------
class AgentState(TypedDict):
    query: str
    market_data: dict
    risk_assessment: dict
    compliance_check: dict
    final_recommendation: str
    messages: Annotated[list, operator.add]

# -------------------------------------------------
# Tools (dummy for demo)
# -------------------------------------------------
def get_market_data(state: AgentState):
    """Fetch latest market data for the asset"""
    print("🔍 Fetching market data...")
    return {
        "market_data": {
            "asset": "AAPL",
            "price": 245.67,
            "volatility": 0.23,
            "trend": "bullish"
        }
    }

def assess_risk(state: AgentState):
    """Run risk assessment model"""
    print("⚠️  Assessing risk...")
    return {
        "risk_assessment": {
            "risk_level": "medium",
            "max_drawdown": 0.12,
            "confidence": 0.87
        }
    }

def compliance_check(state: AgentState):
    """Regulatory and policy compliance check"""
    print("📋 Running compliance check...")
    return {
        "compliance_check": {
            "approved": True,
            "restrictions": [],
            "notes": "Compliant with SEC guidelines"
        }
    }

# -------------------------------------------------
# LLM Node (in real code, call your LLM)
# -------------------------------------------------
def financial_analyst(state: AgentState):
    """Core reasoning node"""
    print("🧠 Financial Analyst reasoning...")
    
    # In production: call your LLM with context
    recommendation = (
        f"Based on current data, recommend HOLD on AAPL "
        f"with medium risk profile."
    )
    
    return {
        "final_recommendation": recommendation,
        "messages": [recommendation]
    }

# -------------------------------------------------
# Graph
# -------------------------------------------------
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

# -------------------------------------------------
# Main
# -------------------------------------------------
if __name__ == "__main__":
    app = build_financial_agent()
    
    # Wrap with Audifact (enterprise typically uses explicit API key)
    # include_context=False (default) keeps only hashes/safe metadata for privacy.
    # Set True ONLY if you need full state in context_json and outputs in output_json
    # (data must be non-sensitive).
    tracer = AudifactTracer(
        api_key="af_YOUR_API_KEY_HERE",
        debug=True,
        agent_name="financial-compliance-agent",  # clear agent identity
        #include_context=True,  # opt-in for richer (full) input/output data
    )
    
    traced_app = tracer.wrap(app)
    
    result = traced_app.invoke({
        "query": "Should we increase exposure to AAPL given current market conditions?"
    })
    
    print("\n=== FINAL RECOMMENDATION ===")
    print(result["final_recommendation"])
