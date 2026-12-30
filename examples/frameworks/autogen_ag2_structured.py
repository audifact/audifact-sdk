"""
Modern AutoGen / AG2 (0.7+/0.13+ style) + Audifact example with structured output.

This example uses the *current* generation of AutoGen (autogen-agentchat + autogen-ext).
It demonstrates:

- AssistantAgent with output_content_type=Structured Pydantic model
- Capturing both the structured output_json (for Rektaudit outcome) and reasoning
- include_context=True / False modes (same contract as the stable older tracer)
- Clean event + outcome pairs suitable for audit / Rektaudit

Differences from the stable older tracer (pyautogen 0.5.x classic):
- Completely different runtime (async agentchat vs classic GroupChatManager)
- Structured output is first-class via output_content_type (no manual json parsing)
- Team execution via RoundRobinGroupChat / run_stream instead of initiate_chat
- Messages are rich objects (TextMessage, StructuredMessage, etc.)
- Reasoning is explicitly captured alongside the final structured payload

Install (modern stack):
    pip install "autogen-agentchat>=0.7" "autogen-ext[openai]>=0.7" "git+https://github.com/audifact/audifact-sdk.git@v0.6.0[autogen]"

Run:
    OPENAI_API_KEY=sk-... AUDIFACT_API_KEY=af_YOUR_API_KEY_HERE
"""

import asyncio
import os
from typing import Optional

from pydantic import BaseModel, Field

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient

from audifact.autogen.tracer_ag2 import AudifactTracerAG2


class StructuredAnswer(BaseModel):
    """The structured payload we want as the final outcome."""
    answer: str = Field(..., description="The final concise answer")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in the answer")
    key_points: list[str] = Field(default_factory=list, description="2-4 bullet points supporting the answer")


class Reasoning(BaseModel):
    """Optional separate reasoning model (if you want to split thought vs final answer)."""
    thought: str = Field(..., description="Step-by-step reasoning")
    assumptions: list[str] = Field(default_factory=list)


async def main():
    # --- Model client (replace with your provider) ---
    model_client = OpenAIChatCompletionClient(
        model="gpt-4o-mini",
        # api_key=os.getenv("OPENAI_API_KEY"),  # or let it read from env
    )

    # --- Specialist agents using modern structured output ---
    # The analyst will produce a StructuredAnswer directly.
    analyst = AssistantAgent(
        name="analyst",
        model_client=model_client,
        output_content_type=StructuredAnswer,   # <-- modern structured output (0.7+)
        system_message=(
            "You are a careful analyst. Think step by step about the question. "
            "Then output ONLY a StructuredAnswer with a clear answer, confidence, and 2-4 key points. "
            "Be concise and factual."
        ),
    )

    # A critic that also returns structured feedback (optional second structured agent)
    critic = AssistantAgent(
        name="critic",
        model_client=model_client,
        output_content_type=StructuredAnswer,
        system_message=(
            "You are a skeptical critic. Review the analyst's answer for gaps, overconfidence, "
            "or missing context. Output a StructuredAnswer that either improves the original or "
            "explains why it is already solid. Include your own confidence."
        ),
    )

    # --- Create the modern tracer ---
    tracer = AudifactTracerAG2(
        api_key=os.getenv("AUDIFACT_API_KEY", "af_YOUR_API_KEY_HERE"),
        debug=True,
        agent_name="ag2-modern-structured",
        include_context=True,   # private context only. Nothing is public unless you turn it on.
        include_public_labels=False,
        include_public_context=False,
    )

    # Wrap the agents (drop-in replacement)
    traced_analyst = tracer.wrap(analyst)
    traced_critic = tracer.wrap(critic)

    # Register using the official/recommended pattern for autogen-agentchat 0.7.5:
    # Pass concrete StructuredMessage[...] via custom_message_types to RoundRobinGroupChat.
    # This ensures ChatAgentContainer finds them registered and avoids:
    #   "Message type StructuredMessage[...] is not registered"
    # (BaseGroupChat will also auto-register from produced_message_types for wrapped agents.)
    from autogen_agentchat.messages import StructuredMessage
    structured_types = [StructuredMessage[StructuredAnswer]]

    # --- Modern team execution ---
    team = RoundRobinGroupChat(
        participants=[traced_analyst, traced_critic],
        max_turns=4,   # short demo
        custom_message_types=structured_types,
    )

    task = (
        "Question: Why is structured, auditable output important for LLM agents?\n"
        "Analyst: produce a structured answer.\n"
        "Critic: review and improve it if needed."
    )

    print("🚀 Starting modern AG2 structured-output traced run...\n")

    # The Console consumes the stream and prints nicely.
    # All agent turns will be logged by the tracer as decision/outcome pairs.
    await Console(team.run_stream(task=task))

    print("\n✅ Run complete. Check your Audifact dashboard / explorer for the events.")
    print("   - Look for agent_execution + agent_response (with output_json when include_context=True)")
    print("   - The final StructuredAnswer appears cleanly in output_json on the last outcome.")


if __name__ == "__main__":
    asyncio.run(main())
