"""
Basic AutoGen + Audifact example (pyautogen 0.5.x classic style)

A clean multi-agent GroupChat using only real AssistantAgents
(researcher -> critic -> writer). A lightweight UserProxy is used
solely to kick off the task; the main conversation and decisions
happen among the specialist agents.

The AudifactTracer instruments the GroupChatManager to emit
group_chat_start / agent_execution / agent_response / group_chat_complete
events for the participating agents.
"""

import autogen
from audifact.autogen import AudifactTracer

# LLM Config (shared by all agents)
llm_config = {
    "config_list": [{
        "model": "gpt-4o-mini",
        "api_key": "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",   # ← CHANGE THIS
    }],
}

# Specialist AssistantAgents (the real participants in the traced group chat)
researcher = autogen.AssistantAgent(
    name="researcher",
    llm_config=llm_config,
    system_message=(
        "You are a careful researcher. When given a topic, provide 3-4 clear, "
        "evidence-oriented points or facts. Be concise and factual."
    ),
)

critic = autogen.AssistantAgent(
    name="critic",
    llm_config=llm_config,
    system_message=(
        "You are a balanced critic. Review the previous research points for "
        "accuracy, gaps, or overstatements. Suggest specific improvements or "
        "counterpoints."
    ),
)

writer = autogen.AssistantAgent(
    name="writer",
    llm_config=llm_config,
    system_message=(
        "You are a clear and engaging writer. Synthesize the research and "
        "critique into one concise, well-structured final summary (max ~120 words). "
        "Make it readable for a general audience."
    ),
)

# Lightweight starter (NOT part of the group chat participants).
# It only injects the initial task message. The conversation and decisions
# flow exclusively among the specialist agents above.
user_proxy = autogen.UserProxyAgent(
    name="user_proxy",
    human_input_mode="NEVER",
    max_consecutive_auto_reply=0,
    code_execution_config=False,
)

# GroupChat contains ONLY the specialist agents. This is the core multi-agent flow.
groupchat = autogen.GroupChat(
    agents=[researcher, critic, writer],
    messages=[],
    max_round=4,                     # short demo: quick rotation through the 3 specialists
    speaker_selection_method="round_robin",  # predictable rotation for demo clarity
)

manager = autogen.GroupChatManager(
    groupchat=groupchat,
    llm_config=llm_config,
)

# Tracing - wrap the GroupChatManager (the orchestrator of the multi-agent run)
tracer = AudifactTracer(
    api_key="af_YOUR_API_KEY_HERE",
    debug=True,
    agent_name="autogen-basic-team",
    # include_context=True,   # uncomment for rich mode (stores full messages under "input" in context_json and outputs in output_json)
)

traced_manager = tracer.wrap(manager)

if __name__ == "__main__":
    print("🚀 Starting traced multi-agent GroupChat (researcher → critic → writer)...\n")
    
    # The UserProxy only delivers the initial task. All subsequent agent_execution
    # and agent_response events come from the three specialist AssistantAgents.
    user_proxy.initiate_chat(
        traced_manager,
        message=(
            "Topic: Why is auditability important for AI agents?\n"
            "Researcher: gather key points.\n"
            "Critic: review and improve them.\n"
            "Writer: deliver a final polished summary."
        ),
    )
    
    print("\n✅ Done. Check your Audifact ledger for the events (multiple agents traced).")
