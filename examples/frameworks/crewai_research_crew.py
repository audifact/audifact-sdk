"""
Audifact + CrewAI Demo - Realistic Research Crew
Shows full decision + outcome audit trail

WARNING on include_context:
    The AudifactTracer supports include_context=True (opt-in, default=False).
    When enabled it will include full task/agent inputs in context_json (on decisions)
    and full outputs/results via output_json (on outcomes) -- which is stored in
    the centralized event_blobs for rich tracing. Small metadata (latency, ids, hashes)
    stays in metadata_json. This is OFF by default precisely to avoid leaking
    raw/sensitive prompts or state.
    Only enable this for non-sensitive workloads where you explicitly need
    the richer data in the ledger.
"""
from crewai import Agent, Task, Crew
from audifact.crewai import AudifactTracer

# === Agents ===
researcher = Agent(
    role="Senior Researcher",
    goal="Find accurate and up-to-date information",
    backstory="You are a meticulous researcher with 15 years experience",
    llm="gpt-4o-mini",
    allow_delegation=False,
    verbose=True,
)

analyst = Agent(
    role="Strategic Analyst",
    goal="Synthesize insights and identify implications",
    backstory="You turn raw data into actionable strategic insights",
    llm="gpt-4o-mini",
    allow_delegation=False,
    verbose=True,
)

writer = Agent(
    role="Professional Technical Writer",
    goal="Create clear, professional reports",
    backstory="You write executive-level summaries and reports",
    llm="gpt-4o-mini",
    allow_delegation=False,
    verbose=True,
)

# === Tasks ===
task1 = Task(
    description="Research the current state and key benefits of auditable AI agents.",
    expected_output="3-5 key findings with sources/trends",
    agent=researcher,
)

task2 = Task(
    description="Analyze the research and identify business + risk implications for enterprise adoption.",
    expected_output="Strategic insights and recommendations",
    agent=analyst,
)

task3 = Task(
    description="Write a concise executive summary (250-350 words) based on the research and analysis.",
    expected_output="Professional executive summary",
    agent=writer,
)

crew = Crew(
    agents=[researcher, analyst, writer],
    tasks=[task1, task2, task3],
    verbose=1,
)

# === Audifact Tracing ===
# include_context=False (default) keeps private events to hashes and structure.
# Set True ONLY if you need full context in context_json and full outputs in output_json
# (data must be non-sensitive). Nothing is public unless you turn a public flag on.
tracer = AudifactTracer(
    api_key="af_YOUR_API_KEY_HERE",
    # Default is https://api.audifact.io. For local: base_url="http://localhost:8000"
    debug=True,
    agent_name="auditable-research-crew",
    #include_context=True,  # private input/output only
    include_public_labels=False,
    include_public_context=False,
)

traced_crew = tracer.wrap(crew)

print("🚀 Running Realistic Auditable Research Crew...\n")
result = traced_crew.kickoff()

print("\n=== FINAL EXECUTIVE SUMMARY ===")
print(result)
