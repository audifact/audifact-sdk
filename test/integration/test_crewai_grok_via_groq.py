"""Live framework script. Not collected unless AUDIFACT_LIVE_TESTS=1.

Running this file directly also requires AUDIFACT_LIVE_TESTS=1.
"""

import os

def test_live_crewai_grok():
    from crewai import Agent, Task, Crew
    from langchain_groq import ChatGroq
    from audifact.crewai import AudifactTracer

    # Grok via Groq
    llm = ChatGroq(
        model="grok-beta",
        temperature=0.7,
        api_key="gsk_YOUR_GROQ_API_KEY_HERE",
    )

    researcher = Agent(
        role="Senior Researcher",
        goal="Research auditable AI agents",
        backstory="You are an expert researcher",
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    writer = Agent(
        role="Professional Writer",
        goal="Write clear summaries",
        backstory="You are a skilled writer",
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    task1 = Task(
        description="List 3 key reasons why immutable audit trails are important for enterprise AI agents.",
        expected_output="3 bullet points",
        agent=researcher,
    )

    task2 = Task(
        description="Combine the points into one professional paragraph.",
        expected_output="One well-written paragraph",
        agent=writer,
    )

    crew = Crew(
        agents=[researcher, writer],
        tasks=[task1, task2],
        verbose=1,
    )

    tracer = AudifactTracer(
        api_key="af_YOUR_API_KEY_HERE",
        debug=True,
        agent_name="grok-research-crew"
    )

    traced_crew = tracer.wrap(crew)

    print("🚀 Running Crew with Grok...\n")
    result = traced_crew.kickoff()

    print("\n=== FINAL RESULT ===")
    print(result)


if __name__ == "__main__":
    if os.getenv("AUDIFACT_LIVE_TESTS") != "1":
        raise SystemExit("Set AUDIFACT_LIVE_TESTS=1 to run this script.")
    test_live_crewai_grok()
