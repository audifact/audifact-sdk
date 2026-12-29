"""Live framework script. Not collected unless AUDIFACT_LIVE_TESTS=1.

Running this file directly also requires AUDIFACT_LIVE_TESTS=1.
"""

import os


def _load_support():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent / "live_support.py"
    spec = importlib.util.spec_from_file_location("audifact_live_support", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_live_crewai_grok():
    support = _load_support()
    api_key = support.require_api_key()
    groq_key = support.require_groq_key()

    from crewai import Agent, Task, Crew
    from langchain_groq import ChatGroq
    from audifact.crewai import AudifactTracer

    # Grok via Groq
    llm = ChatGroq(
        model="grok-beta",
        temperature=0.7,
        api_key=groq_key,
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
        api_key=api_key,
        debug=True,
        agent_name="grok-research-crew"
    )
    accepted = support.watch_event_hashes(tracer)

    traced_crew = tracer.wrap(crew)

    print("🚀 Running Crew with Grok...\n")
    result = traced_crew.kickoff()

    print("\n=== FINAL RESULT ===")
    print(result)
    support.assert_event_accepted(tracer, accepted)


if __name__ == "__main__":
    if os.getenv("AUDIFACT_LIVE_TESTS") != "1":
        raise SystemExit("Set AUDIFACT_LIVE_TESTS=1 to run this script.")
    test_live_crewai_grok()
