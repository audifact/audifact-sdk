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


def test_live_crewai():
    support = _load_support()
    api_key = support.require_api_key()

    from crewai import Agent, Task, Crew
    from audifact.crewai import AudifactTracer

    # Define agents
    researcher = Agent(
        role="Senior Researcher",
        goal="Find high-quality information",
        backstory="You are an expert researcher",
        verbose=True,
    )

    writer = Agent(
        role="Professional Writer",
        goal="Write clear, engaging content",
        backstory="You are a skilled technical writer",
        verbose=True,
    )

    # Define tasks
    task1 = Task(
        description="Research the latest developments in auditable AI agents.",
        expected_output="Key findings and trends",
        agent=researcher,
    )

    task2 = Task(
        description="Write a short article based on the research.",
        expected_output="A well-written 300-word article",
        agent=writer,
    )

    # Create crew
    crew = Crew(
        agents=[researcher, writer],
        tasks=[task1, task2],
        verbose=True,
    )

    # Wrap with Audifact
    tracer = AudifactTracer(
        api_key=api_key,
        debug=True,
        agent_name="research-writer-crew"
    )
    accepted = support.watch_event_hashes(tracer)

    traced_crew = tracer.wrap(crew)

    # Run it
    print("🚀 Running Crew with Audifact tracing...\n")
    result = traced_crew.kickoff()

    print("\n=== FINAL OUTPUT ===")
    print(result)
    support.assert_event_accepted(tracer, accepted)


if __name__ == "__main__":
    if os.getenv("AUDIFACT_LIVE_TESTS") != "1":
        raise SystemExit("Set AUDIFACT_LIVE_TESTS=1 to run this script.")
    test_live_crewai()
