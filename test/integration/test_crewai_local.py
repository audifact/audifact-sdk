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


def test_live_crewai_local():
    support = _load_support()
    api_key = support.require_api_key()

    from crewai import Agent, Task, Crew
    from audifact.crewai import AudifactTracer

    # Use string LLM names and disable as much as possible
    researcher = Agent(
        role="Researcher",
        goal="Research topic",
        backstory="Expert",
        llm="gpt-4o-mini",
        allow_delegation=False,
        max_iter=1,
        verbose=False,          # reduce noise
    )

    writer = Agent(
        role="Writer",
        goal="Write summary",
        backstory="Writer",
        llm="gpt-4o-mini",
        allow_delegation=False,
        max_iter=1,
        verbose=False,
    )

    task1 = Task(
        description="Say 'Point 1, Point 2, Point 3' about auditable AI agents.",
        expected_output="Three points",
        agent=researcher,
    )

    task2 = Task(
        description="Combine into one sentence.",
        expected_output="One sentence",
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
        agent_name="minimal-test-crew"
    )
    accepted = support.watch_event_hashes(tracer)

    traced_crew = tracer.wrap(crew)

    print("🚀 Running minimal Crew test...\n")
    result = traced_crew.kickoff()

    print("\n=== FINAL RESULT ===")
    print(result)
    support.assert_event_accepted(tracer, accepted)


if __name__ == "__main__":
    if os.getenv("AUDIFACT_LIVE_TESTS") != "1":
        raise SystemExit("Set AUDIFACT_LIVE_TESTS=1 to run this script.")
    test_live_crewai_local()
