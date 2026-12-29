"""Live framework script. Not collected unless AUDIFACT_LIVE_TESTS=1.

Running this file directly also requires AUDIFACT_LIVE_TESTS=1.
"""

import os

def test_live_crewai():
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
        api_key="af_YOUR_API_KEY_HERE",
        debug=True,
        agent_name="research-writer-crew"
    )

    traced_crew = tracer.wrap(crew)

    # Run it
    print("🚀 Running Crew with Audifact tracing...\n")
    result = traced_crew.kickoff()

    print("\n=== FINAL OUTPUT ===")
    print(result)


if __name__ == "__main__":
    if os.getenv("AUDIFACT_LIVE_TESTS") != "1":
        raise SystemExit("Set AUDIFACT_LIVE_TESTS=1 to run this script.")
    test_live_crewai()
