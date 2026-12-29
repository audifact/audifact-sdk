"""Live framework script. Not collected unless AUDIFACT_LIVE_TESTS=1.

Running this file directly also requires AUDIFACT_LIVE_TESTS=1.
"""

import os

def test_live_crewai_groq():
    from crewai import Agent, Task, Crew
    from audifact.crewai import AudifactTracer

    researcher = Agent(
        role="Senior Researcher",
        goal="Research the latest developments in auditable AI agents",
        backstory="You are a world-class AI researcher",
        llm="groq/llama-3.1-8b-instant",   # smaller, more stable model
        allow_delegation=False,
        max_iter=2,
        verbose=True,
    )

    writer = Agent(
        role="Professional Writer",
        goal="Write clear summaries",
        backstory="You turn technical points into readable content",
        llm="groq/llama-3.1-8b-instant",
        allow_delegation=False,
        max_iter=2,
        verbose=True,
    )

    task1 = Task(
        description="List 3 key points about auditable AI agents.",
        expected_output="Bullet list of 3 points",
        agent=researcher,
    )

    task2 = Task(
        description="Combine the 3 points into one coherent paragraph.",
        expected_output="One paragraph summary",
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
        agent_name="groq-stable-test"
    )

    traced_crew = tracer.wrap(crew)

    print("🚀 Running Crew with Groq (stable model)...\n")
    result = traced_crew.kickoff()

    print("\n=== FINAL RESULT ===")
    print(result)


if __name__ == "__main__":
    if os.getenv("AUDIFACT_LIVE_TESTS") != "1":
        raise SystemExit("Set AUDIFACT_LIVE_TESTS=1 to run this script.")
    test_live_crewai_groq()
