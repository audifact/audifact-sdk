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
    api_key="af_YOUR_API_KEY_HERE",
    debug=True,
    agent_name="minimal-test-crew"
)

traced_crew = tracer.wrap(crew)

print("🚀 Running minimal Crew test...\n")
result = traced_crew.kickoff()

print("\n=== FINAL RESULT ===")
print(result)
