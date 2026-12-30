"""Default tracer events must not put user data in public fields.

Every run uses fake framework objects and a fake client. No events are sent.
Copy this file to sdk/test/ to run it with the SDK test suite.
"""

import asyncio
import copy
import json
import socket
import sys
from types import ModuleType, SimpleNamespace
from uuid import uuid4

import pytest


_KINDS = (
    "input",
    "output",
    "query",
    "message",
    "tool_args",
    "tool_result",
    "document",
    "source",
    "error",
    "task",
)
# Unique within the first 12 characters, so truncated previews are identified.
S = {
    kind: f"SECRET_{index:02d}_SENTINEL_{index}"
    for index, kind in enumerate(_KINDS, start=1)
}


class _Collector:
    base_url = "http://127.0.0.1:9"

    def __init__(self):
        self.decisions = []
        self.outcomes = []

    def log_decision(self, **kwargs):
        self.decisions.append(copy.deepcopy(kwargs))
        return {"event_hash": f"{len(self.decisions):064x}"}

    def log_outcome(self, **kwargs):
        self.outcomes.append(copy.deepcopy(kwargs))
        return {"event_hash": f"{1000 + len(self.outcomes):064x}"}

    def submit_event(self, *args, **kwargs):
        raise AssertionError("tracer bypassed log_decision/log_outcome")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("network access is not allowed in this test")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


def _strings(value):
    """Yield every nested key and value, including JSON stored as a string."""
    if value is None:
        return
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, bytes):
        yield value.decode("utf-8", "replace")
    elif isinstance(value, str):
        yield value
        try:
            decoded = json.loads(value)
        except ValueError:
            return
        if isinstance(decoded, (dict, list)):
            yield from _strings(decoded)
    else:
        yield str(value)


def find_public_leaks(fields):
    leaks = []
    for name, value in fields.items():
        if not name.startswith("public_"):
            continue
        for text in _strings(value):
            for kind, sentinel in S.items():
                # Any 12 consecutive characters, to catch truncation at either end.
                fragments = {
                    sentinel[i : i + 12] for i in range(len(sentinel) - 11)
                }
                if any(fragment in text for fragment in fragments):
                    leaks.append((name, kind))
    return sorted(set(leaks))


def _module(monkeypatch, name, **attrs):
    module = ModuleType(name)
    module.__path__ = []
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _langchain(cls, options, mp, variant):
    results = {
        "chain": {
            "answer": S["output"],
            "sources": [S["source"]],
            "documents": [{"text": S["document"]}],
            "tool_calls": [
                {"tool_name": "lookup", "tool_input": S["tool_args"], "observation": S["tool_result"]}
            ],
        },
        "tool-output": {
            "tool_calls": [
                {"tool_name": "lookup", "tool_input": S["tool_args"], "observation": S["tool_result"]}
            ],
            "sources": [S["source"]],
        },
        "agent": {
            "output": S["output"],
            "intermediate_steps": [
                (
                    SimpleNamespace(tool="lookup", tool_input=S["tool_args"], log=S["input"]),
                    S["tool_result"],
                )
            ],
        },
        "retriever": [
            SimpleNamespace(page_content=S["document"], metadata={"source": S["source"]})
        ],
    }

    def invoke(self, input, **kwargs):
        if variant == "error":
            raise RuntimeError(S["error"])
        return results[variant]

    async def ainvoke(self, input, **kwargs):
        return invoke(self, input)

    class Chain:
        name = "test-chain"

    class Agent(Chain):
        tools = ["lookup"]

    class Retriever(Chain):
        pass

    target_cls = {"agent": Agent, "retriever": Retriever}.get(variant, Chain)
    target_cls.invoke = invoke
    target_cls.ainvoke = ainvoke

    traced = cls(**options).wrap(target_cls())
    inp = S["input"]
    if variant == "retriever":
        inp = S["query"]
    elif variant == "agent":
        inp = {"messages": [{"role": "user", "content": S["message"]}]}
    try:
        if variant == "tool-output":
            asyncio.run(traced.ainvoke({"input": inp}))
        else:
            traced.invoke(inp)
    except RuntimeError as exc:
        if variant != "error" or str(exc) != S["error"]:
            raise


def _llamaindex(cls, options, mp, variant):
    class Node:
        node_id = "node-1"
        score = 0.9
        metadata = {}

        def get_content(self):
            return S["document"]

    node = Node()
    response = SimpleNamespace(
        response=S["output"],
        source_nodes=[SimpleNamespace(node=node, score=0.9)],
        sources=[SimpleNamespace(tool_name="lookup", content=S["tool_result"])],
    )

    def fail_if_needed():
        if variant == "error":
            raise RuntimeError(S["error"])

    class QueryEngine:
        def query(self, query_str, **kwargs):
            fail_if_needed()
            return response

        async def aquery(self, query_str, **kwargs):
            return self.query(query_str, **kwargs)

    class Retriever:
        def retrieve(self, query_str, **kwargs):
            return [node]

        async def aretrieve(self, query_str, **kwargs):
            return [node]

    class Agent:
        name = "test-agent"

        def chat(self, message, **kwargs):
            return response

        async def achat(self, message, **kwargs):
            return response

    tracer = cls(**options)
    try:
        if variant in ("query", "error"):
            tracer.wrap(QueryEngine()).query(S["query"])
        elif variant == "aquery":
            asyncio.run(tracer.wrap(QueryEngine()).aquery(S["query"]))
        elif variant == "retrieve":
            tracer.wrap(Retriever()).retrieve(S["query"])
        elif variant == "aretrieve":
            asyncio.run(tracer.wrap(Retriever()).aretrieve(S["query"]))
        elif variant == "chat":
            tracer.wrap(Agent()).chat(S["message"])
        elif variant == "achat":
            asyncio.run(tracer.wrap(Agent()).achat(S["message"]))
    except RuntimeError as exc:
        if variant != "error" or str(exc) != S["error"]:
            raise


def _langgraph(cls, options, mp, variant):
    from audifact.langgraph import tracer as module

    class Graph:
        def invoke(self, input, config=None):
            h = config["callbacks"][-1]
            root, node, llm, tool, failed = (uuid4() for _ in range(5))
            h.on_chain_start({"name": "graph"}, input, run_id=root)
            h.on_chain_start(
                {"name": "node"}, input, run_id=node, parent_run_id=root,
                metadata={"langgraph_node": "review"},
            )
            h.on_chain_end({"output": S["output"]}, run_id=node)
            h.on_llm_start(
                {"name": "model"}, [S["message"]], run_id=llm, parent_run_id=root,
                invocation_params={"model": "test-model"},
            )
            h.on_llm_end(
                SimpleNamespace(
                    llm_output={}, generations=[[SimpleNamespace(text=S["output"])]]
                ),
                run_id=llm,
            )
            h.on_tool_start(
                {"name": "lookup"}, {"argument": S["tool_args"]},
                run_id=tool, parent_run_id=root,
            )
            h.on_tool_end({"result": S["tool_result"], "doc": S["document"]}, run_id=tool)
            h.on_chain_start(
                {"name": "failing"}, input, run_id=failed, parent_run_id=root
            )
            h.on_chain_error(RuntimeError(S["error"]), run_id=failed)
            h.on_chain_end({"__interrupt__": S["output"]}, run_id=root)
            return S["output"]

    mp.setattr(module, "LANGCHAIN_AVAILABLE", True)
    cls(**options).wrap(Graph()).invoke({"input": S["input"]})


def _crewai(cls, options, mp, variant):
    _module(mp, "crewai", Task=type("Task", (), {}), Agent=type("Agent", (), {}))

    class Agent:
        role = "Researcher"
        llm = None

        def execute_task(self, task, context=None, tools=None):
            return S["output"]

    class Task:
        def __init__(self, agent, name):
            self.id = "task-1"
            self.agent = agent
            self.name = name
            self.description = S["task"]

        def execute_sync(self, agent=None, context=None, tools=None):
            return agent.execute_task(self, context=context, tools=tools)

    class Crew:
        def __init__(self):
            agent = Agent()
            self.agents = [agent]
            self.tasks = [
                Task(agent, None if variant == "unnamed-task" else "review"),
            ]

        def _run_sequential_process(self):
            for task in self.tasks:
                task.execute_sync(
                    agent=self.agents[0],
                    context=S["message"],
                    tools=[S["tool_args"]],
                )

        def kickoff(self, inputs=None):
            self._run_sequential_process()
            if variant == "error":
                raise RuntimeError(S["error"])
            return SimpleNamespace(raw=S["output"])

    try:
        cls(**options).wrap(Crew()).kickoff(inputs={"input": S["input"], "doc": S["document"]})
    except RuntimeError as exc:
        if variant != "error" or str(exc) != S["error"]:
            raise


def _autogen(cls, options, mp, variant):
    messages = [
        {
            "role": "user",
            "content": S["message"],
            "tool_args": S["tool_args"],
            "document": S["document"],
        }
    ]

    class Agent:
        name = "bot"

        def generate_reply(self, messages=None, sender=None, **kwargs):
            if variant == "error":
                raise RuntimeError(S["error"])
            return S["output"]

    agent = Agent()

    class Manager:
        def __init__(self):
            self.groupchat = SimpleNamespace(agents=[agent])

            def run_chat(self_mgr, messages=None, sender=None, config=None):
                return True, agent.generate_reply(messages=messages)

            self._reply_func_list = [{"reply_func": run_chat}]

        def initiate_chat(self, *args, **kwargs):
            return agent.generate_reply(messages=messages)

    try:
        if variant == "group":
            cls(**options).wrap(Manager()).initiate_chat(message=S["input"])
        elif variant == "hook":
            manager = Manager()
            cls(**options).wrap(manager)
            manager._reply_func_list[0]["reply_func"](manager, messages)
        else:
            cls(**options).wrap(agent).generate_reply(messages=messages)
    except RuntimeError as exc:
        if variant != "error" or str(exc) != S["error"]:
            raise


def _ag2(cls, options, mp, variant):
    class Response:
        def __init__(self, chat_message):
            self.chat_message = chat_message

    class AssistantAgent:
        name = "analyst"

        def answer(self):
            if variant == "error":
                raise RuntimeError(S["error"])
            return {
                "answer": S["output"],
                "key_points": [S["document"]],
                "tool_args": S["tool_args"],
                "tool_result": S["tool_result"],
            }

        async def on_messages_stream(self, messages, cancellation_token=None):
            yield Response(SimpleNamespace(content=self.answer()))

        async def run_stream(self, *, task=None, cancellation_token=None, output_task_messages=True):
            yield SimpleNamespace(messages=[SimpleNamespace(content=self.answer())])

    class ChatAgent:
        @classmethod
        def register(cls, subclass):
            return subclass

    _module(mp, "autogen_agentchat")
    _module(mp, "autogen_agentchat.agents", AssistantAgent=AssistantAgent)
    _module(mp, "autogen_agentchat.teams", BaseGroupChat=type("BaseGroupChat", (), {}))
    _module(mp, "autogen_agentchat.base", ChatAgent=ChatAgent, Response=Response)
    _module(
        mp,
        "autogen_agentchat.messages",
        StructuredMessage=type("StructuredMessage", (), {}),
        ThoughtEvent=type("ThoughtEvent", (), {}),
    )

    traced = cls(**options).wrap(AssistantAgent())

    async def run():
        if variant == "run":
            stream = traced.run_stream(task=S["input"])
        else:
            stream = traced.on_messages_stream([{"content": S["message"]}])
        return [item async for item in stream]

    try:
        asyncio.run(run())
    except RuntimeError as exc:
        if variant != "error" or str(exc) != S["error"]:
            raise


CASES = (
    [("langchain", v, _langchain, "langchain", 1) for v in ("chain", "tool-output", "agent", "retriever", "error")]
    + [("llamaindex", v, _llamaindex, "llamaindex", 1) for v in ("query", "aquery", "retrieve", "aretrieve", "chat", "achat", "error")]
    + [("langgraph", "graph", _langgraph, "langgraph", 5)]
    + [("crewai", v, _crewai, "crewai", 3) for v in ("named-task", "unnamed-task", "error")]
    + [("autogen", v, _autogen, "autogen", 2 if v in ("group", "hook") else 1) for v in ("group", "hook", "standalone", "error")]
    + [("ag2", v, _ag2, "autogen.tracer_ag2", 1) for v in ("messages", "run", "error")]
)
_CLASS_NAMES = {
    "langchain": "AudifactLangChainTracer",
    "llamaindex": "AudifactLlamaIndexTracer",
}


def run_case(case, include_context, monkeypatch):
    import importlib

    _, variant, driver, module_name, expected_events = case
    module = importlib.import_module(f"audifact.{module_name}")
    cls = getattr(module, _CLASS_NAMES.get(module_name, "AudifactTracer"))
    client = _Collector()
    options = {"client": client}
    # Leave include_context unset for the default run.
    if include_context:
        options["include_context"] = True
    driver(cls, options, monkeypatch, variant)
    # Tracers swallow logging errors, so make sure the run was actually captured.
    assert len(client.decisions) >= expected_events, client.decisions
    assert len(client.outcomes) >= min(expected_events, 5), client.outcomes
    return client


@pytest.mark.parametrize("include_context", [False, True], ids=["default", "include_context"])
@pytest.mark.parametrize("case", CASES, ids=[f"{c[0]}-{c[1]}" for c in CASES])
def test_tracers_do_not_publish_user_data_by_default(case, include_context, monkeypatch):
    client = run_case(case, include_context, monkeypatch)
    leaks = []
    for event_type, events in (("decision", client.decisions), ("outcome", client.outcomes)):
        for event in events:
            for field, kind in find_public_leaks(event):
                leaks.append(f"{event_type}.{field}: {kind} sentinel in {event[field]!r}")
    assert not leaks, "User data found in public fields:\n" + "\n".join(sorted(set(leaks)))


def test_leak_detector_finds_nested_and_truncated_sentinels():
    value = {
        "public_context_json": {
            "nested": [json.dumps({"preview": S["input"][:12]})],
        },
        "context_json": {"input": S["output"]},
    }
    assert ("public_context_json", "input") in find_public_leaks(value)
    assert not any(kind == "output" for _, kind in find_public_leaks(value))
