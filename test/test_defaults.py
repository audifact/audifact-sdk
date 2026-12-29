"""Default address, env override, and non-fatal tracing. No network."""

import asyncio
import importlib

import pytest

from audifact.client import DEFAULT_BASE_URL, AudifactClient, resolve_base_url

HOSTED = "https://api.audifact.io"
NGINX_URL = "http://nginx:80"
EXPLICIT = "https://explicit.example/api/"

_TRACER_SPECS = (
    ("audifact.langgraph.tracer", "AudifactTracer", "[AudifactTracer]"),
    ("audifact.langchain.tracer", "AudifactLangChainTracer", "[AudifactLangChain]"),
    ("audifact.crewai.tracer", "AudifactTracer", "[AudifactCrewAI]"),
    ("audifact.autogen.tracer", "AudifactTracer", "[AudifactAutoGen]"),
    ("audifact.autogen.tracer_ag2", "AudifactTracerAG2", "[AudifactAG2]"),
    ("audifact.llamaindex.tracer", "AudifactLlamaIndexTracer", "[AudifactLlamaIndex]"),
)


def _clear_url_env(monkeypatch):
    for name in (
        "AUDIFACT_BASE_URL",
        "BASE_URL",
        "AUDIFACT_API_KEY",
        "API_KEY",
        "AUDIFACT_PRIVATE_KEY_B64",
        "PRIVATE_KEY_B64",
    ):
        monkeypatch.delenv(name, raising=False)


class _RecordingClient:
    def __init__(self, private_key_b64, base_url=None, api_key=None, debug=False):
        self.base_url = base_url
        self.public_key = "pub-from-client"
        self.session = type("S", (), {"headers": {}})()

    def ensure_agent(self, name):
        return "agent-id-1"


def _load_tracer(module_path, class_name):
    module = importlib.import_module(module_path)
    return module, getattr(module, class_name)


def _tracer_with_dummy(module_path, class_name):
    _module, cls = _load_tracer(module_path, class_name)
    return cls(client=object())


def _drop_client(tracer):
    tracer.client = None
    tracer._client_kwargs = None
    tracer.debug = False


def test_default_constant():
    assert DEFAULT_BASE_URL == HOSTED
    assert resolve_base_url(None) == HOSTED
    assert resolve_base_url("") == HOSTED
    assert resolve_base_url("  ") == HOSTED


def test_client_env_and_explicit_override(monkeypatch):
    _clear_url_env(monkeypatch)
    keys = AudifactClient.generate_keypair()
    pk = keys["private_key"]

    client = AudifactClient(pk, debug=False)
    assert client.base_url == HOSTED

    monkeypatch.setenv("AUDIFACT_BASE_URL", NGINX_URL + "/")
    monkeypatch.setenv("BASE_URL", "http://generic-base.example")
    from_env = AudifactClient(pk, debug=False)
    assert from_env.base_url == NGINX_URL

    explicit = AudifactClient(pk, base_url=EXPLICIT, debug=False)
    assert explicit.base_url == "https://explicit.example/api"

    blank = AudifactClient(pk, base_url="  ", debug=False)
    assert blank.base_url == NGINX_URL


@pytest.mark.parametrize("module_path,class_name,prefix", _TRACER_SPECS)
def test_tracer_base_url_order_and_no_nginx_swap(monkeypatch, module_path, class_name, prefix):
    _clear_url_env(monkeypatch)
    module, cls = _load_tracer(module_path, class_name)
    monkeypatch.setattr(module, "AudifactClient", _RecordingClient)
    tracer = cls(client=object())
    pk = "not-a-real-key"

    monkeypatch.setenv("BASE_URL", "http://generic-base.example")
    built = tracer._maybe_build_client(private_key_b64=pk, api_key="af_test")
    assert built.base_url == HOSTED

    monkeypatch.setenv("AUDIFACT_BASE_URL", NGINX_URL)
    built = tracer._maybe_build_client(private_key_b64=pk, api_key="af_test")
    assert built.base_url == NGINX_URL
    assert "localhost" not in built.base_url

    built = tracer._maybe_build_client(
        private_key_b64=pk,
        api_key="af_test",
        base_url=EXPLICIT,
    )
    assert built.base_url == "https://explicit.example/api"


@pytest.mark.parametrize("module_path,class_name,prefix", _TRACER_SPECS)
def test_send_failure_warns_once_with_base_url(capsys, module_path, class_name, prefix):
    if module_path == "audifact.langgraph.tracer":
        pytest.skip("LangGraph send warnings are emitted by AudifactCallbackHandler")
    tracer = _tracer_with_dummy(module_path, class_name)
    tracer.client = type("C", (), {"base_url": HOSTED})()
    tracer.debug = False
    tracer._log("decision failed: connection refused")
    tracer._log("outcome failed: timed out")
    out = capsys.readouterr().out
    assert out.count("WARNING: send failed") == 1
    assert f"base_url={HOSTED}" in out
    assert "connection refused" in out
    assert prefix in out


def test_langgraph_callback_send_warning_is_once_per_tracer(capsys):
    from audifact.langgraph.tracer import AudifactCallbackHandler, AudifactTracer

    tracer = AudifactTracer(client=type("C", (), {"base_url": HOSTED})())
    tracer.debug = False
    first = AudifactCallbackHandler(tracer)
    second = AudifactCallbackHandler(tracer)
    first._log("chain_start submit failed: down")
    second._log("tool_end failed: still down")
    out = capsys.readouterr().out
    assert out.count("WARNING: send failed") == 1
    assert f"base_url={HOSTED}" in out


def test_langgraph_ensure_agent_failure_keeps_client_and_hides_private_key(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    _clear_url_env(monkeypatch)
    monkeypatch.setenv("BASE_URL", "http://generic-base.example")

    private = "PRIV-SENTINEL-do-not-print"
    public = "PUB-SENTINEL-visible"
    keys_path = tmp_path / "keys.json"

    def fake_load(agent_name="langgraph"):
        return {"private_key": private, "public_key": public}, True, keys_path

    class _BoomClient:
        def __init__(self, private_key_b64, base_url=None, api_key=None, debug=False):
            self.base_url = base_url
            self.public_key = public
            self.session = type("S", (), {"headers": {}})()

        def ensure_agent(self, name):
            raise RuntimeError("register down")

    module, cls = _load_tracer("audifact.langgraph.tracer", "AudifactTracer")
    monkeypatch.setattr(module, "_load_or_create_signing_key", fake_load)
    monkeypatch.setattr(module, "AudifactClient", _BoomClient)

    tracer = cls(api_key="af_test", agent_name="welcome-agent")
    assert tracer.client is not None
    assert tracer.client.base_url == HOSTED

    out = capsys.readouterr().out
    assert private not in out
    assert "PRIVATE (signing)" not in out
    assert public in out
    assert str(keys_path) in out
    assert "not registered yet" in out
    assert "welcome-agent" in out


def test_langchain_missing_client_does_not_raise(capsys):
    from audifact.langchain.tracer import AudifactLangChainTracer

    class _Chain:
        def invoke(self, value, **kwargs):
            return {"ok": value}

    tracer = AudifactLangChainTracer(client=object())
    _drop_client(tracer)
    wrapped = tracer.wrap(_Chain())
    assert wrapped.invoke("hello") == {"ok": "hello"}
    assert wrapped.invoke("again") == {"ok": "again"}
    out = capsys.readouterr().out
    assert out.count("WARNING: tracing skipped") == 1
    assert "[AudifactLangChain]" in out


def test_llamaindex_missing_client_does_not_raise(capsys):
    from audifact.llamaindex.tracer import AudifactLlamaIndexTracer

    class _Engine:
        def query(self, query_str, **kwargs):
            return "answer"

    tracer = AudifactLlamaIndexTracer(client=object())
    _drop_client(tracer)
    wrapped = tracer.wrap(_Engine())
    assert wrapped.query("q") == "answer"
    assert wrapped.query("q2") == "answer"
    out = capsys.readouterr().out
    assert out.count("WARNING: tracing skipped") == 1
    assert "[AudifactLlamaIndex]" in out


def test_classic_autogen_missing_client_does_not_raise(capsys):
    from audifact.autogen.tracer import AudifactTracer

    class _Manager:
        def __init__(self):
            self.groupchat = type("GC", (), {"agents": []})()

        def initiate_chat(self, *args, **kwargs):
            return "chatted"

    class _Agent:
        name = "bot"

        def generate_reply(self, *args, **kwargs):
            return "reply"

    tracer = AudifactTracer(client=object())
    _drop_client(tracer)
    manager = tracer.wrap(_Manager())
    agent = tracer.wrap(_Agent())
    assert manager.initiate_chat(message="hi") == "chatted"
    assert agent.generate_reply() == "reply"
    out = capsys.readouterr().out
    assert out.count("WARNING: tracing skipped") == 1
    assert "[AudifactAutoGen]" in out


def test_ag2_missing_client_does_not_raise(capsys):
    from audifact.autogen.tracer_ag2 import AudifactTracerAG2, _AudifactWrappedModernAgent

    class _Inner:
        name = "analyst"

        async def on_messages_stream(self, messages, cancellation_token=None):
            yield "event"
            yield messages[0]

        async def run_stream(self, *, task=None, cancellation_token=None, output_task_messages=True):
            yield task

    tracer = AudifactTracerAG2(client=object())
    _drop_client(tracer)
    wrapped = _AudifactWrappedModernAgent(_Inner(), tracer)

    async def _collect_messages():
        return [item async for item in wrapped.on_messages_stream(["hi"])]

    async def _collect_run():
        return [item async for item in wrapped.run_stream(task="go")]

    assert asyncio.run(_collect_messages()) == ["event", "hi"]
    assert asyncio.run(_collect_run()) == ["go"]
    out = capsys.readouterr().out
    assert out.count("WARNING: tracing skipped") == 1
    assert "[AudifactAG2]" in out


def test_crewai_missing_client_does_not_raise(capsys):
    from audifact.crewai.tracer import AudifactTracer

    class _Crew:
        def kickoff(self):
            return "ran"

    tracer = AudifactTracer(client=object())
    _drop_client(tracer)
    wrapped = tracer.wrap(_Crew())
    assert wrapped.kickoff() == "ran"
    assert wrapped.kickoff() == "ran"
    out = capsys.readouterr().out
    assert out.count("WARNING: tracing skipped") == 1
    assert "[AudifactCrewAI]" in out


def test_gitignore_and_readme_hide_local_keys():
    root = importlib.import_module("pathlib").Path(__file__).resolve().parents[1]
    ignore = (root / ".gitignore").read_text()
    readme = (root / "README.md").read_text()
    assert ".audifact/" in ignore
    assert "Never commit `.audifact/`." in readme
    assert "log_raw" not in readme
    assert "http://localhost:8000" in readme
    assert "https://api.audifact.io" in readme
