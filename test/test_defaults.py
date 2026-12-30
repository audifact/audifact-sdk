"""Default address, env override, and non-fatal tracing. No network."""

import asyncio
import importlib
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from audifact.client import DEFAULT_BASE_URL, DEFAULT_SITE_URL, AudifactClient, resolve_base_url, warn_send_failure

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
    def __init__(self, private_key_b64, base_url=None, api_key=None, debug=False, **kwargs):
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


def test_default_constant(monkeypatch):
    # The suite points AUDIFACT_BASE_URL at an unroutable address. Clear it
    # here so the hosted default can be asserted. Construction does not POST.
    _clear_url_env(monkeypatch)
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
    tracer = _tracer_with_dummy(module_path, class_name)
    tracer.client = type("C", (), {"base_url": HOSTED})()
    tracer.debug = False
    # LangGraph logs through the callback handler, not the tracer.
    logger = getattr(tracer, "_log", None)
    if logger is None:
        handler_cls = getattr(importlib.import_module(module_path), "AudifactCallbackHandler")
        logger = handler_cls(tracer)._log
    logger("decision failed: connection refused")
    logger("[ERROR] outcome failed: timed out")
    assert "WARNING" not in capsys.readouterr().out
    warn_send_failure(tracer, prefix, "connection refused")
    warn_send_failure(tracer, prefix, "timed out")
    out = capsys.readouterr().out
    assert out.count("WARNING: send failed") == 1
    assert f"base_url={HOSTED}" in out
    assert "connection refused" in out
    assert prefix in out


def test_warn_send_failure_once_under_threads(capsys):
    owner = type("T", (), {"client": type("C", (), {"base_url": HOSTED})()})()
    errors = []

    def boom():
        try:
            warn_send_failure(owner, "[AudifactTracer]", "connection refused")
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=boom) for _ in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    out = capsys.readouterr().out
    assert out.count("WARNING: send failed") == 1
    assert f"base_url={HOSTED}" in out
    assert "connection refused" in out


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
        def __init__(self, private_key_b64, base_url=None, api_key=None, debug=False, **kwargs):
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


def test_langgraph_missing_client_warns_once(capsys):
    from uuid import uuid4

    from audifact.langgraph.tracer import AudifactCallbackHandler, AudifactTracer

    tracer = AudifactTracer(client=object())
    tracer.client = None
    tracer._client_kwargs = None
    tracer.debug = False
    handler = AudifactCallbackHandler(tracer)
    run_id = uuid4()
    handler.on_chain_start({}, {"x": 1}, run_id=run_id)
    handler.on_chain_end({"y": 2}, run_id=run_id)
    out = capsys.readouterr().out
    assert out.count("WARNING: tracing skipped, no Audifact client") == 1
    assert "non-fatal logging error" not in out


def test_log_raw_is_ignored(capsys):
    from audifact.langgraph.tracer import AudifactTracer

    tracer = AudifactTracer(client=object(), log_raw=True, include_context=False)
    assert tracer.include_context is False
    assert tracer.log_raw is True
    out = capsys.readouterr().out
    assert "log_raw is ignored" in out
    assert "include_context=True" in out
    assert out.count("WARNING") == 1

    tracer.__init__(client=object(), log_raw=True, include_context=False)
    assert tracer.include_context is False
    assert capsys.readouterr().out.count("WARNING") == 0


def test_proof_links_use_the_site_host(monkeypatch):
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "examples" / "frameworks" / "llamaindex_rag_and_agent.py"
    spec = importlib.util.spec_from_file_location("llamaindex_rag_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("AUDIFACT_BASE_URL", DEFAULT_BASE_URL)
    monkeypatch.delenv("AUDIFACT_PUBLIC_BASE_URL", raising=False)
    assert DEFAULT_SITE_URL == "https://audifact.io"
    assert module._proof_base() == DEFAULT_SITE_URL
    assert module._proof_base() + "/e/abc" == "https://audifact.io/e/abc"


def test_collection_does_not_use_the_network():
    root = Path(__file__).resolve().parents[1]
    code = r"""
import socket
def _blocked(self, address):
    raise RuntimeError("network connect blocked: %r" % (address,))
socket.socket.connect = _blocked
import pytest
raise SystemExit(pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", "test"]))
"""
    env = os.environ.copy()
    env.pop("AUDIFACT_LIVE_TESTS", None)
    env["PYTHONPATH"] = str(root)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode == 0, combined
    assert "test/integration" not in combined
    assert "test_live_" not in combined
    assert "network connect blocked" not in combined
    assert "api.audifact.io" not in combined


def test_caller_env_kept_only_for_integration(tmp_path):
    import importlib.util

    path = Path(__file__).resolve().parent / "offline_env.py"
    spec = importlib.util.spec_from_file_location("audifact_offline_env_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    live = "/repo/test/integration/test_langgraph.py"
    unit = "/repo/test/test_defaults.py"
    assert module.keep_caller_env(True, live) is True
    assert module.keep_caller_env(False, live) is False
    assert module.keep_caller_env(True, unit) is False

    home = tmp_path / "offline-home"
    home.mkdir()
    (home / "keys.json").write_text("not-a-key")
    module.remove_tree(home)
    assert not home.exists()


def test_gitignore_and_readme_hide_local_keys():
    root = importlib.import_module("pathlib").Path(__file__).resolve().parents[1]
    ignore = (root / ".gitignore").read_text()
    readme = (root / "README.md").read_text()
    assert ".audifact/" in ignore
    assert "Never commit `.audifact/`." in readme
    assert "log_raw" not in readme
    assert "http://localhost:8000" in readme
    assert "https://api.audifact.io" in readme
