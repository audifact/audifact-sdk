"""
AudifactLlamaIndexTracer for LlamaIndex (0.10+ / 0.11+).

This is the initial tracer for LlamaIndex, modeled closely after the modern AG2
(AudifactTracerAG2) tracer for consistency.

Traces:
- QueryEngine / Retriever queries (decision_type="retrieval", outcome="response" or "retrieved")
- Agent runs with tools (decision_type="agent_execution", outcome="agent_response")
- Structured Pydantic outputs (captured in output_json via model_dump)
- Retrieved nodes, tool calls, final responses, latency, run metadata

Key features:
- wrap() for QueryEngine, Retriever, or Agent (drop-in)
- include_context=True to capture full retrieved node contents + tool call details
  in context_json (decisions) and output_json (outcomes). Default False.
- Sensible public_decision summaries for the explorer
- Async support (.aquery / .aretrieve / .achat)
- Graceful: never breaks user code; works even if LlamaIndex not installed at import time

Usage (basic RAG + optional structured output):
    from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
    from audifact.llamaindex import AudifactLlamaIndexTracer

    documents = SimpleDirectoryReader("docs").load_data()
    index = VectorStoreIndex.from_documents(documents)
    # For Pydantic structured: query_engine = index.as_query_engine(output_cls=MyModel)
    query_engine = index.as_query_engine()

    tracer = AudifactLlamaIndexTracer(
        api_key="af_YOUR_API_KEY_HERE",
        agent_name="my-rag",
        include_context=True   # opt-in for nodes + full context
    )
    traced_engine = tracer.wrap(query_engine)
    response = traced_engine.query("What are the key terms in the contract?")

Usage (agentic workflow with tools):
    from llama_index.core.agent import ReActAgent, FunctionAgent
    from llama_index.core.tools import FunctionTool
    ...
    tracer = AudifactLlamaIndexTracer(api_key=..., agent_name="research-agent", include_context=True)
    traced_agent = tracer.wrap(agent)
    resp = traced_agent.chat("Research the latest on X and summarize with sources.")

See sdk/examples/frameworks/llamaindex_rag_and_agent.py for complete runnable patterns (including mocked end-to-end tracing + printed events).
"""
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union
from uuid import uuid4

from pydantic import BaseModel

from audifact.client import (
    AudifactClient,
    AudifactError,
    acquire_client,
    log_tracer,
    open_tracer_client,
    private_error_text,
    resolve_base_url,
    resolve_public_flags,
    tracer_public_fields,
    warn_send_failure,
)

# --- Reused key management (consistent with other tracers) ---

def _resolve_keys_file() -> Path:
    cwd = Path.cwd()
    local_dir = cwd / ".audifact"
    local_file = local_dir / "keys.json"
    if local_file.exists() or local_dir.exists():
        local_dir.mkdir(parents=True, exist_ok=True)
        return local_file
    home = Path.home() / ".audifact" / "keys.json"
    home.parent.mkdir(parents=True, exist_ok=True)
    return home

def _load_or_create_signing_key(agent_name: str = "llamaindex") -> tuple[dict, bool, Path]:
    path = _resolve_keys_file()
    data = {}
    if path.exists():
        with open(path, "r") as f:
            data = json.load(f) or {}
    if isinstance(data, dict) and "private_key" in data and "agents" not in data:
        data = {"agents": {"llamaindex": data}}
    agents = data.setdefault("agents", {})
    if agent_name in agents:
        return agents[agent_name], False, path
    keys = AudifactClient.generate_keypair()
    agents[agent_name] = keys
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return keys, True, path

def _to_jsonable(obj: Any) -> Any:
    """Recursively convert objects (Pydantic models, nodes, responses, lists, dicts, etc.)
    into JSON-serializable Python structures.

    Matches the implementation and robustness in the modern AG2 tracer.
    """
    if obj is None:
        return None
    # Pydantic v2 BaseModel (catches structured outputs from query engines, agents, etc.)
    if isinstance(obj, BaseModel):
        try:
            return obj.model_dump(mode="json")
        except Exception:
            try:
                return obj.model_dump()
            except Exception:
                return str(obj)
    # Common primitives are fine as-is
    if isinstance(obj, (str, int, float, bool)):
        return obj
    # Recurse into collections
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    # Other objects that support model_dump (future-proof)
    if hasattr(obj, "model_dump") and callable(getattr(obj, "model_dump")):
        try:
            return obj.model_dump(mode="json")
        except Exception:
            try:
                return obj.model_dump()
            except Exception:
                return str(obj)
    # Pydantic v1 fallback
    if hasattr(obj, "dict") and callable(getattr(obj, "dict")):
        try:
            return obj.dict()
        except Exception:
            return str(obj)
    # Last resort: primitives or str() so json.dumps never blows up
    try:
        json.dumps(obj)
        return obj
    except Exception:
        return str(obj)

def _stable_json(obj: Any) -> str:
    safe = _to_jsonable(obj)
    return json.dumps(
        safe,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )

def _hash(obj: Any, length: int = 16) -> Optional[str]:
    if obj is None:
        return None
    try:
        s = _stable_json(obj)
        return hashlib.sha256(s.encode("utf-8")).hexdigest()[:length]
    except Exception:
        return "unhashable"


def _make_decision_public_decision(input_val: Any, prefix: str = "LlamaIndex") -> str:
    """Short, human-readable public_decision for the decision event (query/retrieval/agent)."""
    if not input_val:
        return f"{prefix} query"
    if isinstance(input_val, str):
        s = input_val[:100].replace("\n", " ").strip()
        return f"{prefix}: {s}"
    if isinstance(input_val, dict):
        q = input_val.get("query") or input_val.get("message") or str(input_val)[:80]
        return f"{prefix}: {str(q)[:100]}"
    return f"{prefix}: {str(input_val)[:100]}"


def _make_outcome_public_decision(output: Any, prefix: str = "LlamaIndex") -> str:
    """Short, human-readable public_decision for outcome events (response / agent_response)."""
    if not output:
        return f"{prefix} response"
    if isinstance(output, dict):
        # Prefer common RAG / agent answer fields
        ans = output.get("response") or output.get("answer") or output.get("content") or ""
        if isinstance(ans, (dict, list)):
            ans = str(ans)[:90]
        else:
            ans = str(ans)[:110].replace("\n", " ").strip()
        if ans:
            return f"{prefix}: {ans}"
        # Fallback to key points or first key
        kps = output.get("key_points") or output.get("points") or output.get("retrieved_nodes")
        if kps:
            return f"{prefix} result with {len(kps) if isinstance(kps, (list, tuple)) else 1} items"
        return f"{prefix} result"
    if isinstance(output, str):
        return f"{prefix}: {output[:110].replace(chr(10), ' ')}"
    return f"{prefix} response"


# --- Tracer ---

class AudifactLlamaIndexTracer:
    """
    Tracer for LlamaIndex.

    Primary entrypoint. Use .wrap(target) or pass target directly to constructor
    for auto-wrap of common engines/retrievers/agents.

    Captures:
      - retrieval decisions for QueryEngine.query / Retriever.retrieve
      - agent_execution + agent_response for agents (chat)
      - Structured outputs when the engine/agent returns Pydantic BaseModel
      - Retrieved nodes (ids, scores + full content if include_context)
      - Tool calls from agent responses (when available via .sources etc.)
    """

    def __new__(cls, target=None, client=None, **kwargs):
        if target is not None and client is None:
            # auto-wrap common LlamaIndex entrypoints
            mod = str(type(target))
            if any(x in mod for x in ["QueryEngine", "Retriever", "Agent", "BaseQuery", "BaseRetriever"]):
                inst = super().__new__(cls)
                inst.__init__(client=None, **kwargs)
                return inst.wrap(target)
        return super().__new__(cls)

    def __init__(
        self,
        client: Optional[AudifactClient] = None,
        api_key: Optional[str] = None,
        debug: bool = False,
        agent_name: str = "llamaindex",
        include_context: bool = False,
        include_public_labels: bool | None = None,
        include_public_context: bool | None = None,
        **client_kwargs: Any,
    ):
        self.debug = debug
        self.agent_name = agent_name or "llamaindex"
        self.include_context = include_context
        self.include_public_labels, self.include_public_context = resolve_public_flags(
            client,
            include_public_labels,
            include_public_context,
        )

        if client is not None:
            self.client = client
            self._client_kwargs = None
        else:
            if api_key:
                client_kwargs["api_key"] = api_key
            self.client = None
            self._client_kwargs = client_kwargs
            self._setup_client_with_api_key()

    def _setup_client_with_api_key(self) -> None:
        """Resilient client setup (same pattern as other tracers)."""
        api_key = (
            self._client_kwargs.get("api_key") if self._client_kwargs else None
        ) or os.getenv("AUDIFACT_API_KEY") or os.getenv("API_KEY")

        if not api_key:
            raise RuntimeError(
                "AudifactLlamaIndexTracer requires an API key.\n"
                "Usage: AudifactLlamaIndexTracer(api_key='af_YOUR_API_KEY_HERE')"
            )

        pk = None
        if self._client_kwargs:
            pk = (
                self._client_kwargs.get("private_key_b64")
                or os.getenv("AUDIFACT_PRIVATE_KEY_B64")
                or os.getenv("PRIVATE_KEY_B64")
            )

        is_first = False
        keys_path = None
        if not pk:
            keys, is_first, keys_path = _load_or_create_signing_key(self.agent_name)
            pk = keys["private_key"]

        explicit = self._client_kwargs.get("base_url") if self._client_kwargs else None
        base_url = resolve_base_url(explicit if isinstance(explicit, str) else None)

        try:
            c = open_tracer_client(AudifactClient, self,
                private_key_b64=pk,
                base_url=base_url,
                api_key=api_key,
                debug=self.debug,
            )
            if self.agent_name:
                try:
                    c.ensure_agent(self.agent_name)
                except Exception as e:
                    if self.debug:
                        self._log(f"ensure_agent non-fatal: {e}")
            self.client = c

            if is_first:
                print(
                    f"\n🎉 Welcome to Audifact LlamaIndex tracing!\n\n"
                    f"API key accepted. Keys saved to: {keys_path}\n"
                    f"Agent '{self.agent_name}' registered.\n"
                    f"LlamaIndex queries and agents will now emit auditable events.\n",
                    flush=True,
                )
        except Exception as e:
            if self.debug:
                self._log(f"client setup failed: {e}")
            try:
                c = open_tracer_client(AudifactClient, self,
                    private_key_b64=pk,
                    base_url=base_url,
                    api_key=None,
                    debug=self.debug,
                )
                if api_key:
                    c.session.headers["X-API-Key"] = api_key
                self.client = c
            except Exception:
                self.client = None

    def _get_client(self) -> AudifactClient:
        if self.client is None:
            if self._client_kwargs:
                self.client = self._maybe_build_client(**self._client_kwargs)
            if self.client is None:
                raise RuntimeError("AudifactLlamaIndexTracer requires an API key.")
        return self.client

    def _maybe_build_client(self, **kwargs) -> Optional[AudifactClient]:
        pk = kwargs.get("private_key_b64") or os.getenv("AUDIFACT_PRIVATE_KEY_B64") or os.getenv("PRIVATE_KEY_B64")
        if not pk:
            return None
        explicit = kwargs.get("base_url")
        base_url = resolve_base_url(explicit if isinstance(explicit, str) else None)
        api_key = kwargs.get("api_key") or os.getenv("AUDIFACT_API_KEY") or os.getenv("API_KEY")
        try:
            c = open_tracer_client(AudifactClient, self,private_key_b64=pk, base_url=base_url, api_key=api_key, debug=self.debug)
            if self.agent_name:
                try:
                    c.ensure_agent(self.agent_name)
                except Exception:
                    pass
            return c
        except Exception:
            try:
                c = open_tracer_client(AudifactClient, self,private_key_b64=pk, base_url=base_url, api_key=None, debug=self.debug)
                if api_key:
                    c.session.headers["X-API-Key"] = api_key
                return c
            except Exception:
                return None

    def _log(self, msg: str) -> None:
        log_tracer(self, "[AudifactLlamaIndex]", msg, debug=self.debug)

    def _safe(self, fn: Callable, *args: Any, **kwargs: Any) -> None:
        try:
            fn(*args, **kwargs)
        except Exception as e:
            self._log(f"non-fatal: {e}")

    def _build_context_json(self, raw_input: Any, inp_hash: Optional[str] = None) -> dict:
        if self.include_context and raw_input is not None:
            safe = _to_jsonable(raw_input)
            return {"input": safe, "input_hash": inp_hash} if inp_hash else {"input": safe}
        return {"input_hash": inp_hash} if inp_hash else {}

    def _build_outcome_metadata(self, base: dict) -> dict:
        return dict(base) if base else {}

    def _hash(self, obj: Any, length: int = 16) -> Optional[str]:
        """Instance method so wrappers can do self._tracer._hash(...) consistently with AG2 style."""
        return _hash(obj, length)

    def _public_fields(self, **fields: Any) -> dict:
        return tracer_public_fields(self, **fields)

    def wrap(self, target: Any) -> Any:
        """Wrap LlamaIndex objects (QueryEngine, Retriever, Agent, etc.)."""
        if target is None:
            return target

        # Lazy + resilient imports (LlamaIndex package layout varies across 0.10/0.11+ and
        # split packages; some bases like BaseAgent moved or are in optional extras).
        # We attempt each import independently so a missing one does not kill duck-typing.
        BaseQueryEngine = None
        BaseRetriever = None
        BaseAgent = None
        try:
            from llama_index.core.query_engine import BaseQueryEngine as _BQE
            BaseQueryEngine = _BQE
        except Exception:
            pass
        try:
            from llama_index.core.retrievers import BaseRetriever as _BR
            BaseRetriever = _BR
        except Exception:
            pass
        try:
            from llama_index.core.agent import BaseAgent as _BA  # may not exist in some installs
            BaseAgent = _BA
        except Exception:
            # Common fallbacks for agent base in newer layouts
            try:
                from llama_index.core.agent.runner.base import BaseAgentRunner as _BA2
                BaseAgent = _BA2
            except Exception:
                pass

        if BaseQueryEngine is not None and isinstance(target, BaseQueryEngine):
            return _AudifactWrappedQueryEngine(target, self)
        if BaseRetriever is not None and isinstance(target, BaseRetriever):
            return _AudifactWrappedRetriever(target, self)
        if BaseAgent is not None and isinstance(target, BaseAgent):
            return _AudifactWrappedAgent(target, self)

        # Always fall through to robust duck-typing (this is what makes mocks + many
        # custom / 3rd-party engines work without exact base class matches).
        if hasattr(target, "query") and callable(getattr(target, "query", None)):
            return _AudifactWrappedQueryEngine(target, self)
        if hasattr(target, "retrieve") and callable(getattr(target, "retrieve", None)):
            return _AudifactWrappedRetriever(target, self)
        # Agents may expose chat/run (sync and/or async; not all installs have both)
        if (
            (hasattr(target, "chat") and callable(getattr(target, "chat", None)))
            or (hasattr(target, "run") and callable(getattr(target, "run", None)) and not hasattr(target, "query"))
        ):
            return _AudifactWrappedAgent(target, self)

        self._log("Target does not look like a supported LlamaIndex object (QueryEngine/Retriever/Agent). Returning unchanged.")
        return target

    def __call__(self, target: Any) -> Any:
        return self.wrap(target)


class _AudifactWrappedQueryEngine:
    """Wrapper for QueryEngine that logs retrieval + response."""

    def __init__(self, inner: Any, tracer: AudifactLlamaIndexTracer):
        self._inner = inner
        self._tracer = tracer

    def _extract_nodes(self, response: Any) -> List[dict]:
        nodes = []
        if hasattr(response, "source_nodes"):
            for sn in response.source_nodes or []:
                node = getattr(sn, "node", None)
                node_dict = {
                    "node_id": getattr(node, "node_id", None) if node else None,
                    "score": getattr(sn, "score", None),
                }
                if self._tracer.include_context and node:
                    try:
                        node_dict["content"] = node.get_content()[:300] if hasattr(node, "get_content") else str(node)[:300]
                        node_dict["metadata"] = getattr(node, "metadata", {})
                    except Exception:
                        pass
                nodes.append(node_dict)
        return nodes

    def query(self, query_str: str, **kwargs: Any) -> Any:
        client = acquire_client(self._tracer, "[AudifactLlamaIndex]")
        if client is None:
            return self._inner.query(query_str, **kwargs)
        run_id = str(uuid4())
        start = time.time()

        raw_input = {"query": query_str}
        inp_h = self._tracer._hash(query_str)
        cjson = self._tracer._build_context_json(raw_input if self._tracer.include_context else None, inp_h)

        dh = None
        try:
            pub_dec = _make_decision_public_decision({"query": query_str}, "QueryEngine")
            dec = client.log_decision(
                decision_type="retrieval",
                decision_value=query_str[:140] if self._tracer.include_context else (self._tracer._hash(query_str) or "retrieval"),
                context_json=cjson,
                metadata_json=_to_jsonable({
                    "run_id": run_id,
                    "query_engine": str(type(self._inner)),
                }),
                **self._tracer._public_fields(public_decision_label=pub_dec),
            )
            dh = dec.get("event_hash")
            if self._tracer.debug:
                self._tracer._log(f"[LlamaIndex] retrieval dh={dh} q={query_str[:50]}...")
        except Exception as e:
            self._tracer._log(f"[ERROR] retrieval decision failed: {e}")
            warn_send_failure(self._tracer, "[AudifactLlamaIndex]", e)

        try:
            response = self._inner.query(query_str, **kwargs)
            dur = round((time.time() - start) * 1000)

            nodes = self._extract_nodes(response)

            # Structured Pydantic output support (output_cls= on query engine)
            raw_resp = getattr(response, "response", None)
            if isinstance(raw_resp, BaseModel):
                output = raw_resp.model_dump()
            else:
                output = {"response": str(raw_resp) if raw_resp is not None else str(response)}

            if self._tracer.include_context and nodes:
                output["retrieved_nodes"] = nodes

            if dh:
                try:
                    pub_out = _make_outcome_public_decision(output, "RAG")
                    out_json = _to_jsonable(output) if self._tracer.include_context else None
                    meta = self._tracer._build_outcome_metadata({
                        "run_id": run_id,
                        "duration_ms": dur,
                        "num_source_nodes": len(nodes),
                    })
                    client.log_outcome(
                        decision_event_hash=dh,
                        outcome_type="response",
                        outcome_value=1.0,
                        metadata_json=meta,
                        output_json=out_json,
                        **self._tracer._public_fields(public_outcome_label=pub_out),
                    )
                    if self._tracer.debug:
                        self._tracer._log(f"[LlamaIndex] response dh={dh} nodes={len(nodes)}")
                except Exception as e:
                    self._tracer._log(f"[ERROR] response outcome failed: {e}")
                    warn_send_failure(self._tracer, "[AudifactLlamaIndex]", e)

            return response
        except Exception as exc:
            if dh:
                try:
                    client.log_outcome(
                        decision_event_hash=dh,
                        outcome_type="error",
                        outcome_value=0.0,
                        metadata_json=_to_jsonable({"run_id": run_id, "error": private_error_text(exc, self._tracer.include_context, 300)}),
                    )
                except Exception as e:
                    warn_send_failure(self._tracer, "[AudifactLlamaIndex]", e)
            raise

    async def aquery(self, query_str: str, **kwargs: Any) -> Any:
        # Async version (same logic, await inner)
        client = acquire_client(self._tracer, "[AudifactLlamaIndex]")
        if client is None:
            return await self._inner.aquery(query_str, **kwargs)
        run_id = str(uuid4())
        start = time.time()

        raw_input = {"query": query_str}
        inp_h = self._tracer._hash(query_str)
        cjson = self._tracer._build_context_json(raw_input if self._tracer.include_context else None, inp_h)

        dh = None
        try:
            pub_dec = _make_decision_public_decision({"query": query_str}, "QueryEngine")
            dec = client.log_decision(
                decision_type="retrieval",
                decision_value=query_str[:140] if self._tracer.include_context else (self._tracer._hash(query_str) or "retrieval"),
                context_json=cjson,
                metadata_json=_to_jsonable({"run_id": run_id}),
                **self._tracer._public_fields(public_decision_label=pub_dec),
            )
            dh = dec.get("event_hash")
        except Exception as e:
            self._tracer._log(f"[ERROR] async retrieval failed: {e}")
            warn_send_failure(self._tracer, "[AudifactLlamaIndex]", e)

        try:
            response = await self._inner.aquery(query_str, **kwargs)
            dur = round((time.time() - start) * 1000)

            nodes = self._extract_nodes(response)
            raw_resp = getattr(response, "response", None)
            if isinstance(raw_resp, BaseModel):
                output = raw_resp.model_dump()
            else:
                output = {"response": str(raw_resp) if raw_resp is not None else str(response)}
            if self._tracer.include_context and nodes:
                output["retrieved_nodes"] = nodes

            if dh:
                try:
                    pub_out = _make_outcome_public_decision(output, "RAG")
                    out_json = _to_jsonable(output) if self._tracer.include_context else None
                    meta = self._tracer._build_outcome_metadata({"run_id": run_id, "duration_ms": dur, "num_source_nodes": len(nodes)})
                    client.log_outcome(
                        decision_event_hash=dh,
                        outcome_type="response",
                        outcome_value=1.0,
                        metadata_json=meta,
                        output_json=out_json,
                        **self._tracer._public_fields(public_outcome_label=pub_out),
                    )
                except Exception as e:
                    self._tracer._log(f"[ERROR] async outcome failed: {e}")
                    warn_send_failure(self._tracer, "[AudifactLlamaIndex]", e)

            return response
        except Exception as exc:
            if dh:
                try:
                    client.log_outcome(
                        decision_event_hash=dh,
                        outcome_type="error",
                        outcome_value=0.0,
                        metadata_json=_to_jsonable({"run_id": run_id, "error": private_error_text(exc, self._tracer.include_context, 300)}),
                    )
                except Exception as e:
                    warn_send_failure(self._tracer, "[AudifactLlamaIndex]", e)
            raise

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _AudifactWrappedRetriever:
    """Wrapper for Retriever."""

    def __init__(self, inner: Any, tracer: AudifactLlamaIndexTracer):
        self._inner = inner
        self._tracer = tracer

    def _nodes_to_list(self, nodes: List[Any]) -> List[dict]:
        out = []
        for n in nodes or []:
            nd = {
                "node_id": getattr(n, "node_id", None),
                "score": getattr(n, "score", None),
            }
            if self._tracer.include_context:
                try:
                    nd["content"] = n.get_content()[:200] if hasattr(n, "get_content") else str(n)[:200]
                except Exception:
                    pass
            out.append(nd)
        return out

    def retrieve(self, query_str: str, **kwargs: Any) -> List[Any]:
        client = acquire_client(self._tracer, "[AudifactLlamaIndex]")
        if client is None:
            return self._inner.retrieve(query_str, **kwargs)
        run_id = str(uuid4())
        start = time.time()

        cjson = self._tracer._build_context_json({"query": query_str} if self._tracer.include_context else None, self._tracer._hash(query_str))

        dh = None
        try:
            pub_dec = _make_decision_public_decision({"query": query_str}, "Retriever")
            dec = client.log_decision(
                decision_type="retrieval",
                decision_value=query_str[:140] if self._tracer.include_context else (self._tracer._hash(query_str) or "retrieval"),
                context_json=cjson,
                metadata_json={"run_id": run_id},
                **self._tracer._public_fields(public_decision_label=pub_dec),
            )
            dh = dec.get("event_hash")
        except Exception as e:
            self._tracer._log(f"[ERROR] retrieval decision: {e}")
            warn_send_failure(self._tracer, "[AudifactLlamaIndex]", e)

        try:
            nodes = self._inner.retrieve(query_str, **kwargs)
            dur = round((time.time() - start) * 1000)

            if dh:
                try:
                    node_list = self._nodes_to_list(nodes)
                    out_json = {"retrieved_nodes": node_list} if self._tracer.include_context else None
                    pub_out = _make_outcome_public_decision({"retrieved_nodes": node_list}, "Retriever")
                    client.log_outcome(
                        decision_event_hash=dh,
                        outcome_type="retrieved",
                        outcome_value=1.0,
                        metadata_json=self._tracer._build_outcome_metadata({"run_id": run_id, "duration_ms": dur, "num_nodes": len(nodes)}),
                        output_json=out_json,
                        **self._tracer._public_fields(public_outcome_label=pub_out),
                    )
                except Exception as e:
                    self._tracer._log(f"[ERROR] retrieval outcome: {e}")
                    warn_send_failure(self._tracer, "[AudifactLlamaIndex]", e)
            return nodes
        except Exception as exc:
            if dh:
                try:
                    client.log_outcome(
                        decision_event_hash=dh,
                        outcome_type="error",
                        outcome_value=0.0,
                        metadata_json={"run_id": run_id, "error": private_error_text(exc, self._tracer.include_context, 300)},
                    )
                except Exception as e:
                    warn_send_failure(self._tracer, "[AudifactLlamaIndex]", e)
            raise

    async def aretrieve(self, query_str: str, **kwargs: Any) -> List[Any]:
        client = acquire_client(self._tracer, "[AudifactLlamaIndex]")
        if client is None:
            return await self._inner.aretrieve(query_str, **kwargs)
        run_id = str(uuid4())
        start = time.time()

        cjson = self._tracer._build_context_json({"query": query_str} if self._tracer.include_context else None, self._tracer._hash(query_str))

        dh = None
        try:
            pub_dec = _make_decision_public_decision({"query": query_str}, "Retriever")
            dec = client.log_decision(
                decision_type="retrieval",
                decision_value=query_str[:140] if self._tracer.include_context else (self._tracer._hash(query_str) or "retrieval"),
                context_json=cjson,
                metadata_json={"run_id": run_id},
                **self._tracer._public_fields(public_decision_label=pub_dec),
            )
            dh = dec.get("event_hash")
        except Exception as e:
            self._tracer._log(f"[ERROR] async retrieval: {e}")
            warn_send_failure(self._tracer, "[AudifactLlamaIndex]", e)

        try:
            nodes = await self._inner.aretrieve(query_str, **kwargs)
            dur = round((time.time() - start) * 1000)
            if dh:
                try:
                    node_list = self._nodes_to_list(nodes)
                    out_json = {"retrieved_nodes": node_list} if self._tracer.include_context else None
                    pub_out = _make_outcome_public_decision({"retrieved_nodes": node_list}, "Retriever")
                    client.log_outcome(
                        decision_event_hash=dh,
                        outcome_type="retrieved",
                        outcome_value=1.0,
                        metadata_json=self._tracer._build_outcome_metadata({"run_id": run_id, "duration_ms": dur, "num_nodes": len(nodes)}),
                        output_json=out_json,
                        **self._tracer._public_fields(public_outcome_label=pub_out),
                    )
                except Exception as e:
                    self._tracer._log(f"[ERROR] async outcome: {e}")
                    warn_send_failure(self._tracer, "[AudifactLlamaIndex]", e)
            return nodes
        except Exception as exc:
            if dh:
                try:
                    client.log_outcome(
                        decision_event_hash=dh,
                        outcome_type="error",
                        outcome_value=0.0,
                        metadata_json={"run_id": run_id, "error": private_error_text(exc, self._tracer.include_context, 300)},
                    )
                except Exception as e:
                    warn_send_failure(self._tracer, "[AudifactLlamaIndex]", e)
            raise

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _AudifactWrappedAgent:
    """Wrapper for LlamaIndex Agent (chat / run). Captures agent turns + tool calls when visible."""

    def __init__(self, inner: Any, tracer: AudifactLlamaIndexTracer):
        self._inner = inner
        self._tracer = tracer
        self._name = getattr(inner, "name", "llama-agent") if hasattr(inner, "name") else "llama-agent"

    def _extract_agent_output(self, response: Any) -> dict:
        """Extract response text, structured output, retrieved nodes, and tool calls."""
        output: dict = {}

        # Main text / structured answer
        raw = getattr(response, "response", None)
        if isinstance(raw, BaseModel):
            output = raw.model_dump()
        elif raw is not None:
            output = {"response": str(raw)}
        else:
            output = {"response": str(response)}

        # Tool / source extraction (LlamaIndex AgentChatResponse typically exposes .sources)
        if self._tracer.include_context:
            tool_calls = []
            sources = getattr(response, "sources", None) or []
            for s in sources:
                tc = {
                    "tool_name": getattr(s, "tool_name", None) or getattr(s, "name", None),
                    "content": _to_jsonable(getattr(s, "content", None)),
                }
                # Some ToolOutput have raw_output
                if hasattr(s, "raw_output") and getattr(s, "raw_output") is not None:
                    tc["raw_output"] = _to_jsonable(getattr(s, "raw_output"))
                if tc.get("tool_name") or tc.get("content"):
                    tool_calls.append(tc)
            if tool_calls:
                output["tool_calls"] = tool_calls

            # Direct tool_calls on response (newer LlamaIndex agent patterns)
            direct_tcs = getattr(response, "tool_calls", None) or getattr(response, "tools", None)
            if direct_tcs:
                output.setdefault("tool_calls", []).extend(_to_jsonable(direct_tcs) if not isinstance(direct_tcs, (list, tuple)) else direct_tcs)

            # Any explicit source_nodes on the response (hybrid RAG+agent)
            src_nodes = getattr(response, "source_nodes", None)
            if src_nodes:
                try:
                    node_list = []
                    for sn in src_nodes:
                        nd = {"node_id": getattr(getattr(sn, "node", None), "node_id", None), "score": getattr(sn, "score", None)}
                        if hasattr(sn, "node") and hasattr(sn.node, "get_content"):
                            nd["content"] = str(sn.node.get_content())[:280]
                        node_list.append(nd)
                    output["retrieved_nodes"] = node_list
                except Exception:
                    pass

        return output

    def _submit_agent_decision(self, client: Any, message: str, run_id: str) -> Optional[str]:
        cjson = self._tracer._build_context_json(
            {"message": message} if self._tracer.include_context else None,
            self._tracer._hash(message),
        )
        try:
            pub_dec = _make_decision_public_decision({"message": message}, "Agent")
            dec = client.log_decision(
                decision_type="agent_execution",
                decision_value=self._name,
                context_json=cjson,
                metadata_json={"run_id": run_id, "agent_name": self._name},
                **self._tracer._public_fields(public_decision_label=pub_dec),
            )
            dh = dec.get("event_hash")
            if self._tracer.debug:
                self._tracer._log(f"[LlamaIndex] agent_execution dh={dh}")
            return dh
        except Exception as e:
            self._tracer._log(f"[ERROR] agent decision: {e}")
            warn_send_failure(self._tracer, "[AudifactLlamaIndex]", e)
            return None

    def _submit_agent_outcome(
        self,
        client: Any,
        dh: Optional[str],
        response: Any,
        run_id: str,
        start: float,
    ) -> None:
        if not dh:
            return
        dur = round((time.time() - start) * 1000)
        output = self._extract_agent_output(response)
        try:
            pub_out = _make_outcome_public_decision(output, "Agent")
            out_json = _to_jsonable(output) if self._tracer.include_context else None
            meta = self._tracer._build_outcome_metadata({
                "run_id": run_id,
                "agent_name": self._name,
                "duration_ms": dur,
            })
            client.log_outcome(
                decision_event_hash=dh,
                outcome_type="agent_response",
                outcome_value=1.0,
                metadata_json=meta,
                output_json=out_json,
                **self._tracer._public_fields(public_outcome_label=pub_out),
            )
            if self._tracer.debug:
                self._tracer._log(f"[LlamaIndex] agent_response dh={dh}")
        except Exception as e:
            self._tracer._log(f"[ERROR] agent outcome: {e}")
            warn_send_failure(self._tracer, "[AudifactLlamaIndex]", e)

    def _submit_agent_error(self, client: Any, dh: Optional[str], run_id: str, exc: Exception) -> None:
        if not dh:
            return
        try:
            client.log_outcome(
                decision_event_hash=dh,
                outcome_type="agent_error",
                outcome_value=0.0,
                metadata_json={"run_id": run_id, "error": private_error_text(exc, self._tracer.include_context, 300)},
            )
        except Exception as e:
            warn_send_failure(self._tracer, "[AudifactLlamaIndex]", e)

    def chat(self, message: str, **kwargs: Any) -> Any:
        client = acquire_client(self._tracer, "[AudifactLlamaIndex]")
        if client is None:
            return self._inner.chat(message, **kwargs)
        run_id = str(uuid4())
        start = time.time()
        dh = self._submit_agent_decision(client, message, run_id)
        try:
            response = self._inner.chat(message, **kwargs)
            self._submit_agent_outcome(client, dh, response, run_id, start)
            return response
        except Exception as exc:
            self._submit_agent_error(client, dh, run_id, exc)
            raise

    async def achat(self, message: str, **kwargs: Any) -> Any:
        if not hasattr(self._inner, "achat"):
            raise AttributeError(f"{type(self._inner).__name__} has no achat()")
        client = acquire_client(self._tracer, "[AudifactLlamaIndex]")
        if client is None:
            return await self._inner.achat(message, **kwargs)
        run_id = str(uuid4())
        start = time.time()
        dh = self._submit_agent_decision(client, message, run_id)
        try:
            response = await self._inner.achat(message, **kwargs)
            self._submit_agent_outcome(client, dh, response, run_id, start)
            return response
        except Exception as exc:
            self._submit_agent_error(client, dh, run_id, exc)
            raise

    def run(self, message: str, **kwargs: Any) -> Any:
        """Trace agents that expose run() instead of chat() (FunctionAgent, ReActAgent, etc.)."""
        if hasattr(self._inner, "run") and callable(getattr(self._inner, "run", None)):
            client = acquire_client(self._tracer, "[AudifactLlamaIndex]")
            if client is None:
                return self._inner.run(message, **kwargs)
            run_id = str(uuid4())
            start = time.time()
            dh = self._submit_agent_decision(client, message, run_id)
            try:
                response = self._inner.run(message, **kwargs)
                self._submit_agent_outcome(client, dh, response, run_id, start)
                return response
            except Exception as exc:
                self._submit_agent_error(client, dh, run_id, exc)
                raise
        return self.chat(message, **kwargs)

    async def arun(self, message: str, **kwargs: Any) -> Any:
        if hasattr(self._inner, "arun") and callable(getattr(self._inner, "arun", None)):
            client = acquire_client(self._tracer, "[AudifactLlamaIndex]")
            if client is None:
                return await self._inner.arun(message, **kwargs)
            run_id = str(uuid4())
            start = time.time()
            dh = self._submit_agent_decision(client, message, run_id)
            try:
                response = await self._inner.arun(message, **kwargs)
                self._submit_agent_outcome(client, dh, response, run_id, start)
                return response
            except Exception as exc:
                self._submit_agent_error(client, dh, run_id, exc)
                raise
        return await self.achat(message, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


# Convenience alias
AudifactLlamaIndexTracer = AudifactLlamaIndexTracer
