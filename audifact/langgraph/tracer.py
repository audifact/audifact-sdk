"""
AudifactTracer for LangGraph.

Automatically instruments LangGraph graphs to emit structured
decision/outcome events to Audifact for full auditability.

- Logs graph, node, LLM, tool executions
- Uses input/output hashes (no raw prompts by default)
- Links decisions to outcomes via event hashes
- Graceful: never breaks your graph on logging failure
- Supports LangGraph interrupts as human approval events
"""

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from uuid import UUID

try:
    from langchain_core.callbacks.base import BaseCallbackHandler
    from langchain_core.outputs import LLMResult
    from langchain_core.runnables import RunnableConfig
    LANGCHAIN_AVAILABLE = True
except ImportError:
    BaseCallbackHandler = object  # type: ignore
    LLMResult = dict  # type: ignore
    RunnableConfig = dict  # type: ignore
    LANGCHAIN_AVAILABLE = False


# --- Auto key management for first-time users ---

def _resolve_keys_file() -> Path:
    """Prefer project-local .audifact/keys.json if .audifact/ dir exists or will be created,
    otherwise fall back to ~/.audifact/keys.json .
    """
    cwd = Path.cwd()
    local_dir = cwd / ".audifact"
    local_file = local_dir / "keys.json"
    if local_file.exists() or local_dir.exists():
        local_dir.mkdir(parents=True, exist_ok=True)
        return local_file
    home = Path.home() / ".audifact" / "keys.json"
    home.parent.mkdir(parents=True, exist_ok=True)
    return home


def _load_or_create_signing_key(agent_name: str = "langgraph") -> tuple[dict, bool, Path]:
    """Load or create signing key for the specific agent_name.
    Storage format supports multiple agents:
      {"agents": {"my-agent": {"private_key": "...", "public_key": "..." }, ... }}
    Returns (keypair_dict, is_first_for_this_agent, path)
    """
    path = _resolve_keys_file()
    data = {}
    if path.exists():
        with open(path, "r") as f:
            data = json.load(f) or {}

    # Backward compat: old format was a flat keypair dict
    if isinstance(data, dict) and "private_key" in data and "agents" not in data:
        # Migrate old key to the default "langgraph" (previous implicit name)
        data = {"agents": {"langgraph": data}}

    agents = data.setdefault("agents", {})

    if agent_name in agents:
        return agents[agent_name], False, path

    # New keypair for this agent name
    keys = AudifactClient.generate_keypair()
    agents[agent_name] = keys

    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass

    return keys, True, path


def _looks_like_runnable_or_graph(obj: Any) -> bool:
    """Heuristic to detect LangGraph graph builders or compiled apps for AudifactTracer(graph) syntax."""
    if obj is None:
        return False
    return (
        hasattr(obj, "invoke")
        or hasattr(obj, "compile")
        or hasattr(obj, "add_node")
        or hasattr(obj, "add_edge")
    )

from audifact.client import (
    AudifactClient,
    AudifactError,
    log_tracer,
    open_tracer_client,
    private_error_text,
    resolve_base_url,
    resolve_public_flags,
    tracer_public_fields,
    warn_missing_client,
    warn_once,
    warn_send_failure,
)


def _stable_json(obj: Any) -> str:
    """Stable JSON for hashing (same as core SDK)."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def _hash(obj: Any, length: int = 16) -> Optional[str]:
    """Return short hash of object. None if can't serialize."""
    if obj is None:
        return None
    try:
        s = _stable_json(obj)
        return hashlib.sha256(s.encode("utf-8")).hexdigest()[:length]
    except Exception:
        return "unhashable"


class AudifactCallbackHandler(BaseCallbackHandler):
    """Internal callback handler that emits to Audifact."""

    def __init__(self, tracer: "AudifactTracer"):
        super().__init__()
        self.tracer = tracer
        self.run_decisions: Dict[str, Optional[str]] = {}
        self.graph_decision_hash: Optional[str] = None
        self._start_times: Dict[str, float] = {}

    def _log(self, msg: str) -> None:
        log_tracer(self.tracer, "[AudifactTracer]", msg, debug=self.tracer.debug)

    def _note_callback_error(self, error: BaseException) -> None:
        """Missing client gets the shared one-time warning. A real send gets the send warning."""
        if getattr(self.tracer, "client", None) is None:
            warn_missing_client(self.tracer, "[AudifactTracer]", error)
        else:
            warn_send_failure(self.tracer, "[AudifactTracer]", error)

    def _safe(self, fn, *args, **kwargs) -> None:
        try:
            fn(*args, **kwargs)
        except Exception as e:
            self._note_callback_error(e)
            self._log(f"non-fatal logging error: {e}")

    # --- Helpers for include_context (clarity over terseness) ---
    def _build_context_json(self, raw_input: Any, inp_hash: Optional[str] = None) -> dict:
        """Build context_json for log_decision.

        Default (safe): only the hash.
        When tracer.include_context=True: include the full input data (plus hash).
        That blob is private. Nothing is public unless include_public_labels
        or include_public_context is on. include_context never publishes.
        """
        if self.tracer.include_context and raw_input is not None:
            cj = {"input": raw_input}
            if inp_hash:
                cj["input_hash"] = inp_hash
            return cj
        return {"input_hash": inp_hash} if inp_hash else {}

    def _build_outcome_metadata(self, base: dict) -> dict:
        """Build metadata_json for log_outcome.

        Always includes the provided base (with hashes, run_id, duration_ms,
        token_usage, etc.). Large traced outputs should be passed separately
        via the output_json= parameter to log_outcome (when include_context=True).
        """
        return dict(base) if base else {}

    # --- Chain / Graph / Node hooks ---
    def on_chain_start(
        self,
        serialized: Dict[str, Any],
        inputs: Dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        self._safe(
            self._on_chain_start,
            serialized,
            inputs,
            run_id,
            parent_run_id,
            tags or [],
            metadata or {},
        )

    def _on_chain_start(
        self,
        serialized: Dict[str, Any],
        inputs: Dict[str, Any],
        run_id: UUID,
        parent_run_id: Optional[UUID],
        tags: List[str],
        metadata: Dict[str, Any],
    ) -> None:
        node_name = metadata.get("langgraph_node")
        name = serialized.get("name", "chain") if serialized else "chain"

        if node_name:
            d_type = "graph_node"
            d_val = node_name
            public = f"Executing node: {node_name}"
        elif parent_run_id is None:
            d_type = "graph_run"
            d_val = getattr(self.tracer, "_graph_name", None) or name or "langgraph"
            public = f"Graph run started: {d_val}"
        else:
            d_type = "subchain"
            d_val = name
            public = f"Sub-chain: {name}"

        inp_h = self.tracer._hash(inputs)

        meta = {
            "node_name": node_name,
            "chain_name": name,
            "run_id": str(run_id),
            "parent_run_id": str(parent_run_id) if parent_run_id else None,
            "tags": tags,
            "input_hash": inp_h,
        }

        try:
            dec = self.tracer._get_client().log_decision(
                decision_type=d_type,
                decision_value=d_val,
                context_json=self._build_context_json(inputs, inp_h),
                metadata_json=meta,
                **self.tracer._public_fields(public_decision_label=public),
            )
            dh = dec.get("event_hash")
            self.run_decisions[str(run_id)] = dh
            if parent_run_id is None:
                self.graph_decision_hash = dh
        except Exception as e:
            self._note_callback_error(e)
            self._log(f"chain_start submit failed: {e}")
            self.run_decisions[str(run_id)] = None

        self._start_times[str(run_id)] = time.time()

    def on_chain_end(
        self,
        outputs: Dict[str, Any],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._safe(self._on_chain_end, outputs, run_id)

    def _on_chain_end(self, outputs: Dict[str, Any], run_id: UUID) -> None:
        out_h = self.tracer._hash(outputs)
        dh = self.run_decisions.pop(str(run_id), None)
        is_graph = str(run_id) == (self.graph_decision_hash or "")

        try:
            if dh:
                base_meta = {
                    "output_hash": out_h,
                    "run_id": str(run_id),
                    "duration_ms": (time.time() - self._start_times.pop(str(run_id), time.time())) * 1000,
                }
                output_json = outputs if self.tracer.include_context else None
                self.tracer._get_client().log_outcome(
                    decision_event_hash=dh,
                    outcome_type="graph_end" if is_graph else "node_end",
                    outcome_value=1.0,
                    metadata_json=self._build_outcome_metadata(base_meta),
                    output_json=output_json,
                )
        except Exception as e:
            self._note_callback_error(e)
            self._log(f"chain_end submit failed: {e}")

        # Detect LangGraph interrupt / human-in-the-loop
        if isinstance(outputs, dict) and "__interrupt__" in outputs:
            intr = outputs["__interrupt__"]
            try:
                self.tracer.client.log_decision(
                    decision_type="human_interrupt",
                    decision_value="approval_required",
                    context_json={"interrupt_hash": self.tracer._hash(intr)},
                    metadata_json={
                        "run_id": str(run_id),
                        "graph_decision": self.graph_decision_hash,
                    },
                    **self.tracer._public_fields(
                        public_decision_label="Graph interrupted for human input/approval",
                    ),
                )
            except Exception as e:
                self._note_callback_error(e)
                self._log(f"interrupt log failed: {e}")

    def on_chain_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        self._safe(self._on_chain_error, error, run_id)

    def _on_chain_error(self, error: BaseException, run_id: UUID) -> None:
        dh = self.run_decisions.pop(str(run_id), None)
        if dh:
            try:
                self.tracer._get_client().log_outcome(
                    decision_event_hash=dh,
                    outcome_type="error",
                    outcome_value=0.0,
                    metadata_json={
                        "error": private_error_text(error, self.tracer.include_context, 500),
                        "run_id": str(run_id),
                    },
                )
            except Exception as e:
                self._note_callback_error(e)

    # --- LLM hooks ---
    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        invocation_params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        self._safe(
            self._on_llm_start,
            serialized,
            prompts,
            run_id,
            parent_run_id,
            invocation_params or {},
        )

    def _on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        run_id: UUID,
        parent_run_id: Optional[UUID],
        invocation_params: Dict[str, Any],
    ) -> None:
        model = (
            invocation_params.get("model")
            or invocation_params.get("model_name")
            or serialized.get("name", "unknown-llm")
        )
        prompt_data = {"prompts": prompts}
        inp_h = self.tracer._hash(prompt_data)

        meta = {
            "model": model,
            "run_id": str(run_id),
            "parent_run_id": str(parent_run_id) if parent_run_id else None,
            "input_hash": inp_h,
        }

        try:
            dec = self.tracer._get_client().log_decision(
                decision_type="llm_call",
                decision_value=model,
                context_json=self._build_context_json(prompt_data, inp_h),
                metadata_json=meta,
                **self.tracer._public_fields(public_decision_label=f"LLM call: {model}"),
            )
            self.run_decisions[str(run_id)] = dec.get("event_hash")
        except Exception as e:
            self._note_callback_error(e)
            self._log(f"llm_start failed: {e}")

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        self._safe(self._on_llm_end, response, run_id)

    def _on_llm_end(self, response: LLMResult, run_id: UUID) -> None:
        dh = self.run_decisions.pop(str(run_id), None)
        usage: Dict[str, Any] = {}
        if isinstance(response.llm_output, dict):
            usage = response.llm_output.get("token_usage") or {}

        output_texts = (
            [gen.text for gen in (response.generations or [[]])[0]]
            if response.generations else None
        )
        out_h = self.tracer._hash(output_texts)

        if dh:
            try:
                base_meta = {
                    "output_hash": out_h,
                    "token_usage": usage,
                    "run_id": str(run_id),
                }
                output_json = output_texts if self.tracer.include_context else None
                self.tracer._get_client().log_outcome(
                    decision_event_hash=dh,
                    outcome_type="llm_response",
                    outcome_value=1.0,
                    metadata_json=self._build_outcome_metadata(base_meta),
                    output_json=output_json,
                )
            except Exception as e:
                self._note_callback_error(e)
                self._log(f"llm_end failed: {e}")

    # --- Tool hooks ---
    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: Union[str, dict],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        self._safe(self._on_tool_start, serialized, input_str, run_id, parent_run_id)

    def _on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: Union[str, dict],
        run_id: UUID,
        parent_run_id: Optional[UUID],
    ) -> None:
        name = serialized.get("name", "unknown-tool")
        tool_input = input_str
        inp_h = self.tracer._hash(tool_input)

        try:
            dec = self.tracer._get_client().log_decision(
                decision_type="tool_call",
                decision_value=name,
                context_json=self._build_context_json(tool_input, inp_h),
                metadata_json={
                    "tool": name,
                    "run_id": str(run_id),
                    "parent_run_id": str(parent_run_id) if parent_run_id else None,
                },
                **self.tracer._public_fields(public_decision_label=f"Tool call: {name}"),
            )
            self.run_decisions[str(run_id)] = dec.get("event_hash")
        except Exception as e:
            self._note_callback_error(e)
            self._log(f"tool_start failed: {e}")

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._safe(self._on_tool_end, output, run_id)

    def _on_tool_end(self, output: Any, run_id: UUID) -> None:
        dh = self.run_decisions.pop(str(run_id), None)
        out_h = self.tracer._hash(output)

        if dh:
            try:
                base_meta = {"output_hash": out_h, "run_id": str(run_id)}
                output_json = output if self.tracer.include_context else None
                self.tracer._get_client().log_outcome(
                    decision_event_hash=dh,
                    outcome_type="tool_result",
                    outcome_value=1.0,
                    metadata_json=self._build_outcome_metadata(base_meta),
                    output_json=output_json,
                )
            except Exception as e:
                self._note_callback_error(e)
                self._log(f"tool_end failed: {e}")

    # Optional: error for tools/llm
    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._safe(self._on_generic_error, error, run_id, "tool")

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._safe(self._on_generic_error, error, run_id, "llm")

    def _on_generic_error(self, error: BaseException, run_id: UUID, kind: str) -> None:
        dh = self.run_decisions.pop(str(run_id), None)
        if dh:
            try:
                self.tracer._get_client().log_outcome(
                    decision_event_hash=dh,
                    outcome_type=f"{kind}_error",
                    outcome_value=0.0,
                    metadata_json={
                        "error": private_error_text(error, self.tracer.include_context, 300),
                    },
                )
            except Exception as e:
                self._note_callback_error(e)


class _AudifactWrapped:
    """Transparent wrapper around a LangGraph compiled app / Runnable."""

    def __init__(self, inner: Any, tracer: "AudifactTracer"):
        self._inner = inner
        self._tracer = tracer

    def _prepare_config(self, config: Any = None) -> dict:
        if config is None:
            config = {}
        elif not isinstance(config, dict):
            try:
                config = dict(config)
            except Exception:
                config = {"configurable": config}

        cbs = config.get("callbacks") or []
        if not isinstance(cbs, (list, tuple)):
            cbs = [cbs] if cbs is not None else []

        handler = AudifactCallbackHandler(self._tracer)
        config = dict(config)
        config["callbacks"] = list(cbs) + [handler]
        return config

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        cfg = self._prepare_config(config)
        return self._inner.invoke(input, config=cfg, **kwargs)

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        cfg = self._prepare_config(config)
        return await self._inner.ainvoke(input, config=cfg, **kwargs)

    def stream(self, input: Any, config: Any = None, **kwargs: Any):
        cfg = self._prepare_config(config)
        return self._inner.stream(input, config=cfg, **kwargs)

    async def astream(self, input: Any, config: Any = None, **kwargs: Any):
        cfg = self._prepare_config(config)
        return self._inner.astream(input, config=cfg, **kwargs)

    def batch(self, inputs: List[Any], config: Any = None, **kwargs: Any) -> List[Any]:
        cfg = self._prepare_config(config)
        return self._inner.batch(inputs, config=cfg, **kwargs)

    # Delegate everything else (with_config, get_graph etc)
    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __repr__(self) -> str:
        return f"AudifactWrapped({self._inner!r})"


class AudifactTracer:
    """
    Production-ready LangGraph tracer for Audifact.

    Automatically captures the full execution trace of your LangGraph
    as auditable, signed events (decisions + outcomes).

    Usage:
        from audifact.langgraph import AudifactTracer
        from langgraph.graph import StateGraph

        # Simple & recommended for users with API key from signup:
        app = graph.compile()
        traced_app = AudifactTracer(api_key="af_YOUR_API_KEY_HERE").wrap(app)
        result = traced_app.invoke(state)

        # Advanced:
        traced_app = AudifactTracer(client=client).wrap(app)

    Features:
    - Graph / node lifecycle
    - LLM and tool calls (with model/tool names)
    - Route decisions (via node execution order)
    - Human-in-the-loop / interrupts
    - Input/output hashes (raw prompts/IO omitted by default)
    - Non-breaking: logging failures are swallowed
    - Works with sync + async invoke/stream
    - Opt-in `include_context=True` to store full inputs (in context_json on decisions)
      and full outputs/results (via output_json on outcomes; small metadata stays in metadata_json). Default=False for privacy.

    **WARNING on include_context**:
        include_context=True will embed richer/full input and output data directly
        into the signed events sent to Audifact (context_json for decisions,
        metadata_json for outcomes). This is ONLY for cases where you explicitly
        want/need the raw data for audit (e.g. regulated environments with
        non-sensitive graphs). It is OFF by default. Never enable this if your
        application handles PII, secrets, user prompts, or other sensitive data.
        Full private data is stored only when you pass include_context=True.
        Nothing is public unless you turn on include_public_labels or
        include_public_context. include_context never publishes a public field.

    Metadata stored:
    - node_name, run_id, input/output hashes, token_usage, duration, etc.
      (plus full input/output when include_context=True)

    Simple usage (new users with API key from signup):
        AudifactTracer(api_key="af_YOUR_API_KEY_HERE")

    The adapter will:
    - Auto-generate a stable signing keypair (saved locally) if needed
    - Auto-resolve your default organization from the API key
    - Auto-register the agent on first use
    - Print a one-time helpful welcome message
    """

    def __new__(cls, target=None, client=None, **kwargs):
        """Support AudifactTracer(graph) syntax by returning wrapped result directly."""
        if target is not None and client is None and _looks_like_runnable_or_graph(target):
            inst = super().__new__(cls)
            # manually init (target not passed as client)
            inst.__init__(client=None, **kwargs)
            return inst.wrap(target)
        return super().__new__(cls)

    def __init__(
        self,
        client: Optional[AudifactClient] = None,
        api_key: Optional[str] = None,
        log_raw: bool = False,
        debug: bool = False,
        agent_name: str = "langgraph",
        include_context: bool = False,
        include_public_labels: bool | None = None,
        include_public_context: bool | None = None,
        **client_kwargs: Any,
    ):
        self.log_raw = log_raw
        self.debug = debug
        self.agent_name = agent_name
        # log_raw used to be stored and ignored. Do not start storing prompts for old callers.
        self.include_context = include_context
        self.include_public_labels, self.include_public_context = resolve_public_flags(
            client,
            include_public_labels,
            include_public_context,
        )
        if log_raw:
            warn_once(
                self,
                "log_raw",
                "[AudifactTracer] WARNING: log_raw is ignored. "
                "Pass include_context=True to store prompts and outputs.",
            )

        if client is not None:
            self.client = client
            self._client_kwargs = None
        else:
            # Support api_key= as primary simple way
            if api_key:
                client_kwargs["api_key"] = api_key
            self.client = None
            self._client_kwargs = client_kwargs
            self._setup_client_with_api_key()

    def _setup_client_with_api_key(self) -> None:
        """Primary path for new users: api_key provided (from signup).
        Auto-generate signing keypair if needed, create client, auto-resolve org/agent.
        """
        api_key = (
            self._client_kwargs.get("api_key")
            or os.getenv("AUDIFACT_API_KEY")
            or os.getenv("API_KEY")
        )
        if not api_key:
            raise RuntimeError(
                "AudifactTracer requires an API key for simple usage.\n"
                "Usage: AudifactTracer(api_key='af_YOUR_API_KEY_HERE')"
                "Get your API key by signing up at the Audifact website.\n"
                "Advanced users: pass client=AudifactClient(...) instead."
            )

        # Get or auto-generate private signing key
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
        except Exception as e:
            if self.debug:
                print(f"[AudifactTracer] client setup failed: {e}")
            self.client = None
            return

        # Org is scoped server-side from the API key (client omits organization_id).
        # A failed ensure_agent must not drop the client.
        agent_id = None
        if self.agent_name:
            try:
                agent_id = c.ensure_agent(self.agent_name)
            except Exception as e:
                if self.debug:
                    print(f"[AudifactTracer] ensure_agent non-fatal: {e}", flush=True)

        self.client = c

        if is_first:
            public_key = keys.get("public_key") or c.public_key
            print(
                f"\n"
                f"Welcome to Audifact LangGraph tracing.\n\n"
                f"API key accepted. Signing keys saved to: {keys_path}\n"
                f"Agent id: {agent_id or 'not registered yet'}\n"
                f"Public key: {public_key}\n\n"
                f"Agent '{self.agent_name}' will log LangGraph runs to Audifact.\n\n"
                f"Next steps:\n"
                f"  • Run your graph - events appear in the ledger\n"
                f"  • View at your Audifact dashboard (e.g. /account/credits or explorer)\n"
                f"  • For more control, pass an explicit client=AudifactClient(...)\n"
                f"\n",
                flush=True,
            )

    def _maybe_build_client(self, **kwargs) -> Optional[AudifactClient]:
        """Only for explicit private key paths (advanced)."""
        pk = (
            kwargs.get("private_key_b64")
            or os.getenv("AUDIFACT_PRIVATE_KEY_B64")
            or os.getenv("PRIVATE_KEY_B64")
        )
        if not pk:
            return None

        explicit = kwargs.get("base_url")
        base_url = resolve_base_url(explicit if isinstance(explicit, str) else None)
        api_key = kwargs.get("api_key") or os.getenv("AUDIFACT_API_KEY") or os.getenv("API_KEY")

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
                        print(f"[AudifactTracer] ensure_agent non-fatal: {e}", flush=True)
            return c
        except Exception as e:
            if self.debug:
                print(f"[AudifactTracer] could not build client: {e}")
            return None

    def _get_client(self) -> AudifactClient:
        """Get or lazily create the client, with clear error if missing."""
        if self.client is None:
            if self._client_kwargs:
                self.client = self._maybe_build_client(**self._client_kwargs)
            if self.client is None:
                raise RuntimeError(
                    "AudifactTracer requires an API key.\n"
                    "Simple usage: AudifactTracer(api_key='af_YOUR_API_KEY_HERE')"
                    "Get your API key after signing up on the Audifact website.\n"
                    "Advanced: AudifactTracer(client=AudifactClient(private_key_b64=..., api_key=...))"
                )
        return self.client

    def _hash(self, obj: Any) -> Optional[str]:
        return _hash(obj)

    def _public_fields(self, **fields: Any) -> dict:
        return tracer_public_fields(self, **fields)

    def wrap(self, target: Any) -> Any:
        """Wrap a StateGraph builder or compiled Pregel/Runnable."""
        if not LANGCHAIN_AVAILABLE:
            raise ImportError(
                "LangGraph/LangChain not installed. "
                "pip install 'git+https://github.com/audifact/audifact-sdk.git@v0.6.0[langgraph]'"
            )

        # Support wrapping before compile
        if hasattr(target, "compile") and not hasattr(target, "invoke"):
            class _BuilderWrapper:
                def __init__(s, builder, tracer):
                    s.builder = builder
                    s.tracer = tracer

                def compile(s, **kwargs):
                    compiled = s.builder.compile(**kwargs)
                    return s.tracer.wrap(compiled)

                def __getattr__(s, name):
                    return getattr(s.builder, name)

            return _BuilderWrapper(target, self)

        # Normal runnable / compiled app
        return _AudifactWrapped(target, self)

    def __call__(self, target: Any) -> Any:
        """Allow AudifactTracer(graph) syntax."""
        return self.wrap(target)


# Back-compat alias
Tracer = AudifactTracer
