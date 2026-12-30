"""
AudifactTracer for CrewAI.

Automatically instruments CrewAI crews to emit structured
decision/outcome events to Audifact for full auditability.

- Logs crew_run, task_execution, agent_execution + outcomes
- Full hierarchy with parent linking via decision_event_hash + metadata
- Uses input/output hashes (no raw prompts by default)
- Links decisions to outcomes via event hashes
- Safe wrapping: uses wrapper classes only (no setattr on Pydantic Task/Agent)
- Graceful: never breaks your Crew execution on logging failure
- Works against the hosted API unless base_url or AUDIFACT_BASE_URL is set
- Opt-in `include_context=True` to store full inputs (in context_json on decisions)
  and full outputs/results (via output_json on outcomes; small metadata stays in metadata_json). Default=False for privacy.
"""

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional
from uuid import uuid4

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
    warn_send_failure,
)


# --- Auto key management for first-time users (exact match to LangGraph) ---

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


def _load_or_create_signing_key(agent_name: str = "crewai") -> tuple[dict, bool, Path]:
    """Load or create signing key for the specific agent_name.
    Storage format supports multiple agents:
      {"agents": {"my-crew": {"private_key": "...", "public_key": "..." }, ... }}
    Returns (keypair_dict, is_first_for_this_agent, path)
    """
    path = _resolve_keys_file()
    data = {}
    if path.exists():
        with open(path, "r") as f:
            data = json.load(f) or {}

    # Backward compat: old format was a flat keypair dict
    if isinstance(data, dict) and "private_key" in data and "agents" not in data:
        data = {"agents": {"crewai": data}}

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


class AudifactTracer:
    """
    Production-ready CrewAI tracer for Audifact.

    Automatically captures the full execution trace of your Crew
    as auditable, signed events (decisions + outcomes).

    Usage:
        from audifact.crewai import AudifactTracer
        from crewai import Crew, Agent, Task

        # Simple & recommended (API key auto-resolves org):
        crew = Crew(agents=[...], tasks=[...])
        traced = AudifactTracer(api_key="af_YOUR_API_KEY_HERE").wrap(crew)
        result = traced.kickoff()

        # With debug:
        traced = AudifactTracer(api_key="af_YOUR_API_KEY_HERE", debug=True, agent_name="my-research-crew").wrap(crew)

    Features:
    - crew_run → task_execution → agent_execution hierarchy
    - Input/output hashes (raw content omitted by default)
    - Latency, model, roles, task ids in metadata
    - Non-breaking: all logging is best-effort
    - Safe: pure wrapper classes only (no setattr whatsoever on Pydantic Task or Agent)
    - Organization scoped from API key server-side (no client organization_id)
    - Works against the hosted API unless base_url or AUDIFACT_BASE_URL is set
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

    The adapter will:
    - Auto-generate a stable signing keypair (saved locally) if needed
    - Auto-resolve your default organization from the API key
    - Auto-register the agent on first use
    - Print a one-time helpful welcome message (first key only)
    """

    def __new__(cls, target=None, client=None, **kwargs):
        """Support AudifactTracer(crew) syntax by returning wrapped result directly."""
        if target is not None and client is None:
            if hasattr(target, "kickoff") and hasattr(target, "agents"):
                inst = super().__new__(cls)
                inst.__init__(client=None, **kwargs)
                return inst.wrap(target)
        return super().__new__(cls)

    def __init__(
        self,
        client: Optional[AudifactClient] = None,
        api_key: Optional[str] = None,
        debug: bool = False,
        agent_name: str = "crewai",
        include_context: bool = False,
        include_public_labels: bool | None = None,
        include_public_context: bool | None = None,
        **client_kwargs: Any,
    ):
        self.debug = debug
        self.agent_name = agent_name or "crewai"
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
        """Primary path for new users: api_key provided (from signup).
        Auto-generate signing keypair if needed, create client, auto-resolve org/agent.
        Works against the hosted API unless base_url or AUDIFACT_BASE_URL is set.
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
            if self.agent_name:
                try:
                    c.ensure_agent(self.agent_name)
                except Exception as ensure_e:
                    if self.debug:
                        self._log(f"ensure_agent non-fatal: {ensure_e}")

            self.client = c

            if is_first:
                print(
                    f"\n"
                    f"🎉 Welcome to Audifact CrewAI tracing!\n\n"
                    f"API key accepted. Generated a signing keypair for event authenticity.\n"
                    f"Keys saved to: {keys_path}\n\n"
                    f"Agent '{self.agent_name}' and default org will be auto-created/resolved.\n"
                    f"CrewAI runs will now automatically log to Audifact.\n\n"
                    f"Next steps:\n"
                    f"  • Run your crew - events appear in the ledger\n"
                    f"  • View at your Audifact dashboard (e.g. /account/credits or explorer)\n"
                    f"  • For more control, pass an explicit client=AudifactClient(...)\n"
                    f"\n",
                    flush=True,
                )
        except Exception as e:
            if self.debug:
                self._log(f"client setup with api_key failed: {e}")
            # Resilient fallback: always provide a client when api_key is given.
            # Do not let org resolution kill tracing. Server can resolve org from X-API-Key.
            try:
                c = open_tracer_client(AudifactClient, self,
                    private_key_b64=pk,
                    base_url=base_url,
                    api_key=None,   # prevent internal get_or_create_org
                    debug=self.debug,
                )
                if api_key:
                    c.session.headers["X-API-Key"] = api_key
                self.client = c
                if self.debug:
                    self._log("Resilient client initialized (api_key header set; org resolution deferred to server)")
            except Exception as e2:
                if self.debug:
                    self._log(f"resilient client creation failed too: {e2}")
                self.client = None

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
                except Exception:
                    pass
            return c
        except Exception as e:
            if self.debug:
                self._log(f"could not build client: {e}")
            # resilient
            try:
                c = open_tracer_client(AudifactClient, self,
                    private_key_b64=pk,
                    base_url=base_url,
                    api_key=None,
                    debug=self.debug,
                )
                if api_key:
                    c.session.headers["X-API-Key"] = api_key
                return c
            except Exception:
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

    def _log(self, msg: str) -> None:
        log_tracer(self, "[AudifactCrewAI]", msg, debug=self.debug)

    def _safe(self, fn, *args, **kwargs) -> None:
        try:
            fn(*args, **kwargs)
        except Exception as e:
            self._log(f"non-fatal logging error: {e}")

    def _hash(self, obj: Any) -> Optional[str]:
        return _hash(obj)

    # --- Helpers for include_context (clarity over terseness, matching LangGraph) ---
    def _build_context_json(self, raw_input: Any, inp_hash: Optional[str] = None) -> dict:
        """Build context_json for log_decision.
        Default (safe): only the hash.
        When include_context=True: include the full input data (plus hash).
        """
        if self.include_context and raw_input is not None:
            return {
                "input": raw_input,
                "input_hash": inp_hash
            }
        return {"input_hash": inp_hash} if inp_hash else {}

    def _build_outcome_metadata(self, base: dict) -> dict:
        """Build metadata_json for log_outcome.

        Always includes base fields (duration_ms, output_hash, task_id, agent_role, etc.).
        The traced large output/result should be passed separately via output_json=
        to log_outcome when include_context=True.
        """
        return dict(base) if base else {}

    def _prepare_output_json(self, raw_output: Any) -> Any:
        """Safely prepare output for output_json (handles CrewAI TaskOutput, Pydantic, etc.).
        Converts complex objects to dicts for JSON serialization when include_context=True.
        """
        if raw_output is None:
            return None
        # Safe handling of CrewAI TaskOutput and other complex objects
        if hasattr(raw_output, 'dict') and callable(raw_output.dict):   # Pydantic v1
            try:
                return raw_output.dict()
            except:
                return str(raw_output)
        elif hasattr(raw_output, 'model_dump') and callable(raw_output.model_dump):  # Pydantic v2
            try:
                return raw_output.model_dump()
            except:
                return str(raw_output)
        else:
            return raw_output

    # --- Helpers for include_context (clarity over terseness, matching LangGraph) ---
    def _build_context_json2(self, raw_input: Any, inp_hash: Optional[str] = None) -> dict:
        """Build context_json for log_decision.

        Default (safe): only the hash.
        When include_context=True: include the full input data (plus hash).
        This is private context only. Public fields stay off unless
        include_public_labels or include_public_context is on.
        """
        if self.include_context and raw_input is not None:
            cj = {"input": raw_input}
            if inp_hash:
                cj["input_hash"] = inp_hash
            return cj
        return {"input_hash": inp_hash} if inp_hash else {}

    def _build_outcome_metadata2(self, base: dict) -> dict:
        """(Legacy) Build metadata_json for log_outcome.
        See _build_outcome_metadata for current usage.
        """
        return dict(base) if base else {}

    def _public_fields(self, **fields: Any) -> dict:
        return tracer_public_fields(self, **fields)

    def wrap(self, crew: Any) -> Any:
        """Wrap a Crew (or crew-like object) with safe tracing."""
        if crew is None:
            return crew

        original_kickoff = getattr(crew, "kickoff", None)
        if original_kickoff is None:
            self._log("No kickoff found on target; returning unchanged")
            return crew

        tracer = self

        def traced_kickoff(*args, **kwargs):
            run_id = str(uuid4())
            start_time = time.time()

            # Obtain client (best effort; non-breaking)
            client = None
            try:
                client = tracer._get_client()
            except Exception as e:
                warn_missing_client(tracer, "[AudifactCrewAI]", e)

            if client is None:
                # Run completely untraced (non-breaking)
                return original_kickoff(*args, **kwargs)
            if self.debug:
                self._log(f"client ready, base_url={getattr(client, 'base_url', '?')}")

            # === Crew level start ===
            root_dh = None
            try:
                crew_input = kwargs or (args[0] if args else None)
                dec = client.log_decision(
                    decision_type="crew_run",
                    decision_value=tracer.agent_name,
                    context_json=tracer._build_context_json(crew_input),
                    metadata_json={
                        "run_id": run_id,
                        "agent_name": tracer.agent_name,
                        "num_tasks": len(getattr(crew, "tasks", []) or []),
                        "num_agents": len(getattr(crew, "agents", []) or []),
                    },
                    **tracer._public_fields(
                        public_decision_label=f"Crew run started: {tracer.agent_name}",
                    ),
                )
                root_dh = dec.get("event_hash")
            except Exception as e:
                tracer._log(f"crew_run decision failed: {e}")
                warn_send_failure(tracer, "[AudifactCrewAI]", e)

            # Local mutable state for hierarchy (closed over by patches)
            parent_stack = [root_dh] if root_dh else []

            def get_parent():
                return parent_stack[-1] if parent_stack else None

            def push(dh):
                if dh:
                    parent_stack.append(dh)

            def pop():
                if parent_stack:
                    return parent_stack.pop()
                return None

            # === Pure wrapper classes (no setattr on any Pydantic Task/Agent at all) ===
            # Prepare wrappers, but install them ONLY around the actual task execution
            # (after prepare_kickoff / setup) by wrapping the _run_*_process methods.
            # This ensures prepare/setup see real Agents/Tasks.
            try:
                from crewai import Task, Agent as _CrewAgent
            except ImportError:
                tracer._log("crewai not importable inside wrap; running original")
                return original_kickoff(*args, **kwargs)

            orig_tasks = list(getattr(crew, "tasks", []) or [])
            orig_agents = list(getattr(crew, "agents", []) or [])

            agent_map: Dict[int, Any] = {}

            class TracedAgent:
                """Wrapper around a real CrewAI Agent. Never mutates the original."""
                def __init__(self, real_agent: Any, run_id: str, get_parent: Callable, push: Callable, pop: Callable, client: Any, tracer: Any):
                    object.__setattr__(self, "_real", real_agent)
                    object.__setattr__(self, "_run_id", run_id)
                    object.__setattr__(self, "_get_parent", get_parent)
                    object.__setattr__(self, "_push", push)
                    object.__setattr__(self, "_pop", pop)
                    object.__setattr__(self, "_client", client)
                    object.__setattr__(self, "_tracer", tracer)

                def execute_task(self, task, context=None, tools=None):
                    agent_start = time.time()
                    role = getattr(self._real, "role", "unknown")
                    task_id = str(getattr(task, "id", "")) if task is not None else ""

                    model = None
                    try:
                        llm = getattr(self._real, "llm", None)
                        if llm is not None:
                            model = getattr(llm, "model", None) or getattr(llm, "model_name", None) or getattr(llm, "_model", None)
                            if not model and hasattr(llm, "__class__"):
                                model = llm.__class__.__name__
                    except Exception:
                        pass

                    dh = None
                    try:
                        agent_input = context or (getattr(task, 'description', None) if task else None)
                        inp_h = self._tracer._hash(agent_input)
                        meta = {
                            "run_id": self._run_id,
                            "agent_role": role,
                            "task_id": task_id,
                            "model": model,
                            "parent_decision_hash": self._get_parent(),
                            "parent_event_hash": self._get_parent(),
                        }
                        dec = self._client.log_decision(
                            decision_type="agent_execution",
                            decision_value=role,
                            context_json=self._tracer._build_context_json(agent_input, inp_h),
                            metadata_json=meta,
                            **self._tracer._public_fields(
                                public_decision_label=f"Agent executing: {role}",
                            ),
                        )
                        dh = dec.get("event_hash")
                    except Exception as e:
                        self._tracer._log(f"agent decision failed: {e}")
                        warn_send_failure(self._tracer, "[AudifactCrewAI]", e)

                    if dh:
                        self._push(dh)

                    try:
                        result = self._real.execute_task(task, context=context, tools=tools)
                        dur = round((time.time() - agent_start) * 1000)
                        out_h = self._tracer._hash(result)
                        if dh:
                            base_meta = {
                                "run_id": self._run_id,
                                "agent_role": role,
                                "task_id": task_id,
                                "model": model,
                                "duration_ms": dur,
                                "output_hash": out_h,
                            }
                            output_json = self._tracer._prepare_output_json(result) if self._tracer.include_context else None
                            self._client.log_outcome(
                                decision_event_hash=dh,
                                outcome_type="agent_final_answer",
                                outcome_value=1.0,
                                metadata_json=self._tracer._build_outcome_metadata(base_meta),
                                output_json=output_json,
                            )
                        return result
                    except Exception as exc:
                        dur = round((time.time() - agent_start) * 1000)
                        if dh:
                            try:
                                self._client.log_outcome(
                                    decision_event_hash=dh,
                                    outcome_type="agent_error",
                                    outcome_value=0.0,
                                    metadata_json={
                                        "run_id": self._run_id,
                                        "agent_role": role,
                                        "error": private_error_text(exc, self._tracer.include_context, 500),
                                        "duration_ms": dur,
                                    },
                                )
                            except Exception as e:
                                warn_send_failure(self._tracer, "[AudifactCrewAI]", e)
                        raise
                    finally:
                        if dh:
                            self._pop()

                def __getattr__(self, name: str):
                    return getattr(self._real, name)

                def __repr__(self):
                    return f"TracedAgent({self._real!r})"

            # create traced agents and map
            traced_agents = []
            for a in orig_agents:
                ta = TracedAgent(a, run_id, get_parent, push, pop, client, tracer)
                traced_agents.append(ta)
                aid = id(a)
                agent_map[aid] = ta

            def _get_traced_agent(real_agent):
                if real_agent is None:
                    return None
                return agent_map.get(id(real_agent), real_agent)

            class TracedTask:
                """Wrapper around a real CrewAI Task. Never mutates the original."""
                def __init__(self, real_task: Any, run_id: str, get_parent: Callable, push: Callable, pop: Callable, client: Any, tracer: Any, agent_lookup: Callable):
                    object.__setattr__(self, "_real", real_task)
                    object.__setattr__(self, "_run_id", run_id)
                    object.__setattr__(self, "_get_parent", get_parent)
                    object.__setattr__(self, "_push", push)
                    object.__setattr__(self, "_pop", pop)
                    object.__setattr__(self, "_client", client)
                    object.__setattr__(self, "_tracer", tracer)
                    object.__setattr__(self, "_agent_lookup", agent_lookup)

                def execute_sync(self, agent=None, context=None, tools=None):
                    task_start = time.time()
                    task_id = str(getattr(self._real, "id", id(self._real)))
                    named = getattr(self._real, "name", None)
                    description = getattr(self._real, "description", "") or ""
                    public_task_name = named or (description[:80] if description else "task")
                    task_name = public_task_name if self._tracer.include_context else (named or "task")
                    agent_role = "unknown"
                    try:
                        ag = agent or getattr(self._real, "agent", None)
                        if ag is not None:
                            agent_role = getattr(ag, "role", str(ag))
                    except Exception:
                        pass

                    dh = None
                    try:
                        inp_h = self._tracer._hash(context)
                        meta = {
                            "run_id": self._run_id,
                            "task_id": task_id,
                            "agent_role": agent_role,
                            "parent_decision_hash": self._get_parent(),
                            "parent_event_hash": self._get_parent(),
                        }
                        if self._tracer.include_context and description:
                            meta["description"] = description[:300]
                        dec = self._client.log_decision(
                            decision_type="task_execution",
                            decision_value=task_name,
                            context_json=self._tracer._build_context_json(context, inp_h),
                            metadata_json=meta,
                            **self._tracer._public_fields(
                                public_decision_label=f"Task: {public_task_name}",
                            ),
                        )
                        dh = dec.get("event_hash")
                    except Exception as e:
                        self._tracer._log(f"task decision failed: {e}")
                        warn_send_failure(self._tracer, "[AudifactCrewAI]", e)

                    if dh:
                        self._push(dh)

                    try:
                        effective_agent = self._agent_lookup(agent) if agent is not None else self._agent_lookup(getattr(self._real, "agent", None))
                        output = self._real.execute_sync(agent=effective_agent, context=context, tools=tools)
                        dur = round((time.time() - task_start) * 1000)
                        out_h = self._tracer._hash(getattr(output, "raw", output) if output is not None else None)
                        if dh:
                            base_meta = {
                                "run_id": self._run_id,
                                "task_id": task_id,
                                "agent_role": agent_role,
                                "duration_ms": dur,
                                "output_hash": out_h,
                            }
                            output_json = self._tracer._prepare_output_json(output) if self._tracer.include_context else None
                            self._client.log_outcome(
                                decision_event_hash=dh,
                                outcome_type="task_complete",
                                outcome_value=1.0,
                                metadata_json=self._tracer._build_outcome_metadata(base_meta),
                                output_json=output_json,
                            )
                        return output
                    except Exception as exc:
                        dur = round((time.time() - task_start) * 1000)
                        if dh:
                            try:
                                self._client.log_outcome(
                                    decision_event_hash=dh,
                                    outcome_type="task_error",
                                    outcome_value=0.0,
                                    metadata_json={
                                        "run_id": self._run_id,
                                        "task_id": task_id,
                                        "error": private_error_text(exc, self._tracer.include_context, 500),
                                        "duration_ms": dur,
                                    },
                                )
                            except Exception as e:
                                warn_send_failure(self._tracer, "[AudifactCrewAI]", e)
                        raise
                    finally:
                        if dh:
                            self._pop()

                def __getattr__(self, name: str):
                    return getattr(self._real, name)

                def __repr__(self):
                    return f"TracedTask({self._real!r})"

            traced_tasks = [TracedTask(t, run_id, get_parent, push, pop, client, tracer, _get_traced_agent) for t in orig_tasks]

            # Save original run process methods (to override only the execution phase)
            orig_run_seq = getattr(crew, "_run_sequential_process", None)
            orig_run_hier = getattr(crew, "_run_hierarchical_process", None)

            def _make_wrapped_runner(orig_runner):
                def _runner():
                    # set wrappers right before the inner _execute_tasks loop
                    object.__setattr__(crew, "tasks", traced_tasks)
                    object.__setattr__(crew, "agents", traced_agents)
                    try:
                        return orig_runner()
                    finally:
                        object.__setattr__(crew, "tasks", orig_tasks)
                        object.__setattr__(crew, "agents", orig_agents)
                return _runner

            # Install wrapped runners on the Crew instance (not touching Task/Agent)
            if orig_run_seq:
                object.__setattr__(crew, "_run_sequential_process", _make_wrapped_runner(orig_run_seq))
            if orig_run_hier:
                object.__setattr__(crew, "_run_hierarchical_process", _make_wrapped_runner(orig_run_hier))

            try:
                result = original_kickoff(*args, **kwargs)
                dur = round((time.time() - start_time) * 1000)
                if root_dh:
                    try:
                        out_h = tracer._hash(getattr(result, "raw", result) if result is not None else None)
                        base_meta = {
                            "run_id": run_id,
                            "duration_ms": dur,
                            "result_hash": out_h,
                        }
                        output_json = tracer._prepare_output_json(result) if tracer.include_context else None
                        client.log_outcome(
                            decision_event_hash=root_dh,
                            outcome_type="crew_complete",
                            outcome_value=1.0,
                            metadata_json=tracer._build_outcome_metadata(base_meta),
                            output_json=output_json,
                        )
                    except Exception as e:
                        tracer._log(f"crew_complete outcome failed: {e}")
                        warn_send_failure(tracer, "[AudifactCrewAI]", e)
                return result
            except Exception as exc:
                dur = round((time.time() - start_time) * 1000)
                if root_dh:
                    try:
                        client.log_outcome(
                            decision_event_hash=root_dh,
                            outcome_type="crew_error",
                            outcome_value=0.0,
                            metadata_json={
                                "run_id": run_id,
                                "duration_ms": dur,
                                "error": private_error_text(exc, tracer.include_context, 500),
                            },
                        )
                    except Exception as e:
                        warn_send_failure(tracer, "[AudifactCrewAI]", e)
                raise
            finally:
                # Restore runner methods and lists
                if orig_run_seq:
                    object.__setattr__(crew, "_run_sequential_process", orig_run_seq)
                if orig_run_hier:
                    object.__setattr__(crew, "_run_hierarchical_process", orig_run_hier)
                object.__setattr__(crew, "tasks", orig_tasks)
                object.__setattr__(crew, "agents", orig_agents)

        # Safe transparent wrapper (never mutates original crew)
        class TracedCrew:
            def __init__(self, inner: Any):
                self._inner = inner

            def kickoff(self, *args: Any, **kwargs: Any) -> Any:
                return traced_kickoff(*args, **kwargs)

            async def akickoff(self, *args: Any, **kwargs: Any) -> Any:
                # Best effort: run the sync path for now (most Crew usage is sync)
                return traced_kickoff(*args, **kwargs)

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

            def __repr__(self) -> str:
                return f"AudifactTracedCrew({self._inner!r})"

        return TracedCrew(crew)

    def __call__(self, target: Any) -> Any:
        """Allow AudifactTracer(crew) direct syntax."""
        return self.wrap(target)


# Back-compat alias
Tracer = AudifactTracer
