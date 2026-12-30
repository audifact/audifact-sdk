"""
AudifactTracer for AutoGen.

Automatically instruments AutoGen GroupChats (and agents) to emit structured
decision/outcome events to Audifact for full auditability.

- Logs group_chat_start, agent_execution, agent_response, group_chat_complete + outcomes
- Full hierarchy with parent linking via decision_event_hash + metadata
- Uses input/output hashes (no raw prompts by default)
- Links decisions to outcomes via event hashes
- Safe wrapping: uses wrapper classes (no direct mutation of user objects where possible)
- Graceful: never breaks your AutoGen execution on logging failure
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
    acquire_client,
    log_tracer,
    open_tracer_client,
    private_error_text,
    resolve_base_url,
    resolve_public_flags,
    tracer_public_fields,
    warn_send_failure,
)


# --- Auto key management for first-time users (exact match to other integrations) ---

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


def _load_or_create_signing_key(agent_name: str = "autogen") -> tuple[dict, bool, Path]:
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

    # Backward compat
    if isinstance(data, dict) and "private_key" in data and "agents" not in data:
        data = {"agents": {"autogen": data}}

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
    Production-ready AutoGen tracer for Audifact.

    Automatically captures GroupChat (and individual agents) execution
    as auditable, signed decision/outcome events.

    Primary usage (wrap GroupChatManager):
        import autogen
        from audifact.autogen import AudifactTracer

        # define agents and groupchat...
        manager = autogen.GroupChatManager(groupchat=groupchat, ...)
        tracer = AudifactTracer(api_key="af_YOUR_API_KEY_HERE", agent_name="my-autogen-team")
        traced_manager = tracer.wrap(manager)
        user_proxy.initiate_chat(traced_manager, message="...")

    Also supports wrapping individual AssistantAgent (secondary).

    Features:
    - group_chat_start → agent_execution (per turn) → agent_response + group_chat_complete
    - Input/output hashes (raw content omitted by default)
    - Context on agent turns (messages)
    - Parent linking via metadata + decision_event_hash
    - Non-breaking, graceful degradation
    - Safe wrappers
    - Opt-in include_context=True for full data
    """

    def __new__(cls, target=None, client=None, **kwargs):
        if target is not None and client is None:
            # heuristic for autogen objects
            if hasattr(target, "groupchat") or hasattr(target, "initiate_chat") or "GroupChatManager" in str(type(target)):
                inst = super().__new__(cls)
                inst.__init__(client=None, **kwargs)
                return inst.wrap(target)
            if hasattr(target, "generate_reply") or "AssistantAgent" in str(type(target)):
                inst = super().__new__(cls)
                inst.__init__(client=None, **kwargs)
                return inst.wrap(target)
        return super().__new__(cls)

    def __init__(
        self,
        client: Optional[AudifactClient] = None,
        api_key: Optional[str] = None,
        debug: bool = False,
        agent_name: str = "autogen",
        include_context: bool = False,
        include_public_labels: bool | None = None,
        include_public_context: bool | None = None,
        **client_kwargs: Any,
    ):
        self.debug = debug
        self.agent_name = agent_name or "autogen"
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

    # --- same setup code as other integrations for consistency ---
    def _setup_client_with_api_key(self) -> None:
        """Primary path for API key users (recommended)."""
        api_key = (
            self._client_kwargs.get("api_key")
            if self._client_kwargs
            else None
        ) or os.getenv("AUDIFACT_API_KEY") or os.getenv("API_KEY")

        if not api_key:
            raise RuntimeError(
                "AudifactTracer requires an API key.\n"
                "Usage: AudifactTracer(api_key='af_YOUR_API_KEY_HERE')"
                "Advanced: AudifactTracer(client=AudifactClient(...))"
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
                    f"\n"
                    f"🎉 Welcome to Audifact AutoGen tracing!\n\n"
                    f"API key accepted. Generated a signing keypair.\n"
                    f"Keys saved to: {keys_path}\n\n"
                    f"Agent '{self.agent_name}' registered.\n"
                    f"AutoGen GroupChats will now emit auditable events.\n\n"
                    f"Next steps:\n"
                    f"  • Run your group chat - events appear in the ledger\n"
                    f"  • View at dashboard / explorer\n"
                    f"\n",
                    flush=True,
                )
        except Exception as e:
            if self.debug:
                self._log(f"client setup failed: {e}")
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
                self.client = c
            except Exception:
                self.client = None

    def _maybe_build_client(self, **kwargs) -> Optional[AudifactClient]:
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
        if self.client is None:
            if self._client_kwargs:
                self.client = self._maybe_build_client(**self._client_kwargs)
            if self.client is None:
                raise RuntimeError(
                    "AudifactTracer requires an API key.\n"
                    "Simple: AudifactTracer(api_key='af_YOUR_API_KEY_HERE')"
                    "Advanced: AudifactTracer(client=AudifactClient(...))"
                )
        return self.client

    def _log(self, msg: str) -> None:
        log_tracer(self, "[AudifactAutoGen]", msg, debug=self.debug)

    def _safe(self, fn: Callable, *args: Any, **kwargs: Any) -> None:
        try:
            fn(*args, **kwargs)
        except Exception as e:
            self._log(f"non-fatal logging error: {e}")

    def _hash(self, obj: Any) -> Optional[str]:
        return _hash(obj)

    # --- helpers for include_context (same as LangGraph) ---
    def _build_context_json(self, raw_input: Any, inp_hash: Optional[str] = None) -> dict:
        if self.include_context and raw_input is not None:
            cj = {"input": raw_input}
            if inp_hash:
                cj["input_hash"] = inp_hash
            return cj
        return {"input_hash": inp_hash} if inp_hash else {}

    def _build_outcome_metadata(self, base: dict) -> dict:
        """Build metadata_json for log_outcome.

        Keeps latency, run_id, agent_name, num_messages, last_speaker etc.
        The actual traced output (reply, result, last_message) should be passed
        via output_json= when include_context=True.
        """
        return dict(base) if base else {}

    def _public_fields(self, **fields: Any) -> dict:
        return tracer_public_fields(self, **fields)

    def wrap(self, target: Any) -> Any:
        """Wrap an AutoGen GroupChatManager (primary) or AssistantAgent."""
        if target is None:
            return target

        # Detect GroupChatManager (classic pyautogen or compat)
        if hasattr(target, "groupchat") and hasattr(target, "initiate_chat"):
            return _AudifactWrappedManager(target, self)

        # Detect individual agent
        if hasattr(target, "generate_reply") and hasattr(target, "name"):
            return _AudifactWrappedAgent(target, self)

        self._log("Target does not look like AutoGen GroupChatManager or AssistantAgent; returning unchanged")
        return target

    def __call__(self, target: Any) -> Any:
        return self.wrap(target)


class _AudifactWrappedManager:
    """Safe wrapper for GroupChatManager (pyautogen 0.5.x classic)."""
    def __init__(self, inner: Any, tracer: AudifactTracer):
        self._inner = inner
        self._tracer = tracer
        self._root_dh = None
        self._run_id = None
        self._chat_active = False
        self._patched = {}  # oid -> original generate_reply

        # Patch generate_reply on the real agent instances so we reliably capture
        # agent_execution / agent_response no matter how GroupChat select returns them.
        self._patch_real_agents()

        # Hook the run_chat registration so group_chat_start/complete are logged
        # for the standard user_proxy.initiate_chat(traced_manager) path.
        self._hook_run_chat_reply()

    def _patch_real_agents(self):
        """Patch generate_reply on the original real agents (in-place).
        This is the reliable way to capture agent turns for classic pyautogen 0.5.x
        because GroupChat returns the real agent objects (via agent_by_name, next_agent, etc).
        We never replace the agents list to avoid breaking isinstance, ==, set, identity checks inside AutoGen.
        """
        gc = getattr(self._inner, "groupchat", None)
        if not gc:
            return
        orig_agents = list(getattr(gc, "agents", []) or [])
        tracer = self._tracer
        wrapper = self

        for real in orig_agents:
            if not hasattr(real, "generate_reply") or id(real) in self._patched:
                continue
            # Skip pure user proxy / human agents for agent_* events (they orchestrate; the LLM agents are the interesting ones)
            cls_name = type(real).__name__.lower()
            if "userproxy" in cls_name or "user_proxy" in cls_name:
                if tracer.debug:
                    tracer._log(f"[DEBUG] skipping patch for user proxy agent {getattr(real, 'name', '?')}")
                continue
            original = real.generate_reply
            self._patched[id(real)] = original

            def make_patched(real_agent, orig_fn, wr, tr):
                def patched_generate(messages=None, sender=None, **kwargs):
                    c = acquire_client(tr, "[AudifactAutoGen]")
                    if c is None:
                        return orig_fn(messages=messages, sender=sender, **kwargs)

                    dh = None
                    agent_name = getattr(real_agent, "name", "agent")

                    # --- Reliable incoming messages extraction for context + hash ---
                    # AutoGen often calls generate_reply(sender=...) without messages=;
                    # the real impl resolves via agent._oai_messages[sender].
                    effective_messages = messages
                    if not effective_messages and sender is not None:
                        try:
                            oai = getattr(real_agent, "_oai_messages", None) or {}
                            effective_messages = oai.get(sender)
                            if effective_messages is None:
                                sname = getattr(sender, "name", None)
                                if sname is not None:
                                    effective_messages = oai.get(sname)
                            if effective_messages is None and oai:
                                vals = list(oai.values())
                                effective_messages = vals[-1] if vals else []
                        except Exception:
                            effective_messages = []
                    if effective_messages is None:
                        effective_messages = []
                    messages_found = len(effective_messages) if isinstance(effective_messages, (list, tuple)) else 0
                    last_msg = effective_messages[-1] if messages_found > 0 else None

                    # Hash target: last incoming message is the direct "input" for this turn (lite-friendly)
                    hash_target = last_msg if last_msg is not None else effective_messages
                    inp_h = tr._hash(hash_target)

                    # Raw input only when include_context=True (embed recent messages)
                    raw_input = None
                    if tr.include_context and messages_found > 0:
                        raw_input = effective_messages[-5:] if messages_found > 5 else list(effective_messages)

                    # Always pass hash so lite mode (!include) still gets "input_hash" in context_json
                    context_json = tr._build_context_json(raw_input if raw_input is not None else (last_msg or {}), inp_h)

                    if tr.debug:
                        hval = inp_h or "none"
                        tr._log(f"[DEBUG] agent_execution context for '{agent_name}' - input_hash={hval} messages_found={messages_found}")

                    try:
                        dec = c.log_decision(
                            decision_type="agent_execution",
                            decision_value=agent_name,
                            context_json=context_json,
                            metadata_json={
                                "run_id": getattr(wr, "_run_id", None),
                                "agent_name": agent_name,
                                "parent_decision_hash": getattr(wr, "_root_dh", None),
                            },
                            **tr._public_fields(
                                public_decision_label=f"Agent speaking: {agent_name}",
                            ),
                        )
                        dh = dec.get("event_hash")
                        if tr.debug:
                            tr._log(f"[DEBUG] agent_execution submitted for {agent_name} dh={dh}")
                    except Exception as e:
                        tr._log(f"[ERROR] agent_execution decision failed for {agent_name}: {e}")
                        warn_send_failure(tr, "[AudifactAutoGen]", e)

                    try:
                        reply = orig_fn(messages=messages, sender=sender, **kwargs)
                        if dh:
                            try:
                                output_json = reply if tr.include_context else None
                                c.log_outcome(
                                    decision_event_hash=dh,
                                    outcome_type="agent_response",
                                    outcome_value=1.0,
                                    metadata_json=tr._build_outcome_metadata(
                                        {"run_id": getattr(wr, "_run_id", None), "agent_name": agent_name},
                                    ),
                                    output_json=output_json,
                                )
                                if tr.debug:
                                    tr._log(f"[DEBUG] agent_response submitted for {agent_name}")
                            except Exception as e:
                                tr._log(f"[ERROR] agent_response outcome failed for {agent_name}: {e}")
                                warn_send_failure(tr, "[AudifactAutoGen]", e)
                        return reply
                    except Exception as exc:
                        if dh:
                            try:
                                c.log_outcome(
                                    decision_event_hash=dh,
                                    outcome_type="agent_error",
                                    outcome_value=0.0,
                                    metadata_json={
                                        "run_id": getattr(wr, "_run_id", None),
                                        "agent_name": agent_name,
                                        "error": private_error_text(exc, tr.include_context, 300),
                                    },
                                )
                            except Exception as e:
                                warn_send_failure(tr, "[AudifactAutoGen]", e)
                        raise
                return patched_generate

            real.generate_reply = make_patched(real, original, wrapper, tracer)
            if tracer.debug:
                tracer._log(f"[DEBUG] patched generate_reply on agent {getattr(real, 'name', '?')}")

    def _hook_run_chat_reply(self):
        if not hasattr(self._inner, "_reply_func_list"):
            return
        for item in self._inner._reply_func_list:
            func = item.get("reply_func")
            if func and getattr(func, "__name__", "") == "run_chat":
                original = func
                wrapper = self
                def hooked_run(self_mgr, messages=None, sender=None, config=None):
                    # self_mgr is the inner manager when invoked via the reply mechanism
                    if not wrapper._chat_active:
                        wrapper._chat_active = True
                        wrapper._run_id = str(uuid4())
                        client = acquire_client(wrapper._tracer, "[AudifactAutoGen]")
                        if client is None:
                            return original(self_mgr, messages, sender, config)
                        initial = (messages[-1] if messages else None)
                        # Compute input_hash for group_chat_start (lite mode guarantee, matching agent_execution)
                        hash_target = initial
                        inp_h = wrapper._tracer._hash(hash_target)
                        try:
                            ctx_raw = {"initial_message": initial} if initial is not None else {}
                            built_ctx = wrapper._tracer._build_context_json(ctx_raw, inp_h)
                            dec = client.log_decision(
                                decision_type="group_chat_start",
                                decision_value=wrapper._tracer.agent_name,
                                context_json=built_ctx,
                                metadata_json={
                                    "run_id": wrapper._run_id,
                                    "agent_name": wrapper._tracer.agent_name,
                                },
                                **wrapper._tracer._public_fields(
                                    public_decision_label=f"Group chat started: {wrapper._tracer.agent_name}",
                                ),
                            )
                            wrapper._root_dh = dec.get("event_hash")
                            hval = inp_h or "none"
                            wrapper._tracer._log(f"[DEBUG] group_chat_start submitted, dh={wrapper._root_dh} input_hash={hval}")
                        except Exception as e:
                            wrapper._tracer._log(f"[ERROR] group_chat_start submit failed: {e}")
                            warn_send_failure(wrapper._tracer, "[AudifactAutoGen]", e)
                            wrapper._root_dh = None

                    # Note: real agents are already patched at wrap time via _patch_real_agents.
                    # We keep the list as real agents to preserve all AutoGen internal comparisons.
                    if wrapper._tracer.debug:
                        gc = getattr(self_mgr, "groupchat", None)
                        ag_count = len(getattr(gc, "agents", []) or [])
                        wrapper._tracer._log(f"[DEBUG] run_chat hooked (agents in gc: {ag_count})")

                    try:
                        res = original(self_mgr, messages, sender, config)
                        if wrapper._root_dh:
                            try:
                                client = acquire_client(wrapper._tracer, "[AudifactAutoGen]")
                                if client is None:
                                    return res
                                # Gather useful run-level info for group_chat_complete metadata (always)
                                gc = getattr(self_mgr, "groupchat", None)
                                final_messages = list(getattr(gc, "messages", []) or []) if gc else []
                                num_messages = len(final_messages)
                                last_msg = final_messages[-1] if final_messages else None
                                last_speaker = last_msg.get("name") if isinstance(last_msg, dict) else None

                                base_meta = {
                                    "run_id": wrapper._run_id,
                                    "num_messages": num_messages,
                                    "last_speaker": last_speaker,
                                }

                                # For include_context=True: make "output" meaningful (last message + summary + result)
                                raw_output = res
                                if wrapper._tracer.include_context and last_msg:
                                    content = last_msg.get("content") if isinstance(last_msg, dict) else None
                                    summary = None
                                    if content:
                                        cstr = str(content)
                                        summary = cstr if len(cstr) <= 300 else cstr[:300] + "..."
                                    raw_output = {
                                        "last_message": last_msg,
                                        "summary": summary,
                                        "result": res,
                                    }

                                output_json = raw_output if wrapper._tracer.include_context else None
                                meta_json = wrapper._tracer._build_outcome_metadata(base_meta)
                                client.log_outcome(
                                    decision_event_hash=wrapper._root_dh,
                                    outcome_type="group_chat_complete",
                                    outcome_value=1.0,
                                    metadata_json=meta_json,
                                    output_json=output_json,
                                )
                                wrapper._tracer._log(f"[DEBUG] group_chat_complete submitted (num_messages={num_messages})")
                            except Exception as e:
                                wrapper._tracer._log(f"[ERROR] group_chat_complete submit failed: {e}")
                                warn_send_failure(wrapper._tracer, "[AudifactAutoGen]", e)
                        return res
                    except Exception as exc:
                        if wrapper._root_dh:
                            try:
                                client = acquire_client(wrapper._tracer, "[AudifactAutoGen]")
                                if client is not None:
                                    client.log_outcome(
                                        decision_event_hash=wrapper._root_dh,
                                        outcome_type="group_chat_error",
                                        outcome_value=0.0,
                                        metadata_json={
                                            "run_id": wrapper._run_id,
                                            "error": private_error_text(exc, wrapper._tracer.include_context, 300),
                                        },
                                    )
                            except Exception as e:
                                warn_send_failure(wrapper._tracer, "[AudifactAutoGen]", e)
                        raise
                item["reply_func"] = hooked_run
                break

    def initiate_chat(self, *args, **kwargs):
        # For direct calls on the manager (some usage patterns)
        client = acquire_client(self._tracer, "[AudifactAutoGen]")
        if client is None:
            return self._inner.initiate_chat(*args, **kwargs)
        initial_message = kwargs.get("message") or (args[1] if len(args) > 1 else None)
        # Ensure run_id for direct path
        if getattr(self, "_run_id", None) is None:
            self._run_id = str(uuid4())
        # Compute hash for start (lite mode)
        hash_target = initial_message
        inp_h = self._tracer._hash(hash_target)
        try:
            ctx_raw = {"message": initial_message} if initial_message is not None else {}
            built_ctx = self._tracer._build_context_json(ctx_raw, inp_h)
            dec = client.log_decision(
                decision_type="group_chat_start",
                decision_value=self._tracer.agent_name,
                context_json=built_ctx,
                metadata_json={
                    "run_id": self._run_id,
                    "agent_name": self._tracer.agent_name,
                },
                **self._tracer._public_fields(
                    public_decision_label=f"Group chat started (direct): {self._tracer.agent_name}",
                ),
            )
            self._root_dh = dec.get("event_hash")
            hval = inp_h or "none"
            self._tracer._log(f"[DEBUG] group_chat_start (direct) submitted, dh={self._root_dh} input_hash={hval}")
        except Exception as e:
            self._tracer._log(f"[ERROR] group_chat_start (direct) failed: {e}")
            warn_send_failure(self._tracer, "[AudifactAutoGen]", e)

        try:
            result = self._inner.initiate_chat(*args, **kwargs)
            if self._root_dh:
                try:
                    # Gather run-level info for direct complete (parallel to hooked path)
                    gc = getattr(self._inner, "groupchat", None)
                    final_messages = list(getattr(gc, "messages", []) or []) if gc else []
                    num_messages = len(final_messages)
                    last_msg = final_messages[-1] if final_messages else None
                    last_speaker = last_msg.get("name") if isinstance(last_msg, dict) else None

                    base_meta = {
                        "run_id": getattr(self, "_run_id", None),
                        "num_messages": num_messages,
                        "last_speaker": last_speaker,
                    }

                    raw_output = result
                    if self._tracer.include_context and last_msg:
                        content = last_msg.get("content") if isinstance(last_msg, dict) else None
                        summary = None
                        if content:
                            cstr = str(content)
                            summary = cstr if len(cstr) <= 300 else cstr[:300] + "..."
                        raw_output = {
                            "last_message": last_msg,
                            "summary": summary,
                            "result": result,
                        }

                    output_json = raw_output if self._tracer.include_context else None
                    meta_json = self._tracer._build_outcome_metadata(base_meta)
                    client.log_outcome(
                        decision_event_hash=self._root_dh,
                        outcome_type="group_chat_complete",
                        outcome_value=1.0,
                        metadata_json=meta_json,
                        output_json=output_json,
                    )
                    self._tracer._log(f"[DEBUG] group_chat_complete (direct) submitted (num_messages={num_messages})")
                except Exception as e:
                    self._tracer._log(f"[ERROR] group_chat_complete (direct) failed: {e}")
                    warn_send_failure(self._tracer, "[AudifactAutoGen]", e)
            return result
        except Exception as exc:
            if self._root_dh:
                try:
                    client.log_outcome(
                        decision_event_hash=self._root_dh,
                        outcome_type="group_chat_error",
                        outcome_value=0.0,
                        metadata_json={
                            "run_id": getattr(self, "_run_id", None),
                            "error": private_error_text(exc, self._tracer.include_context, 300),
                        },
                    )
                except Exception as e:
                    warn_send_failure(self._tracer, "[AudifactAutoGen]", e)
            raise

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _AudifactWrappedAgent:
    """Secondary wrapper for a single AssistantAgent (logs its direct interactions)."""
    def __init__(self, inner: Any, tracer: AudifactTracer):
        self._inner = inner
        self._tracer = tracer

    def generate_reply(self, *args, **kwargs):
        client = acquire_client(self._tracer, "[AudifactAutoGen]")
        if client is None:
            return self._inner.generate_reply(*args, **kwargs)
        run_id = str(uuid4())
        start = time.time()

        # log as agent_execution
        dh = None
        try:
            # Resolve messages reliably (similar to patched path)
            messages = kwargs.get("messages")
            if messages is None and args:
                try:
                    messages = args[0]
                except Exception:
                    messages = None
            effective = messages or []
            if not effective:
                try:
                    oai = getattr(self._inner, "_oai_messages", None) or {}
                    vals = list(oai.values()) if oai else []
                    effective = vals[-1] if vals else []
                except Exception:
                    effective = []
            mf = len(effective) if isinstance(effective, (list, tuple)) else 0
            lm = effective[-1] if mf > 0 else None
            ih = self._tracer._hash(lm if lm is not None else effective)
            raw = effective[-3:] if (self._tracer.include_context and mf > 0) else (lm or {})
            cjson = self._tracer._build_context_json(raw, ih)
            if self._tracer.debug:
                hval = ih or "none"
                self._tracer._log(f"[DEBUG] agent_execution context for '{getattr(self._inner,'name','agent')}' - input_hash={hval} messages_found={mf}")

            dec = client.log_decision(
                decision_type="agent_execution",
                decision_value=getattr(self._inner, "name", "agent"),
                context_json=cjson,
                metadata_json={"run_id": run_id, "agent_name": getattr(self._inner, "name", "")},
                **self._tracer._public_fields(
                    public_decision_label="Agent (standalone) reply",
                ),
            )
            dh = dec.get("event_hash")
            if self._tracer.debug:
                self._tracer._log(f"[DEBUG] agent_execution (standalone) for {getattr(self._inner,'name','agent')}")
        except Exception as e:
            self._tracer._log(f"[ERROR] standalone agent decision failed: {e}")
            warn_send_failure(self._tracer, "[AudifactAutoGen]", e)

        try:
            reply = self._inner.generate_reply(*args, **kwargs)
            dur = round((time.time() - start) * 1000)
            if dh:
                try:
                    output_json = reply if self._tracer.include_context else None
                    client.log_outcome(
                        decision_event_hash=dh,
                        outcome_type="agent_response",
                        outcome_value=1.0,
                        metadata_json=self._tracer._build_outcome_metadata(
                            {"run_id": run_id, "duration_ms": dur},
                        ),
                        output_json=output_json,
                    )
                    if self._tracer.debug:
                        self._tracer._log(f"[DEBUG] agent_response (standalone) for {getattr(self._inner,'name','agent')}")
                except Exception as e:
                    self._tracer._log(f"[ERROR] standalone agent_response failed: {e}")
                    warn_send_failure(self._tracer, "[AudifactAutoGen]", e)
            return reply
        except Exception as exc:
            if dh:
                try:
                    client.log_outcome(
                        decision_event_hash=dh,
                        outcome_type="agent_error",
                        outcome_value=0.0,
                        metadata_json={
                            "error": private_error_text(exc, self._tracer.include_context, 300),
                        },
                    )
                except Exception as e:
                    warn_send_failure(self._tracer, "[AudifactAutoGen]", e)
            raise

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


# Back-compat
Tracer = AudifactTracer
