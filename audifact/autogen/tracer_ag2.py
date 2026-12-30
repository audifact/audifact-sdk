"""
AudifactTracerAG2 for modern AutoGen / AG2 (0.7+ / 0.13+ style with autogen-agentchat).

This is the *modern* / AG2 tracer. It is maintained separately from the stable
older tracer (sdk/audifact/autogen/tracer.py) which targets classic pyautogen 0.5.x
GroupChat / GroupChatManager style.

Key differences from the stable/older version:
- Uses async autogen-agentchat APIs (AssistantAgent, RoundRobinGroupChat, Console, etc.)
- Modern structured output: AssistantAgent(..., output_content_type=YourPydanticModel)
- Responses/messages may contain StructuredMessage or Pydantic model instances in .content
- Captures reasoning/thought (often in full message or explicit 'reasoning' field) + structured output_json
- Team-based execution (run / run_stream) instead of initiate_chat on manager
- Per-agent turns logged as agent_execution + agent_response; team completion as group_chat_complete
- Designed so the final structured output can directly serve as the "outcome" for Rektaudit-style
  decision + outcome event pairs.
- include_context=True stores rich data in context_json / output_json (same contract as other tracers)
- Graceful, non-breaking, debug mode.

Usage (see example):
    from autogen_agentchat.agents import AssistantAgent
    from autogen_ext.models.openai import OpenAIChatCompletionClient
    from pydantic import BaseModel
    from audifact.autogen.tracer_ag2 import AudifactTracerAG2

    class FinalAnswer(BaseModel):
        answer: str
        confidence: float

    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")
    assistant = AssistantAgent(
        name="analyst",
        model_client=model_client,
        output_content_type=FinalAnswer,   # <-- modern structured output
        system_message="Think step by step. Then output the structured answer.",
    )

    tracer = AudifactTracerAG2(api_key="af_YOUR_API_KEY_HERE", agent_name="ag2-modern-team", include_context=True)
    traced = tracer.wrap(assistant)

    # then use in team...
    team = RoundRobinGroupChat([traced, ...])
    await Console(team.run_stream(task=...))
"""

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Type, Union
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

# --- Reused key management (same as other tracers for consistency) ---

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

def _load_or_create_signing_key(agent_name: str = "autogen-ag2") -> tuple[dict, bool, Path]:
    path = _resolve_keys_file()
    data = {}
    if path.exists():
        with open(path, "r") as f:
            data = json.load(f) or {}
    if isinstance(data, dict) and "private_key" in data and "agents" not in data:
        data = {"agents": {"autogen-ag2": data}}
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


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert objects (Pydantic models incl. StructuredMessage/TextMessage,
    lists, dicts, etc.) into JSON-serializable Python structures.

    This ensures context_json / output_json / metadata etc. can be safely passed
    to AudifactClient.submit_* which performs strict json.dumps (no default handler).
    TextMessage / StructuredMessage (which are Pydantic BaseModels) are turned into
    their .model_dump() dicts so the publish path succeeds.
    """
    if obj is None:
        return None
    # Pydantic v2 BaseModel (catches StructuredMessage, TextMessage, Response, TaskResult, inner contents, etc.)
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
        # Test if already jsonable
        json.dumps(obj)
        return obj
    except Exception:
        return str(obj)


def _extract_clean_content(msg: Any) -> Any:
    """Extract user-facing content from autogen chat messages (TextMessage, StructuredMessage, etc.)
    so that context_json on decisions is readable instead of full internal wrappers with ids,
    timestamps, type=StructuredMessage[...], etc.
    """
    if msg is None:
        return None
    try:
        src = getattr(msg, "source", None)
        cont = getattr(msg, "content", None)
        if isinstance(cont, BaseModel):
            cont = cont.model_dump(mode="json")
        elif hasattr(cont, "model_dump") and callable(getattr(cont, "model_dump")):
            try:
                cont = cont.model_dump(mode="json")
            except Exception:
                cont = cont.model_dump()
        if src is not None:
            return {"source": src, "content": cont}
        return cont
    except Exception:
        return str(msg)[:300]


def _make_outcome_public_decision(output: Any, name: str) -> str:
    """Short public summary for outcome events, including answer or key_points excerpt."""
    if not output:
        return f"AG2 {name} response"
    if isinstance(output, dict):
        answer = output.get("answer") or output.get("content") or ""
        if isinstance(answer, (dict, list)):
            answer = str(answer)[:80]
        else:
            answer = str(answer)[:120].replace("\n", " ").strip()
        kps = output.get("key_points") or output.get("points") or []
        if kps and isinstance(kps, (list, tuple)):
            kp_str = "; ".join(str(k)[:50] for k in kps[:2])
            return f"{name}: {answer} | {kp_str}"
        if answer:
            return f"{name}: {answer}"
        return f"{name}: {str(output)[:80]}"
    return f"{name}: {str(output)[:100]}"


def _make_decision_public_decision(cleaned_input: Any, name: str) -> str:
    """Short public summary for decision (agent_execution) based on input/task."""
    if not cleaned_input:
        return f"AG2 {name} speaking"
    items = cleaned_input if isinstance(cleaned_input, (list, tuple)) else [cleaned_input]
    excerpts = []
    for it in items[:2]:
        if isinstance(it, dict):
            c = it.get("content") or it
            if isinstance(c, dict):
                c = c.get("answer") or c.get("content") or str(c)[:60]
            excerpts.append(str(c)[:80].replace("\n", " "))
        else:
            excerpts.append(str(it)[:80].replace("\n", " "))
    ex = " | ".join(excerpts).strip()
    return f"AG2 {name} on: {ex}" if ex else f"AG2 {name} speaking"


# --- Tracer implementation ---

class AudifactTracerAG2:
    """
    Tracer for modern AutoGen/AG2 (autogen-agentchat 0.7+ style).

    Wrap individual AssistantAgent (recommended for structured output) or teams.
    """

    def __new__(cls, target=None, client=None, **kwargs):
        if target is not None and client is None:
            # heuristic for modern autogen objects
            mod = str(type(target))
            if "AssistantAgent" in mod or "UserProxyAgent" in mod or "RoundRobinGroupChat" in mod or "GroupChat" in mod:
                inst = super().__new__(cls)
                inst.__init__(client=None, **kwargs)
                return inst.wrap(target)
        return super().__new__(cls)

    def __init__(
        self,
        client: Optional[AudifactClient] = None,
        api_key: Optional[str] = None,
        debug: bool = False,
        agent_name: str = "autogen-ag2",
        include_context: bool = False,
        include_public_labels: bool | None = None,
        include_public_context: bool | None = None,
        **client_kwargs: Any,
    ):
        self.debug = debug
        self.agent_name = agent_name or "autogen-ag2"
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
        """Same resilient client setup as the stable tracer."""
        api_key = (
            self._client_kwargs.get("api_key")
            if self._client_kwargs
            else None
        ) or os.getenv("AUDIFACT_API_KEY") or os.getenv("API_KEY")

        if not api_key:
            raise RuntimeError(
                "AudifactTracerAG2 requires an API key.\n"
                "Usage: AudifactTracerAG2(api_key='af_YOUR_API_KEY_HERE')"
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
                    f"\n🎉 Welcome to Audifact AG2 (modern AutoGen) tracing!\n\n"
                    f"API key accepted. Keys saved to: {keys_path}\n"
                    f"Agent '{self.agent_name}' registered.\n"
                    f"Modern structured-output runs will now emit auditable events.\n",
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
                raise RuntimeError("AudifactTracerAG2 requires an API key.")
        return self.client

    def _maybe_build_client(self, **kwargs) -> Optional[AudifactClient]:
        # abbreviated resilient path (same logic as stable tracer)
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
        log_tracer(self, "[AudifactAG2]", msg, debug=self.debug)

    def _safe(self, fn: Callable, *args: Any, **kwargs: Any) -> None:
        try:
            fn(*args, **kwargs)
        except Exception as e:
            self._log(f"non-fatal: {e}")

    def _hash(self, obj: Any) -> Optional[str]:
        return _hash(obj)

    def _build_context_json(self, raw_input: Any, inp_hash: Optional[str] = None) -> dict:
        if self.include_context and raw_input is not None:
            safe = _to_jsonable(raw_input)
            return {"input": safe, "input_hash": inp_hash} if inp_hash else {"input": safe}
        return {"input_hash": inp_hash} if inp_hash else {}

    def _build_outcome_metadata(self, base: dict) -> dict:
        return dict(base) if base else {}

    def _public_fields(self, **fields: Any) -> dict:
        return tracer_public_fields(self, **fields)

    def wrap(self, target: Any) -> Any:
        """Wrap a modern AssistantAgent or a team containing them."""
        if target is None:
            return target

        # Import here so the module can be imported without modern autogen installed
        try:
            from autogen_agentchat.agents import AssistantAgent as ModernAssistantAgent
            from autogen_agentchat.teams import BaseGroupChat as ModernTeam
        except ImportError:
            self._log("Modern autogen_agentchat not installed. Returning target unchanged.")
            return target

        if isinstance(target, ModernAssistantAgent):
            wrapped = _AudifactWrappedModernAgent(target, self)
            # Make our wrapper pass the isinstance(agent, ChatAgent) check used by
            # BaseGroupChat to auto-register produced message types (incl. StructuredMessage[Model]).
            # This + our produced_message_types override ensures the concrete
            # StructuredMessage[...] needed by ChatAgentContainer is registered automatically
            # (the recommended pattern for autogen-agentchat 0.7.5; uses custom_message_types or produced auto-registration, no register_message_type from autogen_core).
            try:
                from autogen_agentchat.base import ChatAgent
                ChatAgent.register(_AudifactWrappedModernAgent)
            except Exception:
                pass
            return wrapped

        # If it's a team, wrap its participant agents in place (non-destructive where possible)
        if isinstance(target, ModernTeam):
            participants = getattr(target, "participants", None) or getattr(target, "_participants", [])
            for i, agent in enumerate(list(participants)):
                if isinstance(agent, ModernAssistantAgent):
                    wrapped = _AudifactWrappedModernAgent(agent, self)
                    # Best effort: replace in the list the team holds
                    try:
                        if hasattr(target, "participants") and isinstance(target.participants, list):
                            target.participants[i] = wrapped
                        elif hasattr(target, "_participants") and isinstance(target._participants, list):
                            target._participants[i] = wrapped
                    except Exception:
                        pass
            return target

        self._log("Target does not look like a modern AssistantAgent or team; returning unchanged")
        return target

    def __call__(self, target: Any) -> Any:
        return self.wrap(target)


class _AudifactWrappedModernAgent:
    """Wrapper for modern AssistantAgent that logs decisions/outcomes.

    Captures:
      - agent_execution (before model call)
      - agent_response with output_json = structured dict when present
      - reasoning/thought when available in message or metadata
    """

    def __init__(self, inner: Any, tracer: AudifactTracerAG2):
        self._inner = inner
        self._tracer = tracer
        self._name = getattr(inner, "name", "agent")

    @property
    def produced_message_types(self) -> Sequence[type]:
        """Return the message types including the specific StructuredMessage[output_content_type]
        (not just bare StructuredMessage). This allows BaseGroupChat.__init__ to
        auto-register the exact type required to avoid "Message type ... is not registered"
        inside ChatAgentContainer for agents using output_content_type.
        """
        try:
            from autogen_agentchat.messages import StructuredMessage
            inner_types = getattr(self._inner, "produced_message_types", None) or []
            if not isinstance(inner_types, (list, tuple)):
                try:
                    inner_types = list(inner_types)
                except Exception:
                    inner_types = []
            out_type = getattr(self._inner, "output_content_type", None)
            if out_type is None:
                out_type = getattr(self._inner, "_output_content_type", None)
            if out_type:
                specific = StructuredMessage[out_type]
                # Drop bare StructuredMessage; include the concrete one so it gets registered
                result = [t for t in inner_types if getattr(t, "__name__", None) != "StructuredMessage"]
                if specific not in result:
                    result.append(specific)
                return result
            return inner_types
        except Exception:
            return getattr(self._inner, "produced_message_types", []) or []

    async def on_messages(
        self, messages: Sequence[Any], cancellation_token: Any = None
    ) -> Any:
        """Delegate + tracing. on_messages is thin wrapper over stream in the lib."""
        from autogen_agentchat.base import Response as ChatAgentResponse
        async for item in self.on_messages_stream(messages, cancellation_token):
            if isinstance(item, ChatAgentResponse):
                return item
        raise RuntimeError("Agent stream did not yield a final Response")

    async def on_messages_stream(
        self, messages: Sequence[Any], cancellation_token: Any = None
    ) -> Any:
        """Stream wrapper that performs Audifact tracing around the real agent turn.
        This is the method called by ChatAgentContainer inside RoundRobinGroupChat etc.
        We yield every item (events, chat messages, and the final Response) unchanged.
        """
        client = acquire_client(self._tracer, "[AudifactAG2]")
        if client is None:
            async for item in self._inner.on_messages_stream(messages, cancellation_token):
                yield item
            return

        from autogen_agentchat.base import Response as ChatAgentResponse

        run_id = str(uuid4())
        start = time.time()

        # Extract context from incoming messages (last few for reasoning trace)
        preview_input = None
        try:
            effective = list(messages) if messages else []
            mf = len(effective)
            last = effective[-1] if mf else None
            inp_h = self._tracer._hash(last if last is not None else effective)
            preview_input = [_extract_clean_content(m) for m in effective[-3:]] if mf > 0 else None
            raw_input = preview_input if self._tracer.include_context else None
            cjson = self._tracer._build_context_json(raw_input, inp_h)
        except Exception:
            cjson = {}
            inp_h = None

        dh = None
        try:
            pub_dec = _make_decision_public_decision(preview_input, self._name)
            dec = client.log_decision(
                decision_type="agent_execution",
                decision_value=self._name,
                context_json=cjson,
                metadata_json=_to_jsonable({
                    "run_id": run_id,
                    "agent_name": self._name,
                }),
                **self._tracer._public_fields(public_decision_label=pub_dec),
            )
            dh = dec.get("event_hash")
            if self._tracer.debug:
                self._tracer._log(f"[AG2] agent_execution for {self._name} dh={dh}")
        except Exception as e:
            self._tracer._log(f"[ERROR] agent_execution decision failed: {e}")
            warn_send_failure(self._tracer, "[AudifactAG2]", e)

        final_response = None
        thought_contents: list[str] = []
        ThoughtEvent = None
        try:
            from autogen_agentchat.messages import ThoughtEvent
        except Exception:
            ThoughtEvent = None
        try:
            # Delegate to the real agent's stream (this yields Base* + final Response)
            agen = self._inner.on_messages_stream(messages, cancellation_token)
            async for item in agen:
                if isinstance(item, ChatAgentResponse):
                    final_response = item
                else:
                    # Capture thoughts/reasoning yielded during agent turn (before final Response)
                    is_thought = False
                    if ThoughtEvent is not None and isinstance(item, ThoughtEvent):
                        is_thought = True
                    elif "Thought" in getattr(getattr(item, "__class__", None), "__name__", ""):
                        is_thought = True
                    if is_thought:
                        tc = getattr(item, "content", None) or getattr(item, "text", None) or str(item)
                        if tc:
                            thought_contents.append(str(tc)[:500])
                yield item

            dur = round((time.time() - start) * 1000)

            # Extract structured output + reasoning from the final Response.chat_message
            output_json = None
            reasoning = None
            last_msg = getattr(final_response, "chat_message", None) if final_response is not None else None

            if last_msg is None and final_response is not None:
                # Fallbacks
                last_msg = final_response

            # Try to extract structured content (same logic as before, adapted to .chat_message shape)
            content = getattr(last_msg, "content", None) if last_msg is not None else None

            # Handle common modern shapes
            if content is not None:
                if isinstance(content, BaseModel):
                    output_json = content.model_dump()
                    if hasattr(content, "reasoning"):
                        reasoning = getattr(content, "reasoning")
                elif isinstance(content, dict):
                    output_json = content
                    reasoning = content.get("reasoning") or content.get("thought") or content.get("explanation")
                elif hasattr(content, "model_dump"):
                    output_json = content.model_dump()
                else:
                    # plain text or StructuredMessage content
                    if hasattr(content, "content"):  # possible StructuredMessage
                        inner_c = getattr(content, "content")
                        if isinstance(inner_c, BaseModel):
                            output_json = inner_c.model_dump()
                        else:
                            output_json = {"content": inner_c}
                    else:
                        output_json = {"content": content}

            # If we have a separate thought field on the message
            if reasoning is None and last_msg is not None:
                for attr in ("thought", "reasoning", "content", "metadata"):
                    val = getattr(last_msg, attr, None)
                    if isinstance(val, dict):
                        reasoning = val.get("reasoning") or val.get("thought")
                        if reasoning:
                            break
                    elif isinstance(val, str) and len(val) > 20:
                        if output_json is None:
                            reasoning = val

            # Incorporate any captured ThoughtEvents
            if not reasoning and thought_contents:
                reasoning = "\n".join(thought_contents)
            elif thought_contents and reasoning:
                reasoning = f"{reasoning}\n{'\n'.join(thought_contents)}"

            # Ensure reasoning is included in output_json when we have it (for high-signal audit)
            if reasoning and output_json is not None:
                if isinstance(output_json, dict):
                    if "reasoning" not in output_json:
                        output_json = {**output_json, "reasoning": reasoning}
                else:
                    output_json = {"content": output_json, "reasoning": reasoning}

            output_json = _to_jsonable(output_json) if output_json is not None else None
            reasoning = _to_jsonable(reasoning) if reasoning is not None else None

            # Submit outcome
            if dh:
                try:
                    pub_out = _make_outcome_public_decision(output_json, self._name)
                    out_json = _to_jsonable(output_json) if (self._tracer.include_context and output_json is not None) else None
                    meta = self._tracer._build_outcome_metadata(
                        {
                            "run_id": run_id,
                            "agent_name": self._name,
                            "duration_ms": dur,
                            "reasoning": reasoning if self._tracer.include_context else None,
                        }
                    )
                    meta = _to_jsonable(meta)
                    client.log_outcome(
                        decision_event_hash=dh,
                        outcome_type="agent_response",
                        outcome_value=1.0,
                        metadata_json=meta,
                        output_json=out_json,
                        **self._tracer._public_fields(public_outcome_label=pub_out),
                    )
                    if self._tracer.debug:
                        self._tracer._log(f"[AG2] agent_response for {self._name} (structured={bool(output_json)})")
                except Exception as e:
                    self._tracer._log(f"[ERROR] agent_response outcome failed: {e}")
                    warn_send_failure(self._tracer, "[AudifactAG2]", e)

            # The stream already yielded the final Response; nothing more to return.
        except Exception as exc:
            if dh:
                try:
                    err_meta = _to_jsonable({
                        "run_id": run_id,
                        "agent_name": self._name,
                        "error": private_error_text(exc, self._tracer.include_context, 300),
                    })
                    client.log_outcome(
                        decision_event_hash=dh,
                        outcome_type="agent_error",
                        outcome_value=0.0,
                        metadata_json=err_meta,
                    )
                except Exception as e:
                    warn_send_failure(self._tracer, "[AudifactAG2]", e)
            raise

    # Also provide run_stream override so that direct `traced_agent.run_stream(task=...)`
    # (outside a team) also traces. Inside teams the container calls on_messages_stream directly.
    async def run_stream(
        self,
        *,
        task: Any = None,
        cancellation_token: Any = None,
        output_task_messages: bool = True,
    ) -> Any:
        """Wrapper for direct run_stream so tracing applies even without a team."""
        # Do the pre-decision using the raw task for context (best effort)
        client = acquire_client(self._tracer, "[AudifactAG2]")
        if client is None:
            async for item in self._inner.run_stream(
                task=task,
                cancellation_token=cancellation_token,
                output_task_messages=output_task_messages,
            ):
                yield item
            return
        run_id = str(uuid4())
        start = time.time()
        preview_task = None
        try:
            inp_h = self._tracer._hash(task)
            if isinstance(task, (list, tuple)):
                preview_task = [_extract_clean_content(m) for m in task[-3:]]
            else:
                preview_task = task
            raw_task = preview_task if self._tracer.include_context else None
            cjson = self._tracer._build_context_json(raw_task, inp_h)
        except Exception:
            cjson = {}
            inp_h = None
        dh = None
        try:
            pub_dec = _make_decision_public_decision(preview_task, self._name)
            dec = client.log_decision(
                decision_type="agent_execution",
                decision_value=self._name,
                context_json=cjson,
                metadata_json=_to_jsonable({"run_id": run_id, "agent_name": self._name}),
                **self._tracer._public_fields(public_decision_label=pub_dec),
            )
            dh = dec.get("event_hash")
        except Exception as e:
            self._tracer._log(f"[ERROR] agent_execution decision failed: {e}")
            warn_send_failure(self._tracer, "[AudifactAG2]", e)

        final_tr = None
        try:
            agen = self._inner.run_stream(
                task=task, cancellation_token=cancellation_token, output_task_messages=output_task_messages
            )
            async for item in agen:
                if hasattr(item, "messages") and not hasattr(item, "chat_message"):
                    final_tr = item  # TaskResult
                yield item

            dur = round((time.time() - start) * 1000)

            # Extract from TaskResult.messages (last chat message)
            output_json = None
            reasoning = None
            if final_tr is not None:
                msgs = getattr(final_tr, "messages", None) or []
                # Find last chat-like
                for m in reversed(list(msgs)):
                    if hasattr(m, "content"):
                        last_msg = m
                        break
                else:
                    last_msg = None
                if last_msg:
                    content = getattr(last_msg, "content", None)
                    if isinstance(content, BaseModel):
                        output_json = content.model_dump()
                        if hasattr(content, "reasoning"):
                            reasoning = getattr(content, "reasoning")
                    elif isinstance(content, dict):
                        output_json = content
                        reasoning = content.get("reasoning") or content.get("thought")
                    elif hasattr(content, "content"):
                        inner_c = getattr(content, "content")
                        if isinstance(inner_c, BaseModel):
                            output_json = inner_c.model_dump()
                    elif isinstance(content, (str, int, float, bool)):
                        output_json = {"content": content}

            if reasoning and output_json is not None:
                if isinstance(output_json, dict):
                    if "reasoning" not in output_json:
                        output_json = {**output_json, "reasoning": reasoning}
                else:
                    output_json = {"content": output_json, "reasoning": reasoning}

            if dh:
                try:
                    pub_out = _make_outcome_public_decision(output_json, self._name)
                    out_json = _to_jsonable(output_json) if (self._tracer.include_context and output_json is not None) else None
                    meta = _to_jsonable(self._tracer._build_outcome_metadata(
                        {
                            "run_id": run_id,
                            "agent_name": self._name,
                            "duration_ms": dur,
                            "reasoning": reasoning if self._tracer.include_context else None,
                        }
                    ))
                    client.log_outcome(
                        decision_event_hash=dh,
                        outcome_type="agent_response",
                        outcome_value=1.0,
                        metadata_json=meta,
                        output_json=out_json,
                        **self._tracer._public_fields(public_outcome_label=pub_out),
                    )
                except Exception as e:
                    self._tracer._log(f"[ERROR] agent_response outcome failed: {e}")
                    warn_send_failure(self._tracer, "[AudifactAG2]", e)
        except Exception as exc:
            if dh:
                try:
                    err_meta = _to_jsonable({
                        "run_id": run_id,
                        "agent_name": self._name,
                        "error": private_error_text(exc, self._tracer.include_context, 300),
                    })
                    client.log_outcome(
                        decision_event_hash=dh,
                        outcome_type="agent_error",
                        outcome_value=0.0,
                        metadata_json=err_meta,
                    )
                except Exception as e:
                    warn_send_failure(self._tracer, "[AudifactAG2]", e)
            raise

    # Delegate everything else (important for drop-in replacement)
    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


# Convenience alias
AudifactTracer = AudifactTracerAG2
