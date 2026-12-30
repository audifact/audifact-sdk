"""
AudifactLangChainTracer for LangChain Core (0.3+ / LCEL).

Modeled after the modern AG2 and LlamaIndex tracers for consistency.

Traces:
- LCEL chains / Runnables (decision_type="chain_execution", outcome="chain_response")
- Agents with tools (decision_type="agent_execution", outcome="agent_response")
- Retrievers (decision_type="retrieval", outcome="retrieved")
- Structured Pydantic outputs, tool calls, intermediate_steps, retrieved documents

Key features:
- wrap() for Runnable chains, AgentExecutor-like agents, Retrievers, legacy .run()/.invoke()
- include_context=True captures inputs, documents, tool outputs in private context_json / output_json
- Nothing is public unless you opt in. include_public_labels publishes decision and
  outcome labels, values, and types. include_public_context publishes
  public_context_json and public_output_json. include_context never publishes.
- Graceful: never breaks user code; langchain-core imported lazily in wrap()
"""
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from uuid import uuid4

from pydantic import BaseModel

from audifact.client import (
    AudifactClient,
    acquire_client,
    log_tracer,
    open_tracer_client,
    private_error_text,
    resolve_base_url,
    resolve_public_flags,
    tracer_public_fields,
    warn_send_failure,
)

# --- Shared helpers (consistent with LlamaIndex / AG2 tracers) ---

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


def _load_or_create_signing_key(agent_name: str = "langchain") -> tuple[dict, bool, Path]:
    path = _resolve_keys_file()
    data = {}
    if path.exists():
        with open(path, "r") as f:
            data = json.load(f) or {}
    if isinstance(data, dict) and "private_key" in data and "agents" not in data:
        data = {"agents": {"langchain": data}}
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
    if obj is None:
        return None
    if isinstance(obj, BaseModel):
        try:
            return obj.model_dump(mode="json")
        except Exception:
            try:
                return obj.model_dump()
            except Exception:
                return str(obj)
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if hasattr(obj, "model_dump") and callable(getattr(obj, "model_dump")):
        try:
            return obj.model_dump(mode="json")
        except Exception:
            try:
                return obj.model_dump()
            except Exception:
                return str(obj)
    if hasattr(obj, "dict") and callable(getattr(obj, "dict")):
        try:
            return obj.dict()
        except Exception:
            return str(obj)
    # LangChain messages / documents
    if hasattr(obj, "content") and not isinstance(obj, dict):
        try:
            d: dict = {"content": getattr(obj, "content", None)}
            if getattr(obj, "type", None):
                d["type"] = obj.type
            if getattr(obj, "tool_calls", None):
                d["tool_calls"] = _to_jsonable(obj.tool_calls)
            if getattr(obj, "additional_kwargs", None):
                d["additional_kwargs"] = _to_jsonable(obj.additional_kwargs)
            return d
        except Exception:
            pass
    if hasattr(obj, "page_content"):
        try:
            return {
                "page_content": getattr(obj, "page_content", None),
                "metadata": _to_jsonable(getattr(obj, "metadata", None)),
            }
        except Exception:
            pass
    try:
        json.dumps(obj)
        return obj
    except Exception:
        return str(obj)


def _stable_json(obj: Any) -> str:
    safe = _to_jsonable(obj)
    return json.dumps(safe, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _hash(obj: Any, length: int = 16) -> Optional[str]:
    if obj is None:
        return None
    try:
        return hashlib.sha256(_stable_json(obj).encode("utf-8")).hexdigest()[:length]
    except Exception:
        return "unhashable"


def _normalize_input(inp: Any) -> Any:
    """Normalize chain/agent input for hashing and context."""
    if isinstance(inp, (str, int, float, bool, dict, list)):
        return inp
    if isinstance(inp, BaseModel):
        return inp.model_dump()
    if hasattr(inp, "content"):
        return {"content": inp.content, "type": getattr(inp, "type", None)}
    return str(inp)[:500]


def _input_preview(inp: Any, max_len: int = 100) -> str:
    norm = _normalize_input(inp)
    if isinstance(norm, str):
        return norm[:max_len].replace("\n", " ").strip()
    if isinstance(norm, dict):
        for key in ("input", "query", "question", "messages", "content"):
            if key in norm:
                val = norm[key]
                if isinstance(val, list) and val:
                    val = val[-1] if isinstance(val[-1], str) else _to_jsonable(val[-1])
                return str(val)[:max_len].replace("\n", " ").strip()
        return str(norm)[:max_len]
    return str(norm)[:max_len]


_PUBLIC_LABEL_MAX = 90
_OUTCOME_LABELS = {
    "chain_response": "Chain result",
    "agent_response": "Agent result",
    "retrieved": "Retrieval result",
    "error": "Chain error",
    "agent_error": "Agent error",
}


def _short_summary(text: Any, max_len: int) -> str:
    """Collapse whitespace and trim to max_len (word-aware when possible)."""
    if text is None:
        return ""
    s = str(text).replace("\n", " ").strip()
    if not s:
        return ""
    if len(s) <= max_len:
        return s
    cut = s[:max_len].rsplit(" ", 1)[0]
    if len(cut) < int(max_len * 0.55):
        cut = s[:max_len]
    return cut.rstrip(".,;:- ") + "…"


def _extract_primary_output_text(output: dict) -> Optional[str]:
    """Pick the best human-readable final text from a normalized output dict."""
    for key in ("answer", "response", "output", "content", "text"):
        val = output.get(key)
        if val is None or val == "":
            continue
        if isinstance(val, (dict, list)):
            continue
        return str(val)
    return None


def _make_decision_public_label(
    *,
    name: str,
    kind: str,
    inp: Any,
) -> str:
    """
    Decision-shaped public label (not a raw user question).

    Examples:
      Chain run · contract-summary-chain
      Agent run · research-agent · RAG growth
    """
    if kind == "agent":
        head = f"Agent run · {name}"
    elif kind == "retriever":
        head = f"Retrieve · {name}"
    else:
        head = f"Chain run · {name}"
    preview = _short_summary(_input_preview(inp, 80), 40)
    if preview:
        return _short_summary(f"{head} · {preview}", _PUBLIC_LABEL_MAX)
    return _short_summary(head, _PUBLIC_LABEL_MAX)


def _structural_decision_label(name: str, kind: str) -> str:
    """Decision label with no input text."""
    if kind == "agent":
        head = f"Agent run · {name}"
    elif kind == "retriever":
        head = f"Retrieve · {name}"
    else:
        head = f"Chain run · {name}"
    return _short_summary(head, _PUBLIC_LABEL_MAX)


def _make_outcome_public_label(output: Any, outcome_type: str = "chain_response") -> str:
    label = _OUTCOME_LABELS.get(outcome_type, "Result")
    budget = _PUBLIC_LABEL_MAX - len(label) - 2  # ": "

    if not output:
        return label

    if isinstance(output, str):
        summary = _short_summary(output, budget)
        return f"{label}: {summary}" if summary else label

    if isinstance(output, dict):
        text = _extract_primary_output_text(output)
        if text:
            summary = _short_summary(text, budget)
            return f"{label}: {summary}" if summary else label

        if output.get("tool_calls"):
            n = len(output["tool_calls"])
            tools = [
                t.get("tool_name")
                for t in output["tool_calls"]
                if isinstance(t, dict) and t.get("tool_name")
            ][:3]
            detail = ", ".join(tools) if tools else f"{n} tool step(s)"
            return _short_summary(f"{label}: {detail}", _PUBLIC_LABEL_MAX)

        docs = output.get("documents") or output.get("retrieved_documents")
        if docs:
            n = len(docs)
            return f"{label}: {n} document(s)"[:_PUBLIC_LABEL_MAX]

        if output.get("num_documents") is not None:
            n = output["num_documents"]
            return f"{label}: {n} document(s)"[:_PUBLIC_LABEL_MAX]

    return label


def _public_context_json(
    *,
    name: str,
    kind: str,
    decision_type: str,
    inp: Any,
    run_id: str,
) -> dict:
    """Preview context. Attached only when include_public_context is on."""
    preview = _short_summary(_input_preview(inp, 200), 200)
    data: dict = {
        "framework": "langchain",
        "kind": kind,
        "target": name,
        "decision_type": decision_type,
        "run_id": run_id[:8],
    }
    if preview:
        data["input_preview"] = preview
    return data


def _public_output_json(output: dict, outcome_type: str) -> dict:
    """Preview output. Attached only when include_public_context is on."""
    data: dict = {
        "framework": "langchain",
        "outcome_type": outcome_type,
    }
    if not output:
        return data

    text = _extract_primary_output_text(output)
    if text:
        data["result_preview"] = _short_summary(text, 240)

    if output.get("confidence") is not None:
        try:
            data["confidence"] = float(output["confidence"])
        except (TypeError, ValueError):
            pass

    sources = output.get("sources")
    if isinstance(sources, list) and sources:
        data["sources"] = [_short_summary(s, 80) for s in sources[:5]]

    tool_calls = output.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        data["tool_steps"] = len(tool_calls)
        names = [
            t.get("tool_name")
            for t in tool_calls
            if isinstance(t, dict) and t.get("tool_name")
        ]
        if names:
            data["tools"] = names[:8]

    docs = output.get("documents") or output.get("retrieved_documents")
    if isinstance(docs, list) and docs:
        data["documents"] = len(docs)
    elif output.get("num_documents") is not None:
        data["documents"] = output["num_documents"]

    return data


def _extract_intermediate_steps(steps: Any) -> List[dict]:
    """Convert LangChain AgentExecutor intermediate_steps to tool_calls list."""
    out: List[dict] = []
    for step in steps or []:
        try:
            if isinstance(step, (list, tuple)) and len(step) >= 2:
                action, observation = step[0], step[1]
                tc = {
                    "tool_name": getattr(action, "tool", None),
                    "tool_input": _to_jsonable(getattr(action, "tool_input", None)),
                    "log": getattr(action, "log", None),
                    "observation": _to_jsonable(observation) if observation is not None else None,
                }
                if tc.get("tool_name") or tc.get("observation"):
                    out.append({k: v for k, v in tc.items() if v is not None})
            else:
                out.append(_to_jsonable(step))
        except Exception:
            out.append({"raw": str(step)[:200]})
    return out


def _extract_documents(docs: Any, include_content: bool, max_len: int = 300) -> List[dict]:
    result: List[dict] = []
    for doc in docs or []:
        try:
            entry: dict = {}
            if hasattr(doc, "metadata"):
                entry["metadata"] = _to_jsonable(doc.metadata)
            if include_content:
                content = getattr(doc, "page_content", None) or str(doc)
                entry["page_content"] = str(content)[:max_len]
            elif hasattr(doc, "page_content"):
                entry["page_content_hash"] = _hash(getattr(doc, "page_content", ""))
            result.append(entry)
        except Exception:
            result.append({"raw": str(doc)[:120]})
    return result


def _extract_output(result: Any, include_context: bool) -> dict:
    """Normalize chain/agent output into a dict for output_json / public_decision."""
    if result is None:
        return {}

    if isinstance(result, BaseModel):
        return result.model_dump()

    if isinstance(result, dict):
        raw = dict(result)
        output: dict = {}

        if "intermediate_steps" in raw:
            steps = raw.pop("intermediate_steps")
            if include_context:
                output["tool_calls"] = _extract_intermediate_steps(steps)

        if include_context and "source_documents" in raw:
            output["documents"] = _extract_documents(raw.get("source_documents"), True)
            raw.pop("source_documents", None)
        elif "source_documents" in raw:
            raw.pop("source_documents", None)

        rest = _to_jsonable(raw)
        if isinstance(rest, dict):
            output.update(rest)
        else:
            output["response"] = rest
        return output

    # LangChain messages
    if hasattr(result, "content"):
        out: dict = {"response": result.content}
        if include_context:
            if getattr(result, "tool_calls", None):
                out["tool_calls"] = _to_jsonable(result.tool_calls)
            if getattr(result, "additional_kwargs", None):
                out["additional_kwargs"] = _to_jsonable(result.additional_kwargs)
        return out

    if isinstance(result, (list, tuple)):
        # Retriever returns list of documents
        if result and (hasattr(result[0], "page_content") if result else False):
            return {
                "documents": _extract_documents(result, include_context),
                "num_documents": len(result),
            }
        return {"response": _to_jsonable(result)}

    return {"response": str(result)}


def _classify_target(target: Any) -> str:
    """Return 'retriever', 'agent', or 'chain'."""
    name = type(target).__name__.lower()
    module = type(target).__module__.lower()

    try:
        from langchain_core.retrievers import BaseRetriever
        if isinstance(target, BaseRetriever):
            return "retriever"
    except Exception:
        pass

    if "retriever" in name and "chain" not in name:
        return "retriever"

    agent_signals = (
        "agentexecutor" in name,
        "executor" in name and "agent" in module,
        hasattr(target, "tools") and getattr(target, "tools", None),
        "agent" in name and "chain" not in name and "retrieval" not in name,
    )
    if any(agent_signals):
        return "agent"

    return "chain"


# --- Tracer ---

class AudifactLangChainTracer:
    """
    Tracer for LangChain Core (LCEL chains, agents, retrievers).

    Use .wrap(target) on:
      - Runnable / LCEL chains (prompt | llm | parser)
      - AgentExecutor and tool-using agents
      - BaseRetriever and RetrievalQA-style invoke targets
      - Legacy chains with .invoke() / .run()
    """

    def __new__(cls, target=None, client=None, **kwargs):
        if target is not None and client is None:
            if hasattr(target, "invoke") or hasattr(target, "run") or hasattr(target, "get_relevant_documents"):
                inst = super().__new__(cls)
                inst.__init__(client=None, **kwargs)
                return inst.wrap(target)
        return super().__new__(cls)

    def __init__(
        self,
        client: Optional[AudifactClient] = None,
        api_key: Optional[str] = None,
        debug: bool = False,
        agent_name: str = "langchain",
        include_context: bool = False,
        include_public_labels: bool | None = None,
        include_public_context: bool | None = None,
        **client_kwargs: Any,
    ):
        self.debug = debug
        self.agent_name = agent_name or "langchain"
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
        api_key = (
            (self._client_kwargs.get("api_key") if self._client_kwargs else None)
            or os.getenv("AUDIFACT_API_KEY")
            or os.getenv("API_KEY")
        )
        if not api_key:
            raise RuntimeError(
                "AudifactLangChainTracer requires an API key.\n"
                "Usage: AudifactLangChainTracer(api_key='af_YOUR_API_KEY_HERE')"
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
            c = open_tracer_client(
                AudifactClient,
                self,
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
                    f"\n🎉 Welcome to Audifact LangChain tracing!\n\n"
                    f"API key accepted. Keys saved to: {keys_path}\n"
                    f"Agent '{self.agent_name}' registered.\n"
                    f"LangChain chains and agents will now emit auditable events.\n",
                    flush=True,
                )
        except Exception as e:
            if self.debug:
                self._log(f"client setup failed: {e}")
            try:
                c = open_tracer_client(
                    AudifactClient,
                    self,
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
                raise RuntimeError("AudifactLangChainTracer requires an API key.")
        return self.client

    def _maybe_build_client(self, **kwargs) -> Optional[AudifactClient]:
        pk = kwargs.get("private_key_b64") or os.getenv("AUDIFACT_PRIVATE_KEY_B64") or os.getenv("PRIVATE_KEY_B64")
        if not pk:
            return None
        explicit = kwargs.get("base_url")
        base_url = resolve_base_url(explicit if isinstance(explicit, str) else None)
        api_key = kwargs.get("api_key") or os.getenv("AUDIFACT_API_KEY") or os.getenv("API_KEY")
        try:
            c = open_tracer_client(AudifactClient, self, private_key_b64=pk, base_url=base_url, api_key=api_key, debug=self.debug)
            if self.agent_name:
                try:
                    c.ensure_agent(self.agent_name)
                except Exception:
                    pass
            return c
        except Exception:
            return None

    def _log(self, msg: str) -> None:
        log_tracer(self, "[AudifactLangChain]", msg, debug=self.debug)

    def _build_context_json(self, raw_input: Any, inp_hash: Optional[str] = None) -> dict:
        if self.include_context and raw_input is not None:
            safe = _to_jsonable(_normalize_input(raw_input))
            return {"input": safe, "input_hash": inp_hash} if inp_hash else {"input": safe}
        return {"input_hash": inp_hash} if inp_hash else {}

    def _hash(self, obj: Any, length: int = 16) -> Optional[str]:
        return _hash(obj, length)

    def _public_fields(self, **fields: Any) -> dict:
        return tracer_public_fields(self, **fields)

    def wrap(self, target: Any) -> Any:
        if target is None:
            return target

        kind = _classify_target(target)

        if kind == "retriever":
            return _AudifactWrappedRetriever(target, self)
        if kind == "agent":
            return _AudifactWrappedAgent(target, self)
        return _AudifactWrappedRunnable(target, self, kind="chain")

    def __call__(self, target: Any) -> Any:
        return self.wrap(target)


class _TraceMixin:
    """Shared decision/outcome submission for wrapped LangChain objects."""

    def __init__(self, inner: Any, tracer: AudifactLangChainTracer, *, kind: str):
        self._inner = inner
        self._tracer = tracer
        self._kind = kind
        self._name = getattr(inner, "name", None) or type(inner).__name__

    def _decision_outcome_types(self) -> Tuple[str, str, str, str]:
        if self._kind == "agent":
            return "agent_execution", "agent_response", "agent_error", "Agent"
        if self._kind == "retriever":
            return "retrieval", "retrieved", "error", "Retriever"
        return "chain_execution", "chain_response", "error", "Chain"

    def _log_decision(self, client: Any, inp: Any, run_id: str) -> Optional[str]:
        dec_type, _, _, _prefix = self._decision_outcome_types()
        norm = _normalize_input(inp)
        inp_h = self._tracer._hash(norm)
        # Private account blob (full when include_context)
        cjson = self._tracer._build_context_json(
            norm if self._tracer.include_context else None,
            inp_h,
        )
        try:
            preview_label = _make_decision_public_label(
                name=self._name,
                kind=self._kind,
                inp=inp,
            )
            structural_label = _structural_decision_label(self._name, self._kind)
            preview_val = self._name if dec_type == "agent_execution" else _input_preview(inp, 140)
            if self._tracer.include_context:
                dec_val = preview_val
                decision_label = preview_label
            else:
                dec_val = self._name
                decision_label = structural_label
            meta = _to_jsonable({
                "run_id": run_id,
                "target_type": str(type(self._inner)),
                "target_name": self._name,
            })
            pub_ctx = _public_context_json(
                name=self._name,
                kind=self._kind,
                decision_type=dec_type,
                inp=inp,
                run_id=run_id,
            )
            dec = client.log_decision(
                decision_type=dec_type,
                decision_value=dec_val[:140] if dec_val else self._name,
                decision_label=decision_label,
                context_json=cjson,
                metadata_json=meta,
                **self._tracer._public_fields(
                    public_decision_type=dec_type,
                    public_decision_value=(preview_val[:200] if preview_val else self._name),
                    public_decision_label=preview_label,
                    public_context_json=pub_ctx,
                ),
            )
            dh = dec.get("event_hash")
            if self._tracer.debug:
                self._tracer._log(f"[LangChain] {dec_type} dh={dh}")
            return dh
        except Exception as e:
            self._tracer._log(f"[ERROR] decision failed: {e}")
            warn_send_failure(self._tracer, "[AudifactLangChain]", e)
            return None

    def _log_outcome(
        self,
        client: Any,
        dh: Optional[str],
        result: Any,
        run_id: str,
        start: float,
    ) -> None:
        if not dh:
            return
        _, out_type, _, _prefix = self._decision_outcome_types()
        dur = round((time.time() - start) * 1000)
        output = _extract_output(result, self._tracer.include_context)
        try:
            preview_label = _make_outcome_public_label(output, outcome_type=out_type)
            structural_label = _OUTCOME_LABELS.get(out_type, "Result")
            outcome_label = preview_label if self._tracer.include_context else structural_label
            # Private full blob when include_context
            out_json = _to_jsonable(output) if self._tracer.include_context else None
            pub_out = _public_output_json(
                output if isinstance(output, dict) else {},
                out_type,
            )
            meta = {
                "run_id": run_id,
                "duration_ms": dur,
                "target_name": self._name,
            }
            if self._kind == "agent":
                meta["agent_name"] = self._name
            if output.get("num_documents") is not None:
                meta["num_documents"] = output["num_documents"]
            if output.get("tool_calls"):
                meta["num_tool_steps"] = len(output["tool_calls"])
            client.log_outcome(
                decision_event_hash=dh,
                outcome_type=out_type,
                outcome_value=1.0,
                outcome_label=outcome_label,
                metadata_json=_to_jsonable(meta),
                output_json=out_json,
                **self._tracer._public_fields(
                    public_outcome_type=out_type,
                    public_outcome_value=1.0,
                    public_outcome_label=preview_label,
                    public_output_json=pub_out,
                ),
            )
            if self._tracer.debug:
                self._tracer._log(f"[LangChain] {out_type} dh={dh}")
        except Exception as e:
            self._tracer._log(f"[ERROR] outcome failed: {e}")
            warn_send_failure(self._tracer, "[AudifactLangChain]", e)
    def _submit_error(self, client: Any, dh: Optional[str], run_id: str, exc: Exception, err_type: Optional[str] = None) -> None:
        if not dh:
            return
        _, _, default_err, _ = self._decision_outcome_types()
        try:
            client.log_outcome(
                decision_event_hash=dh,
                outcome_type=err_type or default_err,
                outcome_value=0.0,
                metadata_json=_to_jsonable({
                    "run_id": run_id,
                    "error": private_error_text(exc, self._tracer.include_context, 300),
                }),
            )
        except Exception as e:
            warn_send_failure(self._tracer, "[AudifactLangChain]", e)


class _AudifactWrappedRunnable(_TraceMixin):
    """Wrapper for LCEL chains and Runnable.invoke targets."""

    def __init__(self, inner: Any, tracer: AudifactLangChainTracer, kind: str = "chain"):
        super().__init__(inner, tracer, kind=kind)

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        client = acquire_client(self._tracer, "[AudifactLangChain]")
        if client is None:
            if config is not None:
                return self._inner.invoke(input, config, **kwargs)
            return self._inner.invoke(input, **kwargs)
        run_id = str(uuid4())
        start = time.time()
        dh = self._log_decision(client, input, run_id)
        try:
            if config is not None:
                result = self._inner.invoke(input, config, **kwargs)
            else:
                result = self._inner.invoke(input, **kwargs)
            self._log_outcome(client, dh, result, run_id, start)
            return result
        except Exception as exc:
            self._submit_error(client, dh, run_id, exc)
            raise

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        client = acquire_client(self._tracer, "[AudifactLangChain]")
        if client is None:
            if config is not None:
                return await self._inner.ainvoke(input, config, **kwargs)
            return await self._inner.ainvoke(input, **kwargs)
        run_id = str(uuid4())
        start = time.time()
        dh = self._log_decision(client, input, run_id)
        try:
            if config is not None:
                result = await self._inner.ainvoke(input, config, **kwargs)
            else:
                result = await self._inner.ainvoke(input, **kwargs)
            self._log_outcome(client, dh, result, run_id, start)
            return result
        except Exception as exc:
            self._submit_error(client, dh, run_id, exc)
            raise

    def batch(self, inputs: List[Any], config: Any = None, **kwargs: Any) -> List[Any]:
        return [self.invoke(inp, config, **kwargs) for inp in inputs]

    async def abatch(self, inputs: List[Any], config: Any = None, **kwargs: Any) -> List[Any]:
        results = []
        for inp in inputs:
            results.append(await self.ainvoke(inp, config, **kwargs))
        return results

    def run(self, *args: Any, **kwargs: Any) -> Any:
        """Legacy Chain.run() - maps to invoke with first arg or kwargs input."""
        if args:
            return self.invoke(args[0], **kwargs)
        if "input" in kwargs:
            return self.invoke(kwargs.pop("input"), **kwargs)
        return self.invoke(kwargs, **kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if args:
            return self.invoke(args[0], **kwargs)
        return self.invoke(kwargs, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _AudifactWrappedAgent(_AudifactWrappedRunnable):
    def __init__(self, inner: Any, tracer: AudifactLangChainTracer):
        super().__init__(inner, tracer, kind="agent")


class _AudifactWrappedRetriever(_TraceMixin):
    def __init__(self, inner: Any, tracer: AudifactLangChainTracer):
        super().__init__(inner, tracer, kind="retriever")

    def invoke(self, input: Any, **kwargs: Any) -> Any:
        return self._retrieve(input, **kwargs)

    async def ainvoke(self, input: Any, **kwargs: Any) -> Any:
        client = acquire_client(self._tracer, "[AudifactLangChain]")
        if client is None:
            return await self._inner.ainvoke(input, **kwargs)
        run_id = str(uuid4())
        start = time.time()
        dh = self._log_decision(client, input, run_id)
        try:
            result = await self._inner.ainvoke(input, **kwargs)
            self._log_outcome(client, dh, result, run_id, start)
            return result
        except Exception as exc:
            self._submit_error(client, dh, run_id, exc)
            raise

    def _retrieve(self, query: Any, **kwargs: Any) -> Any:
        client = acquire_client(self._tracer, "[AudifactLangChain]")
        if client is None:
            if hasattr(self._inner, "invoke"):
                return self._inner.invoke(query, **kwargs)
            return self._inner.get_relevant_documents(query, **kwargs)
        run_id = str(uuid4())
        start = time.time()
        dh = self._log_decision(client, query, run_id)
        try:
            if hasattr(self._inner, "invoke"):
                result = self._inner.invoke(query, **kwargs)
            elif hasattr(self._inner, "get_relevant_documents"):
                result = self._inner.get_relevant_documents(query, **kwargs)
            else:
                raise AttributeError("Retriever has no invoke or get_relevant_documents")
            self._log_outcome(client, dh, result, run_id, start)
            return result
        except Exception as exc:
            self._submit_error(client, dh, run_id, exc)
            raise

    def get_relevant_documents(self, query: str, **kwargs: Any) -> List[Any]:
        return self._retrieve(query, **kwargs)

    async def aget_relevant_documents(self, query: str, **kwargs: Any) -> List[Any]:
        return await self.ainvoke(query, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)