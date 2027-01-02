# audifact-sdk

Official Python SDK for [Audifact](https://github.com/audifact/audifact). Send decision and outcome events over HTTPS.

## Requirements

- Python 3.10+
- An Audifact API key (`af_YOUR_API_KEY_HERE`) from [audifact.io](https://audifact.io)

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install "git+https://github.com/audifact/audifact-sdk.git@v0.6.0"
```

The package is not on PyPI. Optional framework extras use the same git URL:

```bash
pip install "git+https://github.com/audifact/audifact-sdk.git@v0.6.0[langgraph]"
pip install "git+https://github.com/audifact/audifact-sdk.git@v0.6.0[crewai]"
pip install "git+https://github.com/audifact/audifact-sdk.git@v0.6.0[autogen]"
pip install "git+https://github.com/audifact/audifact-sdk.git@v0.6.0[langchain]"
pip install "git+https://github.com/audifact/audifact-sdk.git@v0.6.0[llamaindex]"
```

Signing keys are written under `.audifact/` (or `~/.audifact/` when that directory is not in the working directory). Never commit `.audifact/`.

The install lines above stay on `v0.6.0` until that tag is what the site publishes. This tree is `0.9.0`. Radar pins:

```bash
pip install "audifact-sdk==0.9.0"
# or, once the tag exists:
pip install "git+https://github.com/audifact/audifact-sdk.git@v0.9.0"
```

Publish later, from this directory. Do not run it until the commit is the one to publish:

```bash
git tag v0.9.0 && git push origin v0.9.0
```

`log_decision` and `log_outcome` take `idempotency_key`. The SDK sends it as the `Idempotency-Key` header and does not put it in the body. The same key and body return the stored receipt and the same event hash.

`retry` defaults to false. `retry=True` retries only `DECISION_NOT_COMMITTED_YET`, at most 5 attempts. The SDK does not retry a timeout, a connection failure, HTTP 5xx, or HTTP 429.

`AudifactRetryableError` is a timeout (`TIMEOUT`), a connection failure (`CONNECTION_ERROR`), a transport failure before a response (`REQUEST_FAILED`), HTTP 5xx, or HTTP 429. HTTP 429 sets `retry_after` from the `Retry-After` header when that header is a number of seconds, otherwise from `detail.retry_after`. `AudifactPermanentError` is any other HTTP 4xx, including bad input and auth. Both subclass `AudifactError`. `log_outcome` cites `decision_event_hash` and sends `output_json`.

Local development checkout:

```bash
git clone https://github.com/audifact/audifact-sdk.git
cd audifact-sdk
pip install -e ".[langgraph]"   # or other extras as needed
```

## Quick Start

Managed mode comes first. Pass the API key and the agent name or id. Audifact signs with that agent's key. Organization is taken from the key. Do not send `organization_id`. Multi-org: create one API key per organization.

```python
from datetime import datetime, timezone

from audifact import AudifactClient

API_KEY = "af_YOUR_API_KEY_HERE"
API_BASE = "https://api.audifact.io"   # machine traffic over HTTPS
SITE_BASE = "https://audifact.io"      # proof pages at /e/...

client = AudifactClient(api_key=API_KEY, base_url=API_BASE)

ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
decision = client.log_decision(
    agent_name="radar",
    context_json={"order_id": "ORD-88412", "amount_usd": 420, "policy": "30_day_return"},
    public_decision_label="Approve $420 refund - order #ORD-88412",
    public_decision_type="refund_approved",
    public_context_json={"order_id": "ORD-88412", "amount_usd": 420, "policy": "30_day_return"},
    scenario_name="refund",
    scenario_definition_json={"policy": "30_day_return"},
    ts=ts,
    idempotency_key="decision-ord-88412",
)
outcome = client.log_outcome(
    agent_name="radar",
    decision_event_hash=decision["event_hash"],
    outcome_type="refund_settled",
    outcome_value=420,
    outcome_label="Refund settled - $420 credited",
    output_json={"refund_id": "REF-88412", "status": "settled", "amount_usd": 420},
    public_outcome_label="Refund settled - $420 credited",
    public_outcome_type="refund_settled",
    public_outcome_value=420,
    public_output_json={"refund_id": "REF-88412", "status": "settled", "amount_usd": 420},
    ts=ts,
    idempotency_key="outcome-ord-88412",
)

print("Decision:", decision["event_hash"])
print("Outcome:", outcome["event_hash"])
print("Proof:", f"{SITE_BASE}/e/{decision['event_hash']}")
```

`agent_id` works in place of `agent_name` on a decision. An outcome can omit both. It uses the decision's agent. Pass an agent only when it is that same agent. A different agent is rejected with 400 `AGENT_MISMATCH`. Registering the same public key again returns the existing agent. The same name with a different public key raises 409 `AGENT_NAME_TAKEN`. A managed event for a name held by an agent that signs with its own key returns that same error. The same idempotency key and body return the same event hash.

A key can be limited to scenario hashes from its organization. A limited key that sends an event for any other scenario receives 403 `SCENARIO_NOT_ALLOWED`, including when the body has `scenario_name` and `scenario_definition_json`. Only an unlimited key or the dashboard can create a scenario. An unlimited key is unchanged.

### Client signed mode

Pass `private_key_b64` when this machine holds the signing key. The client signs and posts `/events`. On first submit it registers `default-agent` (logged when `debug=True`). Call `client.ensure_agent("my-bot")` to choose a name.

```python
keys = AudifactClient.generate_keypair()
signed = AudifactClient(
    private_key_b64=keys["private_key"],
    base_url=API_BASE,
    api_key=API_KEY,
)
signed.ensure_agent("my-agent")
decision = signed.log_decision(
    context_json={"order_id": "ORD-88412", "amount_usd": 420, "policy": "30_day_return"},
    public_decision_label="Approve $420 refund - order #ORD-88412",
    public_decision_type="refund_approved",
    ts=ts,
)
```

Manual agent registration still works: `register_or_get_agent(name)`.

## MCP (Model Context Protocol)

Agents can use Audifact via MCP tools on the same API host (no separate service).

- `GET /mcp/tools` - discover tools and JSON Schema inputs
- `POST /mcp/call` - invoke a tool with `{"name": "...", "arguments": {...}}`

Authenticate with `X-API-Key`. Core tools: `log_decision`, `log_outcome`, `get_proof`, `register_agent`, `list_agent_decisions` (alias: `list_my_recent_decisions`), `list_agent_outcomes`.

## LangGraph

```bash
pip install "git+https://github.com/audifact/audifact-sdk.git@v0.6.0[langgraph]"
```

```python
from audifact.langgraph import AudifactTracer
from langgraph.graph import StateGraph

workflow = StateGraph(...)
# ... nodes and edges ...
app = workflow.compile()

traced_app = AudifactTracer(
    api_key="af_YOUR_API_KEY_HERE",
    agent_name="my-langgraph-agent",
).wrap(app)

result = traced_app.invoke({"input": "..."})
```

- `api_key` is the primary parameter; organization is taken from the key server-side.
- Signing keypair is auto-generated and persisted per `agent_name`.
- Advanced: `AudifactTracer(client=AudifactClient(...))` is also supported.

Logged automatically: graph runs, node execution, LLM calls, tool calls, and human interrupts. Nothing is public unless you turn it on. `include_public_labels` publishes labels. `include_public_context` publishes public JSON. `include_context=True` stores private prompts and outputs and never publishes them. With `include_context` left off, events keep structure and hashes.

See `examples/frameworks/langgraph_financial_decision_agent.py` and [langgraph-integration.md](langgraph-integration.md).

## CrewAI

```bash
pip install "git+https://github.com/audifact/audifact-sdk.git@v0.6.0[crewai]"
```

```python
from audifact.crewai import AudifactTracer
from crewai import Crew

crew = Crew(agents=[...], tasks=[...])

tracer = AudifactTracer(
    api_key="af_YOUR_API_KEY_HERE",
    agent_name="my-research-crew",
)
result = tracer.wrap(crew).kickoff()
```

See `examples/frameworks/crewai_research_crew.py`.

## AutoGen

```bash
pip install "git+https://github.com/audifact/audifact-sdk.git@v0.6.0[autogen]"
```

```python
import autogen
from audifact.autogen import AudifactTracer

manager = autogen.GroupChatManager(groupchat=groupchat, ...)

tracer = AudifactTracer(
    api_key="af_YOUR_API_KEY_HERE",
    agent_name="my-autogen-team",
)
traced_manager = tracer.wrap(manager)
user_proxy.initiate_chat(traced_manager, message="...")
```

Modern AG2 / `autogen-agentchat` style: `from audifact.autogen import AudifactTracerAG2` - see `examples/frameworks/autogen_ag2_structured.py`.

## LangChain & LlamaIndex

```bash
pip install "git+https://github.com/audifact/audifact-sdk.git@v0.6.0[langchain]"
pip install "git+https://github.com/audifact/audifact-sdk.git@v0.6.0[llamaindex]"
```

Examples under `examples/frameworks/`:

- `langchain_basic_and_agent.py` - LCEL chains and tool-using agents
- `llamaindex_rag_and_agent.py` - RAG and agentic workflows

Set `AUDIFACT_API_KEY=af_YOUR_API_KEY_HERE`. Events go to `https://api.audifact.io` by default. For a local server, set `AUDIFACT_BASE_URL=http://localhost:8000`.

## API surface

- `AudifactClient.generate_keypair()` - Ed25519 keypair for signing
- `AudifactClient(api_key=...)` - managed mode. Name the agent with `agent_name` or `agent_id`. The server signs.
- `AudifactClient(private_key_b64=..., api_key=...)` - client signed mode. This machine signs and posts `/events`.
- `ensure_agent(name="default-agent")` - register agent if needed (client signed mode)
- `register_or_get_agent(name)` - explicit agent registration
- `log_decision(...)` / `log_outcome(...)` - managed or client signed. Omit `organization_id` when using `api_key`. An outcome in managed mode can omit the agent.
- `submit_decision(...)` / `submit_outcome(...)` - deprecated aliases for `log_*`
- `submit_event(payload)` - low-level signed `POST /events` (client signed mode)
- `canonical_json(obj)` - sorted keys, compact separators, UTF-8 bytes. This is the serializer `AudifactClient` signs.
- `verify_signed_body(body, signature_b64, public_key, signed_body_hash=None, signature_hash=None)` - signature over the body, plus SHA-256 of the body and SHA-256 of the decoded signature when those hashes are given. A bad match returns a result.
- `get_signed_body(event_hash)` - `GET /events/{event_hash}/signed-body`. Returns the body bytes and the four headers.
- `AudifactClient(..., keep_signed_bodies=True, signed_body_path=None)` - optional local sqlite copy of each sent body, including `hash_version` when the server returns it. Off by default. A local write failure is logged and does not fail the send.
- `compare_signed_bodies(store, client)` - compare each local row with the server copy. Reports match, mismatch and the field, missing on server, or an unreadable local row.
- `get_or_create_org()` - optional; resolve org uuid via API key context (explorer links / tooling only)

Billing note: API-key submissions are billable on hosted Audifact. Dashboard test events are not submitted through this SDK path.

## Related

- [audifact-auditor](https://github.com/audifact/audifact-auditor) - offline verification of published `public_ledger/` snapshots (signatures and OTS). `verify-event` checks one event. See also [Verify OTS](https://audifact.io/docs/verify-ots).

## License

MIT - see [LICENSE](LICENSE).