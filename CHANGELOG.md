# Changelog

## 0.9.0 - 2027-01-01

### Changed

- Managed `log_outcome` can omit `agent_name` and `agent_id`. The outcome uses the decision's agent. Pass an agent only when it is that same agent. A different agent is still sent, and the server rejects it with 400 `AGENT_MISMATCH`.
- A decision still requires `agent_name` or `agent_id`.
- `register_or_get_agent` raises `AudifactPermanentError` with code `AGENT_NAME_TAKEN` when that name is already used by a different public key. Repeating the same public key still returns the existing agent. A managed decision for a name held by an agent that signs with its own key returns the same code.

### Notes

Package version is 0.9.0. The git tag was not created. Do not run this as part of the 0.9.0 commit. From the `sdk` directory, after review:

```bash
git tag v0.9.0 && git push origin v0.9.0
```

The package stays off PyPI. Site install lines stay on the published tag. Radar can pin `audifact-sdk==0.9.0`, or `git+https://github.com/audifact/audifact-sdk.git@v0.9.0` once the tag exists.

## 0.8.0 - 2027-01-01

### Added

- Managed mode. `AudifactClient(api_key=...)` with no `private_key_b64` calls `log_decision` and `log_outcome` by `agent_name` or `agent_id`. The server signs with that agent's key. The request is `POST /events/managed` over HTTPS and sends `Idempotency-Key` the same way as a client signed call.
- Client signed mode is unchanged. Pass `private_key_b64` and the client still signs and posts `/events`.

### Publish later

Do not run this as part of the 0.8.0 commit. From the `sdk` directory, after review:

```bash
git tag v0.8.0 && git push origin v0.8.0
```

The package stays off PyPI. Install stays a git pin. Site framework extras stay on `v0.6.0` until that tag is what those pages publish. Radar pins `audifact-sdk==0.8.0`, or `git+https://github.com/audifact/audifact-sdk.git@v0.8.0` once the tag exists.

## 0.7.0 - 2027-01-01

### Breaking

- `log_decision`, `log_outcome`, and `submit_event` no longer retry unless the caller passes `retry=True`. The retry loop still covers only `DECISION_NOT_COMMITTED_YET`, at most `max_retries` attempts (default 5). Timeouts, connection failures, HTTP 5xx, and HTTP 429 are never retried by the SDK.

### Added

- `idempotency_key` on `log_decision`, `log_outcome`, and `submit_event` is sent as the `Idempotency-Key` header. It is not a body field, so it does not change the signature or the event hash. The same key and body return the stored receipt.
- `AudifactRetryableError` and `AudifactPermanentError` subclass `AudifactError`. Both are exported. `retryable` is true only on `AudifactRetryableError`.
- Retryable: `TIMEOUT`, `CONNECTION_ERROR`, `REQUEST_FAILED` (transport failed before a response), HTTP 5xx, and HTTP 429. HTTP 429 sets `retry_after` from the `Retry-After` header when it is a number of seconds, otherwise from `detail.retry_after`.
- Permanent: HTTP 4xx other than 429, including bad input and auth (401, 403). `DECISION_NOT_COMMITTED_YET` is HTTP 400, so it is permanent unless `retry=True`.
- `log_outcome` still requires `decision_event_hash` and still sends `output_json` (for example `usd_pnl`, `fees`, `exit_reason`).

### Radar pin

Radar pins this package as `audifact-sdk==0.7.0`, or `git+https://github.com/audifact/audifact-sdk.git@v0.7.0` once that tag exists. This change does not publish the tag. Site install lines stay on `v0.6.0`.

## 0.6.0 - 2026-12-30

### Breaking

- Framework tracers publish nothing unless you turn it on. `include_public_labels` and `include_public_context` default to off on `AudifactClient` and on every tracer (LangChain, LlamaIndex, LangGraph, CrewAI, AutoGen, and AG2). Omit them on a tracer to inherit the client. An explicit false stays off.
- `include_public_labels` publishes decision and outcome labels, values, and types. `include_public_context` publishes `public_context_json` and `public_output_json`. The two flags are independent.
- `include_context` stores private context and output only. It never publishes a public field.
- With `include_context` left off, decision values and labels are structure and hashes. CrewAI task descriptions stay out of metadata. Error metadata records the exception type, not the message.
- Direct `log_decision` and `log_outcome` calls are unchanged. Public fields you pass yourself are still stored.

## 0.5.3 - 2026-12-29

### Added

- The local signed-body row stores `hash_version` when the send response includes it. An older row without that column still loads and compares.

## 0.5.2

### Added

- `canonical_json` serializes a payload with sorted keys, compact separators, and UTF-8. `AudifactClient` signs and sends those bytes.
- `verify_signed_body` checks the signature over the body bytes. When a body hash or a signature hash is given, it also checks SHA-256 of the body and SHA-256 of the decoded signature. A bad match returns a result. It raises only when the input cannot be checked.
- `AudifactClient.get_signed_body` calls `GET /events/{event_hash}/signed-body` and returns the body bytes plus the four response headers.
- `AudifactClient(keep_signed_bodies=True, signed_body_path=None)` stores each sent body in sqlite. It is off by default. The file sits beside the runtime store under the user's home. A local write failure is logged and does not fail the send.
- `compare_signed_bodies` fetches the server copy of each local row and reports match, mismatch, missing on server, or an unreadable local row.

## 0.5.1

### Changed

- Default API address is `https://api.audifact.io` for `AudifactClient` and every framework tracer. Override order is the `base_url` argument, then `AUDIFACT_BASE_URL`, then that default. The address lives in one constant, `DEFAULT_BASE_URL`.
- `AudifactClient` reads `AUDIFACT_BASE_URL`.
- Removed the tracer check that replaced any base URL containing "nginx" with localhost.
- LangGraph no longer falls back to the generic `BASE_URL` environment variable.
- A failed `ensure_agent` no longer drops the LangGraph client.
- LangChain, LlamaIndex, AG2, and classic AutoGen keep running when no Audifact client is available. One warning is logged and the framework call continues.
- A failed send logs one warning per tracer instance, including the base URL and the error.
- The LangGraph first-run message no longer prints the private signing key. It shows the agent id, the public key, and the keys file path.
- `.audifact/` is gitignored. Do not commit it.
- `pytest` does not call the hosted API. It sets `AUDIFACT_BASE_URL` to `http://127.0.0.1:9` and writes signing keys under a temporary home, then removes that home when the session ends. The live crew and LangGraph scripts live in `test/integration/` and stay uncollected unless `AUDIFACT_LIVE_TESTS=1`. With that flag, only those integration tests keep the caller's base URL, home, and `AUDIFACT_API_KEY`. They read the key from the environment and fail if Audifact does not accept an event.
- Error-outcome sends that fail log the same one-time send warning. The framework's own exception is still re-raised.
- LangGraph logs the same one-time missing-client warning as the other tracers.
- `log_raw` is ignored. Pass `include_context=True` to store prompts and outputs. The tracer logs one warning when `log_raw` is passed.
- Send-failure warnings are explicit calls, once per tracer instance, and the once-flag is guarded by a lock.
- The LlamaIndex example builds proof links on the site host: `https://audifact.io/e/<event_hash>`.

## 0.5.0

### Changed (org from API key)

- **Organization is always taken from the API key server-side.** With `api_key=...`,
  `log_decision` / `log_outcome` / `register_or_get_agent` do **not** send
  `organization_id` in the request body (any kwargs value is stripped).
- Multi-org: create **one API key per organization** (do not pass body org ids).
- Init no longer eagerly calls `get_or_create_org()` when `api_key` is set
  (submit path does not need a client-side org uuid).
- Removed the client retry on `API_KEY_ORG_MISMATCH` (server ignores client org
  and sets org from the key).

### Soft-compatible

- Passing `organization_id=` with an API key is ignored by this SDK and by
  current Audifact servers (key wins). No client code change is *required* for
  0.4.x users who already use `api_key`, but new code should omit org entirely.
- Without `api_key` (local/dev only), `organization_id` /
  `default_organization_id` still work as before.
- `get_or_create_org()` remains available if you need the org uuid for explorer
  links or tooling; it is optional for event ingest.

### Docs

- README, install pins, and API surface updated for the key-scoped model.

## 0.4.0

### Breaking

- Dropped legacy public text fields `public_decision` / `public_context`.
- Use typed public mirrors instead:
  - Decision: `public_decision_type`, `public_decision_value`, `public_decision_label`
  - Outcome: `public_outcome_type`, `public_outcome_value`, `public_outcome_label`
- Added private `outcome_label` (account-only), mirroring `decision_label`.
- Public proof pages never display private `outcome_type` / `outcome_value` - set `public_outcome_*` if you want them shown.
- Framework tracers emit `public_decision_label` / `public_outcome_label`.

### Added

- Optional `public_context_json` on `log_decision()` and `public_output_json` on `log_outcome()` - structured fields shown on public proof pages (server stores gzip blobs; event hash includes content hashes only).

## 0.3.1

### Changed

- **Public API rename:** `log_decision()` / `log_outcome()` are the canonical SDK methods for logging decision and outcome events.
- **MCP tool names:** catalog tools are now `log_decision` / `log_outcome` (descriptions updated accordingly).
- Framework tracers (LangChain, LangGraph, CrewAI, AutoGen, LlamaIndex) call `log_decision` / `log_outcome` internally.
- Docs, quickstart, and examples use the new names. SDK version strings updated from stale 0.1.4 references where applicable.

### Deprecated (still supported)

- **SDK:** `submit_decision()` / `submit_outcome()` remain as thin aliases for `log_decision()` / `log_outcome()`.
- **MCP:** `POST /mcp/call` still accepts tool names `submit_decision` / `submit_outcome` and dispatches to the same handlers.

### Unchanged

- `submit_event()` (low-level signed `POST /events`) is **not** renamed.
- REST paths such as `POST /events` are unchanged.
