# Changelog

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
