# 03 — Tools, Virtual Workspace, Tiered LLM Gateway & Deep-Agent Orchestrator

> **AI IDE DIRECTIVE:** Implement the exact bounds, URL normalization, file path validation, query caching, and worker isolation mechanics specified below. Do not bypass `SourceRegistry` or let workers write outside `/workspace/`.

---

## 1. Search Tool & Canonical `SourceRegistry` (`src/briefforge/tools/web_search.py`)

### Behavioral Rules
* **URL Canonicalization (`canonicalize_url`):**
  * Strip leading/trailing whitespace.
  * Lowercase scheme and netloc (`parsed.netloc.lower()`).
  * Remove query parameters starting with `utm_` (case-insensitive) and drop URL fragments (`#...`).
* **Deterministic ID Assignment:**
  * Deduplicate by `canonical_url`. If a URL is already registered in the current run, return its existing `SRC-XX` entry.
  * Otherwise assign `f"SRC-{len(self.sources_by_id) + 1:02d}"` (`SRC-01`, `SRC-02`, ...).
  * Truncate `title` to 220 chars and `snippet` to 900 chars.
* **Query Deduplication & Global Budget:**
  * Normalize query string via `" ".join(query.lower().strip().split())`.
  * If normalized query is in `registry.query_cache`, return cached output **without** incrementing `calls_made`.
  * If `registry.calls_made >= registry.max_calls` (default `9`), return `"SEARCH_BUDGET_EXHAUSTED: Synthesize using existing workspace sources."` without calling Tavily.
  * Enforce `asyncio.wait_for(..., timeout=12.0)` around the Tavily network call; on timeout or API error, return `"SEARCH_ERROR: <short reason>"` instead of crashing the worker.
* **Rendered Output Format Returned to Workers:**
  ~~~text
  [SRC-01] <title>
  URL: <canonical_url>
  Summary: <snippet>
  ~~~

---

## 2. Virtual File-System Workspace (`src/briefforge/agent/workspace.py`)

### Behavioral Rules
* **Allowed Prefix:** Only paths starting with `/workspace/` and NOT containing `..` or `\` are accepted. Invalid paths raise `ValueError`.
* **Hard File Size Cap:** `MAX_FILE_BYTES = 16_384` (16 KB UTF-8). Oversized writes are truncated cleanly at UTF-8 character boundaries with `"\n...[TRUNCATED]"` appended.
* **Required Methods:**
  * `write_file(path: str, content: str, author: str = "worker") -> str`
  * `read_file(path: str) -> str`
  * `list_files() -> list[str]` (sorted alphabetically)
  * `bundle_for_synthesis() -> str` (concatenates all files with explicit `=== FILE: <path> (author: <worker>) ===` headers)
  * `estimate_tokens(text: str) -> int` (`max(1, len(text) // 4)` fast deterministic estimate)

### Standard Workspace Files Per Run
1. `/workspace/news_signals.md` (written by `news_financials`)
2. `/workspace/product_stack.md` (written by `product_stack`)
3. `/workspace/pain_points.md` (written by `pain_points`)

---

## 3. Tiered LLM Gateway (`src/briefforge/llm/gateway.py`)

### Logical Roles & Structured Outputs
Expose three typed async methods backed by `litellm.acompletion`:

1. `generate_plan(messages) -> TodoPlan`
   * Uses `settings.planner_model` (fallback: `settings.fallback_model`).
   * Structured Pydantic output `TodoPlan(tasks: list[PlannedTask])` with exactly 3 tasks matching tracks `news_financials`, `product_stack`, `pain_points`.
2. `complete_worker_step(messages) -> WorkerStepOutput`
   * Uses `settings.worker_model` (fallback: `settings.fallback_model`).
   * Structured Pydantic output:
     * `search_queries: list[str]` (0–2 targeted search queries)
     * `distilled_markdown: str | None` (populated once worker has enough evidence to write its `/workspace/*.md` note; every bullet must include `[SRC-XX]` tags)
3. `generate_structured_brief(messages) -> ExecutiveBrief`
   * Uses `settings.planner_model` (fallback: `settings.fallback_model`).
   * Requests JSON matching `ExecutiveBrief.model_json_schema()`.
   * Includes a deterministic JSON fence stripper (` ```json ... ``` `) + 1 retry repair pass if validation fails.

### Retry, Fallback & Token Telemetry
* Retry transient `429` / `503` / timeout errors up to 2 times with exponential backoff (`0.8s`, `1.6s`), then automatically fail over to `settings.fallback_model`.
* Track cumulative `prompt_tokens`, `completion_tokens`, and `estimated_cost_usd` per run inside a `RunTokenTracker` dataclass passed to the gateway.

---

## 4. Token-Threshold Summarization Middleware

Before every `complete_worker_step(messages)` call:
* Compute total estimated tokens across `messages` (`sum(len(m["content"]) // 4 for m in messages)`).
* If total exceeds `settings.worker_summarize_token_threshold` (`6,000`):
  * Preserve `messages[0]` (system prompt) and the latest 2 messages.
  * Compress intermediate `OBSERVATIONS` messages into a concise bullet summary preserving every `[SRC-XX]` tag so citation provenance is never lost.

---

## 5. Deep-Agent Orchestrator (`src/briefforge/agent/orchestrator.py`)

### Exact Execution Flow
1. Initialize `SourceRegistry(max_calls=9)`, `VirtualWorkspace()`, `TrackedSearchTool(...)`, and `RunTokenTracker()`.
2. **Plan (`write_todos`):** Call `gateway.generate_plan(build_planner_prompt(req))` -> construct 3 `todo` records -> emit SSE event `"plan_created"`.
3. **Parallel Isolated Workers:** Run `asyncio.gather(...)` across the 3 tracks (`news_financials`, `product_stack`, `pain_points`) wrapped in `asyncio.wait_for(..., timeout=45.0)`.
   * Each worker gets its own fresh `messages` list (Invariant I-2).
   * Each worker runs at most `settings.max_worker_turns` (`3`) turns.
   * Each worker anchors queries with `req.company_name`, optional `req.company_domain`, `req.user_context`, and the current calendar year (`datetime.now(timezone.utc).year`).
   * Emit `"worker_started"` and `"file_written"` SSE events.
   * If a worker exits all 3 turns without emitting `distilled_markdown`, write a transparent fallback note to its target file (`"No verifiable public findings retrieved for <worker_name>."`).
4. **Update Plan:** Mark completed todos and emit `"plan_updated"`.
5. **Goal-Conditioned Synthesis:** Emit `"synthesis_started"`, build synthesis prompt from `req` + `workspace.bundle_for_synthesis()`, and call `gateway.generate_structured_brief(...)`.
6. **Citation Provenance Audit:** Pass `(raw_brief, registry)` into `CitationProvenanceAuditor.audit()`.
7. **Determine Final Status:**
   * If any workspace file fell back to empty/error or `audit_warnings` stripped every claim in a factual section, mark status `"PARTIAL_COMPLETED"`; otherwise `"COMPLETED"`.
8. Emit `"completed"` with metrics (`total_latency_ms`, `search_calls_used`, `unique_sources_indexed`, `verified_citations_in_brief`, `total_prompt_tokens`, `total_comp_tokens`, `estimated_cost_usd`).