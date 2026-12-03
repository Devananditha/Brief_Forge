# 00 — BriefForge Project Rules, Scope & System Invariants

> **AI IDE DIRECTIVE:** Read this file before creating or editing any code. Never invent endpoints, database columns, Pydantic fields, or package paths that are not explicitly defined in `docs/00` through `docs/06`. If a requirement is ambiguous, follow the exact contract in `docs/02_DATA_CONTRACTS_AND_DB.md` and `docs/03_AGENT_WORKSPACE_AND_TOOLS.md`.

---

## 1. Project Identity & Core Stack

* **Project Name:** BriefForge (Goal-Conditioned Account Intelligence & Pitch Brief Generator)
* **Python Version:** Python 3.11+ (`src/`-layout package under `src/briefforge/`)
* **Core Dependencies:**
  * `fastapi` + `uvicorn` (REST API & Server-Sent Events streaming)
  * `pydantic` v2 + `pydantic-settings` (strict request/response contracts with `extra="forbid"`)
  * `langgraph` + `deepagents` harness (explicit planning via `write_todos` + isolated sub-agents)
  * `tavily-python` (`AsyncTavilyClient` for live web search)
  * `litellm` (tiered multi-model routing + retries + fallback)
  * `sqlite3` (standard library, WAL mode, zero external DB server required)
  * `pytest` + `pytest-asyncio` + `httpx` (offline unit & contract test suite)

---

## 2. Explicit Scope Boundaries (DO NOT BUILD)

To keep the codebase focused and prevent scope creep, the AI IDE must **never** add:
* Outbound email sending, CRM integrations, or mutating external webhooks.
* Authenticated web scraping, headless browser login bypasses, or paywall workarounds.
* WebSockets, WebRTC, audio/voice pipelines, or custom networking protocols.
* RBAC/IAM engines, PII redaction pipelines, or security/pentest features.
* Text-to-SQL or local QLoRA fine-tuning pipelines.

---

## 3. Six Non-Negotiable System Invariants

Every PR, module, and test must preserve these invariants without exception:

1. **I-1 (Zero Unverified Citations):** Models never generate raw URLs. They cite only `SRC-XX` IDs issued by `SourceRegistry`. `CitationProvenanceAuditor` resolves valid IDs to canonical URLs and deterministically strips any unknown `SRC-XX` reference before returning or saving a brief.
2. **I-2 (Sub-Agent Context Isolation):** Worker sub-agents run in isolated message histories and offload distilled findings to `/workspace/*.md`. Raw search payloads are never dumped wholesale into the final synthesis prompt.
3. **I-3 (Hard Execution & Budget Bounds):**
   * Max sub-agent invocations per run: `M_max = 4` (3 parallel research tracks).
   * Max search turns per worker: `S_max = 3`.
   * Max global search calls per brief run: `max_calls = 9`.
   * Max virtual workspace file size: `MAX_FILE_BYTES = 16_384` (16 KB).
   * Summarization middleware trigger: `6,000` tokens per worker history.
   * Per-tool timeout: `12.0 s`; end-to-end wall-clock timeout: `60.0 s`.
4. **I-4 (Goal-Conditioned Output Contract):** Every completed brief conforms strictly to `ExecutiveBrief` (Pydantic v2), tailored to `goal_mode` (`SALES_PITCH`, `CONSULTING_PROPOSAL`, or `INTERVIEW_PREP`) and `user_context`.
5. **I-5 (Graceful Partial Degradation):** When a target company has sparse public data, workers and the synthesizer record transparent notices in `evidence_gaps` instead of fabricating revenue numbers, leadership details, or URLs.
6. **I-6 (Full Run Provenance):** Every brief run persists its task plan (`brief_todos`), workspace notes (`workspace_files`), retrieved URLs (`source_citations`), and latency/token telemetry (`brief_runs`) in `briefforge.db`.

---

## 4. Canonical Repository Layout (Strict Paths)

Do not rename files or introduce parallel folder structures outside this tree:

~~~text
briefforge/
|-- pyproject.toml
|-- .env.example
|-- configs/
|   |-- settings.py
|   |-- eval_gates.yaml
|-- benchmarks/
|   |-- golden_companies.json
|-- docs/
|   |-- 00_PROJECT_RULES_AND_INVARIANTS.md
|   |-- 01_ARCHITECTURE_AND_ADRS.md
|   |-- 02_DATA_CONTRACTS_AND_DB.md
|   |-- 03_AGENT_WORKSPACE_AND_TOOLS.md
|   |-- 04_VERIFIER_EXPORT_AND_UI.md
|   |-- 05_TRAPS_TESTS_AND_EVAL.md
|   |-- 06_PHASED_BUILD_PLAYBOOK.md
|-- src/briefforge/
|   |-- __init__.py
|   |-- api/
|   |   |-- main.py
|   |   |-- schemas.py
|   |   |-- routes_briefs.py
|   |   |-- routes_eval.py
|   |-- llm/
|   |   |-- gateway.py
|   |   |-- prompts.py
|   |-- tools/
|   |   |-- web_search.py
|   |-- agent/
|   |   |-- workspace.py
|   |   |-- orchestrator.py
|   |-- verifier/
|   |   |-- citation_auditor.py
|   |   |-- exporter.py
|   |-- storage/
|   |   |-- brief_db.py
|   |-- eval/
|   |   |-- brief_evaluator.py
|   |   |-- stats_gates.py
|-- ui/
|   |-- index.html
|-- tests/
|   |-- test_citation_auditor.py
|   |-- test_workspace_isolation.py
|   |-- test_goal_schemas.py
|   |-- test_orchestrator_flow.py
|   |-- test_api_contracts.py
~~~

---

## 5. Coding Hygiene Rules for the AI IDE

* Use full Python 3.11+ type annotations (`list[str]`, `dict[str, str]`, `str | None`).
* Never hardcode API keys; load all secrets and model names from `configs/settings.py` (`BaseSettings`).
* Keep all unit tests 100% offline using deterministic mocks/fakes (zero real Tavily or LLM HTTP calls in `pytest`).
* Do not silently swallow exceptions; log structured error details and emit an `error` SSE event if an async brief run fails.