# 06 — Phase-by-Phase Build Playbook (For AI IDE Execution)

> **AI IDE DIRECTIVE:** Build strictly **one phase at a time**. Do not start Phase $N+1$ until Phase $N$'s exit gate passes with `0 failed` in `pytest`. Never modify a previously passing phase's contract without updating its unit tests first.

---

## Phase 1 — Project Skeleton, Config, Search Tool & `SourceRegistry`

* **Create:**
  * `pyproject.toml`, `.env.example`
  * `configs/settings.py`
  * `src/briefforge/__init__.py`
  * `src/briefforge/api/schemas.py`
  * `src/briefforge/tools/web_search.py`
  * `src/briefforge/llm/gateway.py`
  * `tests/test_goal_schemas.py`
* **Exit Gate:**
  * `pytest tests/test_goal_schemas.py -v` passes 100%.
  * `SourceRegistry` canonicalizes `utm_*` URLs, deduplicates URLs, caches duplicate queries, and enforces `max_calls = 9`.

---

## Phase 2 — Virtual Workspace, Summarization Middleware & Citation Auditor

* **Create:**
  * `src/briefforge/agent/workspace.py`
  * `src/briefforge/verifier/citation_auditor.py`
  * `tests/test_workspace_isolation.py`
  * `tests/test_citation_auditor.py`
* **Exit Gate:**
  * `pytest tests/test_workspace_isolation.py tests/test_citation_auditor.py -v` passes 100%.
  * Verified path traversal rejection, 16 KB cap, token-threshold compression, fabricated `SRC-99` stripping, and `evidence_gaps` recording.

---

## Phase 3 — Prompts & Plan-and-Delegate Deep-Agent Orchestrator

* **Create:**
  * `src/briefforge/llm/prompts.py`
  * `src/briefforge/agent/orchestrator.py`
  * `tests/test_orchestrator_flow.py`
* **Exit Gate:**
  * `pytest tests/test_orchestrator_flow.py -v` passes 100%.
  * End-to-end mocked run confirms `write_todos` -> 3 parallel isolated workers -> 3 `/workspace/*.md` files -> structured synthesis -> deterministic citation audit -> ordered SSE callbacks.

---

## Phase 4 — SQLite Persistence & 1-Page Exporter

* **Create:**
  * `src/briefforge/storage/brief_db.py`
  * `src/briefforge/verifier/exporter.py`
* **Exit Gate:**
  * Temp-DB integration check confirms `brief_runs`, `brief_todos`, `workspace_files`, `source_citations`, and `eval_runs` initialize cleanly in WAL mode with foreign keys enabled.
  * Markdown and printable HTML exporters escape dynamic text and render cleanly with and without `evidence_gaps`.

---

## Phase 5 — FastAPI App, SSE Streaming & Monochrome Web Console

* **Create:**
  * `src/briefforge/api/main.py`
  * `src/briefforge/api/routes_briefs.py`
  * `src/briefforge/api/routes_eval.py`
  * `ui/index.html`
  * `tests/test_api_contracts.py`
* **Exit Gate:**
  * `pytest -v` passes 100% across all 5 test files (`0 failed`).
  * Local server starts cleanly via `uvicorn briefforge.api.main:app --host 127.0.0.1 --port 8000`, serves `ui/index.html` at `/`, and streams live SSE events on a real test company.

---

## Phase 6 — 30-Case Benchmark Suite & 4-Metric Evaluation Harness

* **Create:**
  * `configs/eval_gates.yaml`
  * `benchmarks/golden_companies.json`
  * `src/briefforge/eval/brief_evaluator.py`
  * `src/briefforge/eval/stats_gates.py`
* **Exit Gate:**
  * Offline unit check validates Wilson CI, paired bootstrap resampling (`B = 2000`), and `PROMOTED` / `NOT_PROMOTED` gate logic.
  * Optional live benchmark run records real results into `eval_runs` without fabricating any numbers.

---

## Copy-Paste Kickoff Prompt for Your AI IDE

When starting each phase in Cursor, Windsurf, or Antigravity, paste this prompt:

~~~text
Read docs/00_PROJECT_RULES_AND_INVARIANTS.md, docs/02_DATA_CONTRACTS_AND_DB.md, and docs/06_PHASED_BUILD_PLAYBOOK.md first.
Implement ONLY Phase 1 strictly following the file paths, schemas, and invariants in docs/.
Do not touch files from later phases. When finished, run pytest for Phase 1 and report the exact output.
~~~