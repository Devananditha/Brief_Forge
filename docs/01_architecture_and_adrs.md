# 01 — System Architecture, State Machine & ADRs

> **AI IDE DIRECTIVE:** Follow this exact 4-layer separation. Keep LLM calls inside `llm/`, search logic inside `tools/`, workspace state inside `agent/workspace.py`, verification inside `verifier/`, and SQLite access inside `storage/brief_db.py`.

---

## 1. High-Level Reference Architecture

~~~text
LAYER 1: API & STREAMING GATEWAY (FastAPI + Pydantic v2 + SSE)
  POST /api/v1/briefs                -> 202 Accepted {brief_id, status, stream_url}
  GET  /api/v1/briefs/{id}/stream    -> text/event-stream (live progress)
  GET  /api/v1/briefs/{id}           -> BriefDetailResponse (audited brief + workspace)
  GET  /api/v1/briefs/{id}/export    -> 1-page Markdown or printable HTML
                        |
                        v
LAYER 2: DEEP-AGENT ORCHESTRATOR (LangGraph + deepagents Harness)
  1. Lead Planner (write_todos) -> creates 3 tracked research tasks
  2. Parallel Isolated Workers (asyncio.gather):
       - news_financials  -> writes /workspace/news_signals.md
       - product_stack    -> writes /workspace/product_stack.md
       - pain_points      -> writes /workspace/pain_points.md
     All workers share one SourceRegistry (canonical URLs + SRC-XX IDs + query cache)
                        |
                        v
LAYER 3: CITATION-LOCKED SYNTHESIS & PROVENANCE AUDIT
  1. Goal-Conditioned Synthesizer -> ExecutiveBrief (Pydantic v2 structured output)
  2. CitationProvenanceAuditor    -> validates every SRC-XX against SourceRegistry,
                                     drops unsupported claims into evidence_gaps,
                                     populates verified_sources
                        |
                        v
LAYER 4: PERSISTENCE, GATEWAY & EVALUATION
  - SQLite WAL DB (briefforge.db)
  - LiteLLM Tiered Gateway (planner_model vs worker_model + failover)
  - 4-Metric Automated Evaluator (Groundedness, Goal Align, Completeness, Relevance)
~~~

---

## 2. Execution State Machine

Every `brief_runs.status` transitions strictly through these states:

1. `PLANNING` — Request validated, run row created, Lead Planner generating `brief_todos`.
2. `RESEARCHING` — Three isolated worker sub-agents running concurrently, writing `/workspace/*.md`.
3. `SYNTHESIZING` — Synthesizer reading `workspace.bundle_for_synthesis()` and producing `ExecutiveBrief`.
4. `AUDITING` *(transient in-memory stage)* — `CitationProvenanceAuditor.audit()` validating all `SRC-XX` tags.
5. `COMPLETED` — Audited brief, workspace files, sources, and telemetry persisted to `briefforge.db`.
6. `PARTIAL_COMPLETED` — Completed with one or more worker tracks returning sparse data or hitting budget/timeout caps (transparently noted in `evidence_gaps`).
7. `FAILED` — Unrecoverable upstream/runtime error recorded and emitted via SSE `error` event.

---

## 3. Component Responsibility Matrix

| Component | Module Path | Responsibility | Failure Behavior |
| :--- | :--- | :--- | :--- |
| API & SSE Gateway | `src/briefforge/api/routes_briefs.py` | HTTP routes, Pydantic validation, background task dispatch, SSE streaming, export. | Structured `400`/`404`/`422`/`504` JSON errors. |
| Model Gateway | `src/briefforge/llm/gateway.py` | LiteLLM wrapper routing `planner_model` and `worker_model`, retries, fallback. | Fails over to backup model or raises `ModelGatewayError`. |
| Prompt Registry | `src/briefforge/llm/prompts.py` | Versioned prompts for planner, 3 worker tracks, and 3 goal modes with current year anchoring. | Deterministic string construction; no side effects. |
| Search & Registry | `src/briefforge/tools/web_search.py` | Tavily search client, URL canonicalization, query cache, `SRC-XX` registry. | Returns `NO_RESULTS_FOUND` or `SEARCH_BUDGET_EXHAUSTED` string. |
| Virtual Workspace | `src/briefforge/agent/workspace.py` | Virtual `/workspace/*.md` storage with path checks and 16 KB cap. | Raises `ValueError` on invalid paths; truncates oversized files. |
| Orchestrator | `src/briefforge/agent/orchestrator.py` | `write_todos` plan, parallel workers, summarization guard, synthesis, audit hook. | Synthesizes partial workspace if a track yields sparse data. |
| Citation Auditor | `src/briefforge/verifier/citation_auditor.py` | Deterministic `SRC-XX` verification, unsupported claim pruning, `verified_sources` binding. | Strips bad IDs; appends `audit_warnings` and `evidence_gaps`. |
| Exporter | `src/briefforge/verifier/exporter.py` | Renders clean 1-page Markdown and print-calibrated HTML brief. | Escapes HTML safely; never crashes on empty `evidence_gaps`. |
| Storage | `src/briefforge/storage/brief_db.py` | SQLite WAL persistence for runs, todos, files, citations, and eval runs. | Logs storage warning without crashing SSE completion. |
| Evaluator | `src/briefforge/eval/brief_evaluator.py` | 4-metric evaluator + single-shot baseline runner + statistical gate checks. | Marks `NOT_PROMOTED` if any gate fails. |

---

## 4. Architecture Decision Records (Summary Constraints)

* **ADR-01 (Plan-and-Delegate over Flat ReAct):** Always create an upfront 3-task plan (`write_todos`) and dispatch 3 disjoint worker tracks concurrently (`news_financials`, `product_stack`, `pain_points`). Never collapse everything into a single looping ReAct agent.
* **ADR-02 (Virtual Workspace Offloading):** Workers distill search results into `/workspace/*.md` files ($\le 1,200$ tokens target, hard cap 16 KB). The synthesizer reads only the workspace bundle—never raw tool history.
* **ADR-03 (Integer `SRC-XX` Citation Locking):** LLMs only output `SRC-01`, `SRC-02`, etc. Deterministic Python code binds those IDs to canonical URLs from `SourceRegistry`.
* **ADR-04 (Tiered Model Routing via LiteLLM):** Use a fast/inexpensive model (`worker_model`) for worker search/distillation and a stronger reasoning model (`planner_model`) for planning and final `ExecutiveBrief` synthesis, with automatic fallback on HTTP 429/5xx.
* **ADR-05 (Goal-Conditioned Schemas):** Prompt instructions and action sections adapt strictly to `goal_mode` (`SALES_PITCH`, `CONSULTING_PROPOSAL`, `INTERVIEW_PREP`) + `user_context`.
* **ADR-06 (Token-Threshold Summarization Middleware):** Before each worker LLM turn, if estimated worker message tokens exceed `6,000`, compress earlier observations while preserving every `[SRC-XX]` tag.
* **ADR-07 (SSE Streaming over WebSockets):** Use unidirectional FastAPI `StreamingResponse(..., media_type="text/event-stream")` for live progress events. Do not introduce WebSockets.
* **ADR-08 (Pre-Registered Promotion Gates):** Freeze all eval thresholds in `configs/eval_gates.yaml`.