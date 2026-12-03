# 05 — Failure Traps, Offline Test Suite & Evaluation Protocol

> **AI IDE DIRECTIVE:** Every engineering trap below maps directly to an automated offline PyTest check. Never weaken assertions or skip tests to make a suite pass. All unit tests must run in under 5 seconds with zero live API calls.

---

## 1. Master Engineering Trap-to-Mitigation Matrix (T-01 to T-10)

| ID | Trap | Required Code Mitigation | Test File |
| :--- | :--- | :--- | :--- |
| `T-01` | Fabricated URLs | Integer `SRC-XX` registry + deterministic `CitationProvenanceAuditor`. | `tests/test_citation_auditor.py` |
| `T-02` | Context Bloat | Isolated per-worker message lists + `/workspace/*.md` offloading + 6k token summarization. | `tests/test_workspace_isolation.py` |
| `T-03` | Generic Output | Goal-conditioned prompts & schemas (`SALES_PITCH`, `CONSULTING_PROPOSAL`, `INTERVIEW_PREP`). | `tests/test_goal_schemas.py` |
| `T-04` | Entity Ambiguity | Optional `company_domain` + context-anchored worker queries. | `tests/test_orchestrator_flow.py` |
| `T-05` | Search Runaway | Per-worker 3-turn cap + 9-call global cap + normalized query cache. | `tests/test_orchestrator_flow.py` |
| `T-06` | Stale Signals | Runtime UTC calendar year injected into planner & worker prompts. | `tests/test_goal_schemas.py` |
| `T-07` | Low-Data Guessing | `evidence_gaps` list populated whenever a track lacks verifiable facts or claims are pruned. | `tests/test_citation_auditor.py` |
| `T-08` | Duplicate Searches | Disjoint worker charters + shared `SourceRegistry.query_cache`. | `tests/test_citation_auditor.py` |
| `T-09` | Provider 429s | LiteLLM retries (2x backoff) + automatic `fallback_model` failover. | `tests/test_api_contracts.py` |
| `T-10` | Unreadable Length | Pydantic `max_length` budgets + 1-page printable HTML exporter. | `tests/test_api_contracts.py` |

---

## 2. Five Mandatory Offline PyTest Suites (`tests/`)

All tests inject mocked `TieredLLMGateway` and mocked `AsyncTavilyClient` fixtures:

1. **`tests/test_citation_auditor.py`**
   * Canonicalizes URLs by stripping `utm_*` params and lowercasing hostnames.
   * Deduplicates identical URLs to the same `SRC-XX` ID and caches repeated queries without consuming budget.
   * Strips fabricated `[SRC-99]` IDs and records warnings in `audit_warnings`.
   * Drops claims left with zero valid sources and records them in `evidence_gaps`.
   * Populates `verified_sources` exclusively from `SourceRegistry` with exact canonical URLs.
2. **`tests/test_workspace_isolation.py`**
   * Rejects paths outside `/workspace/` and path traversal (`../secrets.txt`).
   * Truncates content exceeding `16_384` bytes cleanly with `...[TRUNCATED]`.
   * Produces deterministic sorted `bundle_for_synthesis()` output.
   * Triggers token-threshold summarization middleware when message history exceeds `6,000` tokens while preserving `[SRC-XX]` tags.
3. **`tests/test_goal_schemas.py`**
   * Validates `BriefRequest` rejects unknown fields (`extra="forbid"`) and invalid `goal_mode`.
   * Validates all 3 goal modes (`SALES_PITCH`, `CONSULTING_PROPOSAL`, `INTERVIEW_PREP`) produce distinct goal-specific prompt directives with current calendar year anchoring.
   * Enforces `ExecutiveBrief` character caps (`executive_snapshot <= 550`, `claim <= 320`).
4. **`tests/test_orchestrator_flow.py`**
   * Runs `BriefForgeOrchestrator.generate_brief()` end-to-end with mocked gateway + search tool.
   * Asserts SSE events fire in order (`plan_created` -> `worker_started` -> `file_written` -> `plan_updated` -> `synthesis_started` -> `completed`).
   * Verifies 3 distinct workspace files exist and global search calls never exceed `9`.
   * Verifies `PARTIAL_COMPLETED` behavior when a worker returns no findings.
5. **`tests/test_api_contracts.py`**
   * Uses FastAPI `TestClient` with an isolated temp SQLite DB.
   * Asserts `GET /` returns `200` HTML with `BRIEFFORGE // ACCOUNT-INTEL` marker.
   * Asserts `GET /health` returns `200` with `db_ok: true`.
   * Asserts `POST /api/v1/briefs` returns `202` with `brief_id` and `stream_url`, and rejects extra keys with `422`.
   * Asserts `GET /api/v1/briefs/{brief_id}` returns persisted `BriefDetailResponse`.
   * Asserts `GET /api/v1/briefs/{brief_id}/export?format=md` and `format=html` return `200`, and `format=xml` returns `400`.

---

## 3. Evaluation Harness & Promotion Gates (`configs/eval_gates.yaml`)

* **Benchmark Dataset (`benchmarks/golden_companies.json`):** 30 stratified cases:
  * `sales_10` (10 `SALES_PITCH` cases: 5 enterprise + 5 mid-market SaaS/tech)
  * `consult_10` (10 `CONSULTING_PROPOSAL` cases: 5 BFSI/telecom + 5 retail/logistics)
  * `interview_10` (10 `INTERVIEW_PREP` cases: 10 software/AI engineering companies)
* **4 Quantitative Metrics (`src/briefforge/eval/brief_evaluator.py`):**
  * `G`: Citation Groundedness (claim-to-snippet entailment in `[0, 1]`)
  * `A`: Goal Alignment (`[0, 1]`)
  * `C`: Factual Completeness (`[0, 1]`)
  * `R`: Retrieval Entity Relevance (`[0, 1]`)
  * Composite score: `Q = 0.35*G + 0.30*A + 0.20*C + 0.15*R`
* **Statistical Tests (`src/briefforge/eval/stats_gates.py`):**
  * Wilson 95% confidence interval for binary citation/schema pass rates.
  * Paired bootstrap resampling (`B = 2000`, `seed = 42`) for composite delta `delta_Q = Q_briefforge - Q_baseline`.

### Pre-Registered Gates (`configs/eval_gates.yaml`)

~~~yaml
gates:
  min_deterministic_url_integrity: 1.00
  min_schema_compliance: 0.99
  min_mean_groundedness: 0.90
  min_goal_alignment_lift_vs_baseline: 0.15
  max_p95_latency_ms: 35000.0
  max_mean_cost_usd: 0.04
~~~