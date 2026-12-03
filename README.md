# BriefForge

**Goal-Conditioned Account Intelligence & Citation-Locked Pitch Brief Generator**

BriefForge turns a target company name and user objective (`SALES_PITCH`, `CONSULTING_PROPOSAL`, or `INTERVIEW_PREP`) into a 1-page editorial dossier backed by verified public sources. Every factual claim is isolated by investigative track, compacted under strict token budgets, and deterministically audited against canonicalized URLs before reaching the UI or export pipeline.

---

## Architecture Overview

1. **LangGraph Plan-and-Delegate (`orchestrator.py`):**
   - Decomposes the target account into 3 disjoint investigative tracks (`news_financials`, `product_stack`, `pain_points`) via `write_todos`.
   - Enforces hard execution bounds: max `9` Tavily search calls per run (with query-normalized deduplication cache), max `3` worker turns per track, and graceful partial salvage if upstream search is sparse.
2. **Isolated Virtual Workspace (`workspace.py`):**
   - Each worker writes findings strictly to its own markdown file (`/workspace/news_signals.md`, `/workspace/product_stack.md`, `/workspace/pain_points.md`), capped at `16 KB` UTF-8 with path-traversal rejection.
   - Pre-synthesis compaction trims raw markdown context at `6,000` tokens while preserving inline `[SRC-XX]` provenance tags.
3. **Deterministic Provenance Auditor & Exporters (`citation_auditor.py`, `exporter.py`):**
   - Validates every `CitedPoint` and `ActionAngle` against `SourceRegistry` canonical URLs.
   - Excises unverified `[SRC-XX]` IDs, logs audit warnings, and renders portable 1-page Markdown (`.md`) and print-ready HTML exports.
4. **Symmetric Cross-Provider LLM Failover (`gateway.py`):**
   - Role-aware LiteLLM candidate chains (`PLANNER_MODEL -> PLANNER_FALLBACK_MODEL`, `WORKER_MODEL -> WORKER_FALLBACK_MODEL`) cross providers (`Gemini <-> Groq`) immediately on rate limits (`429`) or TPM caps.
5. **Zero-Friction BYOK & Per-IP Demo Quota (`routes_briefs.py`):**
   - Optional stateless `X-Tavily-Key`, `X-Gemini-Key`, and `X-Groq-Key` request headers clone a request-scoped gateway with zero `os.environ` mutation and zero database persistence.
   - Unauthenticated demo traffic is bounded by `DEMO_MAX_BRIEFS_PER_IP_PER_DAY` (default `3`), returning HTTP `429` when exhausted while full BYOK requests bypass the quota cleanly.
6. **Editorial Broadsheet UI & Scrollytelling Overview (`ui/landing.html`, `ui/index.html`):**
   - `GET /`: Editorial scrollytelling landing page with pinned 4-stage pipeline walkthrough, kinetic proofreader redline, reversible scroll-scrubbed glass fracture canvas, and live `GET /api/v1/eval/runs` benchmark table.
   - `GET /app`: Interactive console with live SSE dispatch plan, smoked-glass `[SRC-XX]` citation loupe, press-clipping cross-highlighting, Audit Ledger X-Ray view, `Ctrl+K` command palette, and optional procedural Web Audio soundscape (`AUDIO: OFF` by default).

---

## Local Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e ".[dev]"
cp .env.example .env
# Add TAVILY_API_KEY and GEMINI_API_KEY / GROQ_API_KEY in .env
```

Run the API server locally:

```bash
uvicorn briefforge.api.main:app --host 127.0.0.1 --port 8000 --reload
```

- Landing page: `http://127.0.0.1:8000/`
- Interactive console: `http://127.0.0.1:8000/app`

Run lint and offline test suite:

```bash
ruff check configs src tests
pytest -v
```

Run the 30-case stratified evaluation harness (offline dry-run or live comparison):

```bash
python -m briefforge.eval.brief_evaluator --mode compare --dry-run --limit 6
```

---

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Editorial scrollytelling overview page (`ui/landing.html`) |
| `GET` | `/app` | Interactive intelligence console (`ui/index.html`) |
| `GET` | `/health` | Service health (`db_ok`, `llm_configured`, `tavily_configured`, active models) |
| `GET` | `/api/v1/quota` | Current client IP free demo quota usage & remaining count |
| `POST` | `/api/v1/briefs` | Queue a new brief run (accepts optional BYOK headers) |
| `GET` | `/api/v1/briefs/{brief_id}/stream` | Server-Sent Events (`plan_created`, `worker_started`, `file_written`, `plan_updated`, `synthesis_started`, `completed`, `error`) |
| `GET` | `/api/v1/briefs` | List recent persisted briefs |
| `GET` | `/api/v1/briefs/{brief_id}` | Full `BriefDetailResponse` including dossier, todos, workspace files, audit warnings, and metrics |
| `GET` | `/api/v1/briefs/{brief_id}/export?format=md\|html` | Download 1-page Markdown or printable HTML dossier |
| `GET` | `/api/v1/eval/runs` | List persisted evaluation harness receipts |
| `GET` | `/api/v1/eval/summary` | Latest evaluation receipt & summary |

---

## Deployment Notes

- **Render (`render.yaml`):** Ready for one-click Blueprint deploy (`runtime: python`, `DB_PATH: /tmp/briefforge.db`, `healthCheckPath: /health`). Set `TAVILY_API_KEY`, `GEMINI_API_KEY`, and `GROQ_API_KEY` in the Render dashboard.
- **Docker (`Dockerfile`, `.dockerignore`):**
  ```bash
  docker build -t briefforge .
  docker run -p 8000:8000 --env-file .env briefforge
  ```
- **Vercel Split Static Frontend (`vercel.json`):** Routes `/` to `/ui/landing.html` and `/app` to `/ui/index.html`. Set `window.BRIEFFORGE_API_BASE` to your hosted FastAPI origin and configure `ALLOWED_ORIGINS` on the backend.
