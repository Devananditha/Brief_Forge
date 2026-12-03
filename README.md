# BriefForge

BriefForge researches a company from live public web sources and builds a 1-page brief tailored to one goal: a **sales pitch**, a **consulting proposal**, or **interview prep**.

Every claim in the brief is tied to a real source ID (`[SRC-01]`, `[SRC-02]`, etc.). If the model tries to make up a link or cite a source that does not exist, the verifier strips it out before it ever reaches the screen.

## Demo

<!-- Drag and drop your .mp4 into the GitHub README editor, then replace the line below with the generated link -->
https://github.com/user-attachments/assets/PASTE-YOUR-VIDEO-LINK-HERE

---

## Why I Built This

When you ask a normal LLM or a single-prompt agent to research a company, two things usually go wrong: it dumps way too much raw web text into one context window, and it invents plausible-looking URLs that lead nowhere.

I built BriefForge to treat company research like an engineering pipeline instead of one big prompt—separating search tracks, keeping file sizes bounded, verifying every citation in plain Python code, and streaming live progress to the UI.

## How It Works

1. **Plan and split (`orchestrator.py`)**  
   A LangGraph workflow takes the company name and goal, then splits the work into three focused tracks: recent news/financials, product and tech stack, and operational pain points. Each run is capped at 9 Tavily searches total (with query deduplication) and 3 worker turns max so costs and latency stay predictable.

2. **Isolate notes in virtual files (`workspace.py`)**  
   Each track writes its findings to its own virtual markdown file (`/workspace/news_signals.md`, `/workspace/product_stack.md`, `/workspace/pain_points.md`, capped at 16 KB each). Before final synthesis, the notes pass through a 6,000-token compaction step while keeping all `[SRC-XX]` tags intact.

3. **Verify citations in code (`citation_auditor.py`, `exporter.py`)**  
   Models never write raw URLs. Every search result is registered once in `SourceRegistry` with a short `[SRC-XX]` ID. After synthesis, a deterministic Python auditor checks every tag against the registry, removes invalid citations, flags missing coverage under `evidence_gaps`, and exports a clean 1-page Markdown or printable HTML brief.

4. **Cross-provider failover (`gateway.py`)**  
   Runs use Gemini and Groq through LiteLLM. If a provider throws a `429` rate limit or `503` overload, the gateway retries once and then fails over across providers (`Gemini <-> Groq`) automatically.

5. **Free demo cap + BYOK (`routes_briefs.py`, `ui/index.html`)**  
   Visitors get 3 free briefs per IP per day using server keys. Anyone who wants unlimited runs can drop their own Tavily + Gemini/Groq keys into the BYOK drawer. Keys stay in browser `sessionStorage` and are passed per request via headers (`X-Tavily-Key`, `X-Gemini-Key`, `X-Groq-Key`)—never written to `.env`, logs, or SQLite.

6. **Editorial UI (`ui/landing.html`, `ui/index.html`)**  
   FastAPI serves both a scroll-driven overview page (`/`) and the live console (`/app`). The console streams live worker progress over SSE, reveals the finished brief with a canvas glass-shatter transition, lets you hover `[SRC-XX]` stamps to inspect source snippets, highlights claims by source, and includes an Audit Ledger view and `Ctrl+K` command bar.

---

## What Broke & How I Fixed It

* **LLM 503s and rate limits killing runs halfway through:**  
  Early live tests failed whenever Gemini returned a `503` or Groq hit a TPM limit during parallel worker calls. I changed `TieredLLMGateway` from a single fallback model to a role-aware failover chain (`Gemini <-> Groq`) with a single `1.0s` retry before switching providers, and turned on `litellm.drop_params = True` so provider-specific parameters do not crash the backup model.

* **Hallucinated links and broken citations:**  
  Prompting the model to "only cite real URLs" was not enough—it still occasionally invented URLs or cited `[SRC-99]`. Moving URL mapping completely out of the prompt into `SourceRegistry` and adding `CitationProvenanceAuditor` fixed it deterministically: bad tags get stripped in code and logged as warnings instead of reaching the user.

* **Prompt bloat hurting brief quality:**  
  Stuffing raw search snippets straight into the final prompt made the output unfocused and pushed up token usage. Giving each worker its own capped `/workspace/*.md` file and enforcing a 6,000-token compaction guard before synthesis kept the final brief tight and readable.

* **Protecting server API credits on a public demo:**  
  Exposing a research agent publicly can drain free-tier keys in an hour. I added a rolling 24-hour per-IP quota (`GET /api/v1/quota`, HTTP `429` when reached) and wired stateless per-request BYOK header overrides directly into `litellm.acompletion()` without ever mutating `os.environ`.

* **UI files failing to load after packaging (`pip install .`):**  
  Relative paths to `ui/landing.html` and `ui/index.html` worked locally in editable mode but broke when installed into `site-packages` inside a container. I updated `main.py` to resolve the `ui/` directory cleanly from both `Path.cwd()` and package-relative paths.

---

## Run Locally

### 1. Install dependencies

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev]"
```

### 2. Set up environment variables

```bash
cp .env.example .env
```

Add your `TAVILY_API_KEY`, `GEMINI_API_KEY`, and `GROQ_API_KEY` inside `.env`.

### 3. Start the server

```bash
uvicorn briefforge.api.main:app --host 127.0.0.1 --port 8000
```

* Overview page: `http://127.0.0.1:8000/`
* Research console: `http://127.0.0.1:8000/app`

### 4. Run lint, tests, and evaluation

```bash
# Lint and offline unit/contract tests (32 tests)
ruff check configs src tests
pytest -v

# Live comparison benchmark (single-shot baseline vs BriefForge)
python -m briefforge.eval.brief_evaluator --mode compare --limit 3 --delay-sec 4
```

---

## API Endpoints

| Method | Path | What it does |
| --- | --- | --- |
| `GET` | `/` | Overview landing page (`ui/landing.html`) |
| `GET` | `/app` | Interactive console (`ui/index.html`) |
| `GET` | `/health` | Checks SQLite, LLM config, and Tavily readiness |
| `GET` | `/api/v1/quota` | Returns remaining free demo runs for the caller IP |
| `POST` | `/api/v1/briefs` | Starts a brief run (supports optional BYOK headers) |
| `GET` | `/api/v1/briefs/{brief_id}/stream` | Streams live SSE progress events |
| `GET` | `/api/v1/briefs` | Lists recent saved briefs |
| `GET` | `/api/v1/briefs/{brief_id}` | Full brief details, workspace files, and audit log |
| `GET` | `/api/v1/briefs/{brief_id}/export?format=md\|html` | Downloads the 1-page Markdown or printable HTML brief |
| `GET` | `/api/v1/eval/runs` | Lists saved evaluation runs |
| `GET` | `/api/v1/eval/summary` | Latest benchmark summary |

---

## Deployment

* **Render (`render.yaml`):** Connect the repo as a Blueprint, add `TAVILY_API_KEY`, `GEMINI_API_KEY`, and `GROQ_API_KEY` in the dashboard, and deploy.
* **Docker (`Dockerfile`):**
  ```bash
  docker build -t briefforge .
  docker run -p 8000:8000 --env-file .env briefforge
  ```
* **Split Frontend on Vercel (`vercel.json`):** Routes `/` to `ui/landing.html` and `/app` to `ui/index.html`. Point `window.BRIEFFORGE_API_BASE` to your deployed backend URL and set `ALLOWED_ORIGINS` on the backend.
