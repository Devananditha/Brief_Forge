# 04 — Deterministic Citation Auditor, 1-Page Exporter & Monochrome Web Console

> **AI IDE DIRECTIVE:** The Citation Auditor is pure deterministic Python with zero LLM calls. The Web UI is a single self-contained `ui/index.html` file with zero build step (no Vite/Webpack/React compile step).

---

## 1. Deterministic Citation Provenance Auditor (`src/briefforge/verifier/citation_auditor.py`)

### Exact Audit Algorithm
Given `(brief: ExecutiveBrief, registry: SourceRegistry)`:

1. **Normalize & Validate IDs (`_filter_ids`):**
   * For each raw ID string in `source_ids` or `supporting_source_ids`:
     * Normalize via `raw_id.strip().strip("[]").upper()`.
     * If `norm` exists in `registry.sources_by_id`, keep it (deduplicated, preserving order).
     * Otherwise discard it and append `"Removed unverified citation reference '<raw_id>'."` to `audit_warnings`.
2. **Audit Factual Sections (`recent_signals`, `product_and_tech_footprint`, `operational_pain_points`):**
   * Run `_filter_ids` on every `CitedPoint`.
   * If `clean_ids` is empty after filtering:
     * **Drop the claim** from the section.
     * Append `"Dropped unsupported claim in <section_label>: '<claim[:75]>...'"` to `evidence_gaps`.
   * Otherwise keep `CitedPoint(claim=pt.claim, source_ids=clean_ids)` and add `clean_ids` to `used_ids`.
3. **Audit Strategic Angles (`tailored_action_angles`):**
   * Filter `supporting_source_ids` via `_filter_ids`. Keep the `ActionAngle` (strategic angles may synthesize across notes) with only valid IDs, adding valid IDs to `used_ids`.
4. **Bind Canonical Sources (`verified_sources`):**
   * Build `verified_sources` exclusively from `sorted(used_ids)` by looking up `registry.sources_by_id[sid]` (`title`, `canonical_url`, `snippet`).
   * Never copy any URL string that originated from the LLM.
5. **Return** `(audited_brief, audit_warnings)`.

---

## 2. 1-Page Brief Exporter (`src/briefforge/verifier/exporter.py`)

Expose two pure deterministic rendering functions:

* `render_markdown(detail: BriefDetailResponse) -> str`
  * Clean GitHub-flavored Markdown with header metadata (`Company`, `Goal Mode`, `Context`, `Generated UTC`), Executive Snapshot, Recent Signals (with `[SRC-XX]` inline links), Product & Tech Footprint, Operational Pain Points, Tailored Action Angles, High-Leverage Questions, Evidence Gaps (if non-empty), and Verified Sources reference table.
* `render_printable_html(detail: BriefDetailResponse) -> str`
  * Self-contained HTML5 + inline CSS calibrated for `@page { size: A4; margin: 14mm; }` and `window.print()` so clicking **Export / Print PDF** produces a crisp single-page executive handout.
  * Escape all dynamic strings via `html.escape(...)` to prevent broken markup.

---

## 3. SSE Event Protocol (`GET /api/v1/briefs/{brief_id}/stream`)

Every SSE frame follows standard `event: <type>\ndata: <json>\n\n` format:

| Event Name | Payload Keys | UI Action |
| :--- | :--- | :--- |
| `plan_created` | `{brief_id, todos: [{todo_id, worker_track, task_description, status}]}` | Renders the 3-step live checklist in the Plan pane. |
| `worker_started` | `{worker, target_file}` | Marks worker pill active (`RUNNING`). |
| `file_written` | `{worker, file_path}` | Marks file badge ready and increments workspace counter. |
| `plan_updated` | `{brief_id, todos}` | Updates todo checkboxes to `COMPLETED`. |
| `synthesis_started` | `{brief_id}` | Updates progress banner to `SYNTHESIZING & AUDITING CITATIONS`. |
| `completed` | `{brief_id, metrics}` | Closes `EventSource`, calls `GET /api/v1/briefs/{brief_id}`, renders full brief + workspace inspector. |
| `error` | `{brief_id, detail}` | Closes `EventSource` and displays concise error banner. |

---

## 4. Monochrome Web Console Contract (`ui/index.html`)

Build a single zero-build-step `ui/index.html` (Tailwind CSS CDN + `IBM Plex Sans` + `JetBrains Mono`) mounted at `GET /`:

* **Visual Style:** Monochrome high-contrast aesthetic (`#0A0A0A` canvas, `#111111` panels, `#27272A` 1px borders, `#FAFAFA` primary text, `#A1A1AA` muted labels, zero gradients, zero drop-shadow blur, zero emojis).
* **Header (48px):** Brand title `BRIEFFORGE // ACCOUNT-INTEL`, navigation tabs (`01 GENERATOR`, `02 WORKSPACE`, `03 HISTORY`), and live `/health` status dots (`DB`, `LLM`, `TAVILY`).
* **01 GENERATOR (Split Pane):**
  * **Left Control Column:** Inputs for `company_name`, optional `company_domain`, `goal_mode` selector (`SALES_PITCH`, `CONSULTING_PROPOSAL`, `INTERVIEW_PREP`), `user_context` textarea, 3 single-click demo presets (one per goal mode), primary **GENERATE BRIEF** button, and live **EXECUTION PLAN (`write_todos`)** checklist fed by `EventSource`.
  * **Right Brief Output Column:** Rendered 1-page `ExecutiveBrief` with clickable `[SRC-XX]` citation chips (opening canonical URL in a new tab with snippet tooltip), collapsible `EVIDENCE GAPS & AUDIT WARNINGS` strip, latency/source/cost telemetry bar, and **EXPORT MD** + **PRINT 1-PAGE PDF** buttons.
* **02 WORKSPACE:** File tabs (`/workspace/news_signals.md`, `/workspace/product_stack.md`, `/workspace/pain_points.md`) displaying the exact distilled notes each isolated sub-agent wrote, plus the full `SourceRegistry` URL table.
* **03 HISTORY:** Table of persisted runs from `GET /api/v1/briefs` allowing one-click reload of any past brief.