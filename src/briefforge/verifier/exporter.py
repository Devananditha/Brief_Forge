"""Deterministic 1-page Markdown and printable HTML exporters for BriefForge."""

from __future__ import annotations

import html
from datetime import UTC, datetime

from briefforge.api.schemas import BriefDetailResponse, CitedPoint, ExecutiveBrief, SourceItem


def _resolve_brief(
    brief_or_detail: ExecutiveBrief | BriefDetailResponse,
    user_context: str = "",
) -> tuple[ExecutiveBrief, str]:
    if isinstance(brief_or_detail, BriefDetailResponse):
        if brief_or_detail.brief is None:
            raise ValueError("Cannot export a BriefDetailResponse whose brief is None.")
        return brief_or_detail.brief, user_context or brief_or_detail.user_context
    return brief_or_detail, user_context


def _safe_http_url(url: str) -> str:
    stripped = url.strip()
    if stripped.lower().startswith(("http://", "https://")):
        return stripped
    return "#"


def _format_md_citations(source_ids: list[str], source_map: dict[str, SourceItem]) -> str:
    badges: list[str] = []
    for sid in source_ids:
        item = source_map.get(sid)
        if item is not None:
            badges.append(f"[[{sid}]]({item.url})")
        else:
            badges.append(f"[{sid}]")
    return " ".join(badges)


def _render_md_points(
    title: str,
    points: list[CitedPoint],
    source_map: dict[str, SourceItem],
) -> list[str]:
    lines = [f"## {title}"]
    if not points:
        lines.append("- *No verified claims available for this section.*")
    else:
        for pt in points:
            badges = _format_md_citations(pt.source_ids, source_map)
            lines.append(f"- {pt.claim} {badges}".rstrip())
    lines.append("")
    return lines


def render_markdown(
    brief: ExecutiveBrief | BriefDetailResponse,
    user_context: str = "",
) -> str:
    """Render a scannable 1-page GitHub-flavored Markdown executive brief."""
    resolved, context_text = _resolve_brief(brief, user_context)
    source_map = {src.source_id: src for src in resolved.verified_sources}
    generated_utc = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    lines: list[str] = [
        f"# Account Brief: {resolved.company_name}",
        "",
        f"**Goal Mode:** `{resolved.goal_mode}`  ",
    ]
    if context_text.strip():
        lines.append(f"**Context:** {context_text.strip()}  ")
    lines.extend(
        [
            f"**Generated:** {generated_utc}",
            "",
            "## Executive Snapshot",
            resolved.executive_snapshot,
            "",
        ]
    )

    lines.extend(_render_md_points("Recent Signals", resolved.recent_signals, source_map))
    lines.extend(
        _render_md_points(
            "Product & Tech Footprint", resolved.product_and_tech_footprint, source_map
        )
    )
    lines.extend(
        _render_md_points(
            "Operational Pain Points", resolved.operational_pain_points, source_map
        )
    )

    lines.append("## Tailored Action Angles")
    for angle in resolved.tailored_action_angles:
        badges = _format_md_citations(angle.supporting_source_ids, source_map)
        suffix = f" {badges}" if badges else ""
        lines.append(f"- **{angle.headline}:** {angle.rationale}{suffix}")
    lines.append("")

    lines.append("## High-Leverage Questions")
    for idx, question in enumerate(resolved.high_leverage_questions, start=1):
        lines.append(f"{idx}. {question}")
    lines.append("")

    if resolved.evidence_gaps:
        lines.append("## Evidence Gaps")
        for gap in resolved.evidence_gaps:
            lines.append(f"- {gap}")
        lines.append("")

    lines.append("## Verified Sources")
    if not resolved.verified_sources:
        lines.append("_No verified external sources cited._")
    else:
        lines.append("| ID | Title | URL |")
        lines.append("| :--- | :--- | :--- |")
        for src in resolved.verified_sources:
            safe_title = src.title.replace("|", "\\|")
            lines.append(f"| `{src.source_id}` | {safe_title} | [{src.url}]({src.url}) |")

    return "\n".join(lines).strip() + "\n"


def _esc(value: str) -> str:
    return html.escape(value, quote=True)


def _render_html_badges(source_ids: list[str], source_map: dict[str, SourceItem]) -> str:
    parts: list[str] = []
    for sid in source_ids:
        item = source_map.get(sid)
        esc_sid = _esc(sid)
        if item is not None:
            href = _esc(_safe_http_url(item.url))
            parts.append(
                f'<a class="cite" href="{href}" target="_blank" rel="noopener noreferrer">'
                f"[{esc_sid}]</a>"
            )
        else:
            parts.append(f'<span class="cite">[{esc_sid}]</span>')
    return " ".join(parts)


def _render_html_points_section(
    heading: str,
    points: list[CitedPoint],
    source_map: dict[str, SourceItem],
) -> str:
    if not points:
        items_html = '<li class="muted">No verified claims available for this section.</li>'
    else:
        items_html = "\n".join(
            f"<li>{_esc(pt.claim)} {_render_html_badges(pt.source_ids, source_map)}</li>"
            for pt in points
        )
    return f"<section><h2>{_esc(heading)}</h2><ul>{items_html}</ul></section>"


def render_html(
    brief: ExecutiveBrief | BriefDetailResponse,
    user_context: str = "",
) -> str:
    """Render a self-contained monochrome printable 1-page HTML executive brief."""
    resolved, context_text = _resolve_brief(brief, user_context)
    source_map = {src.source_id: src for src in resolved.verified_sources}
    generated_utc = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    context_row = (
        f'<div><span class="label">CONTEXT:</span> {_esc(context_text.strip())}</div>'
        if context_text.strip()
        else ""
    )

    angles_html = "\n".join(
        (
            f"<li><strong>{_esc(angle.headline)}:</strong> {_esc(angle.rationale)} "
            f"{_render_html_badges(angle.supporting_source_ids, source_map)}</li>"
        )
        for angle in resolved.tailored_action_angles
    )

    questions_html = "\n".join(
        f"<li>{_esc(q)}</li>" for q in resolved.high_leverage_questions
    )

    gaps_section = ""
    if resolved.evidence_gaps:
        gaps_items = "\n".join(f"<li>{_esc(gap)}</li>" for gap in resolved.evidence_gaps)
        gaps_section = (
            '<section class="gaps"><h2>Evidence Gaps</h2>'
            f"<ul>{gaps_items}</ul></section>"
        )

    if resolved.verified_sources:
        source_rows = "\n".join(
            (
                "<tr>"
                f'<td class="mono">{_esc(src.source_id)}</td>'
                f"<td>{_esc(src.title)}</td>"
                f'<td><a href="{_esc(_safe_http_url(src.url))}" target="_blank" '
                f'rel="noopener noreferrer">{_esc(src.url)}</a></td>'
                "</tr>"
            )
            for src in resolved.verified_sources
        )
        sources_html = (
            "<table><thead><tr><th>ID</th><th>Title</th><th>Canonical URL</th></tr></thead>"
            f"<tbody>{source_rows}</tbody></table>"
        )
    else:
        sources_html = '<p class="muted">No verified external sources cited.</p>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>BriefForge — {_esc(resolved.company_name)}</title>
  <style>
    @page {{ size: A4; margin: 14mm; }}
    * {{ box-sizing: border-box; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      color: #111111;
      background: #ffffff;
      margin: 0 auto;
      padding: 20px;
      max-width: 820px;
      font-size: 11.5px;
      line-height: 1.42;
    }}
    header {{
      border-bottom: 2px solid #111111;
      padding-bottom: 8px;
      margin-bottom: 10px;
    }}
    h1 {{
      font-size: 18px;
      margin: 0 0 4px 0;
      letter-spacing: -0.01em;
    }}
    .meta {{
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 10px;
      color: #3f3f46;
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
    }}
    .label {{ font-weight: 700; color: #111111; }}
    h2 {{
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      border-bottom: 1px solid #d4d4d8;
      padding-bottom: 2px;
      margin: 10px 0 5px 0;
    }}
    p {{ margin: 0 0 6px 0; }}
    ul, ol {{ margin: 0 0 6px 0; padding-left: 16px; }}
    li {{ margin-bottom: 3px; }}
    .cite, .mono {{
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 10px;
      color: #111111;
      text-decoration: none;
    }}
    .cite:hover {{ text-decoration: underline; }}
    .muted {{ color: #52525b; font-style: italic; }}
    .gaps {{
      border: 1px solid #d4d4d8;
      background: #fafafa;
      padding: 6px 10px;
      margin-top: 8px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 10px;
      margin-top: 4px;
    }}
    th, td {{
      border-bottom: 1px solid #e4e4e7;
      text-align: left;
      padding: 3px 6px;
      vertical-align: top;
      word-break: break-word;
    }}
    th {{ font-weight: 700; color: #27272a; }}
    @media print {{
      body {{ padding: 0; max-width: none; font-size: 10.5px; }}
      section {{ break-inside: avoid; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>BRIEFFORGE // {_esc(resolved.company_name)}</h1>
    <div class="meta">
      <div><span class="label">GOAL:</span> {_esc(resolved.goal_mode)}</div>
      <div><span class="label">GENERATED:</span> {_esc(generated_utc)}</div>
      {context_row}
    </div>
  </header>

  <section>
    <h2>Executive Snapshot</h2>
    <p>{_esc(resolved.executive_snapshot)}</p>
  </section>

  {_render_html_points_section("Recent Signals", resolved.recent_signals, source_map)}
  {_render_html_points_section("Product & Tech Footprint", resolved.product_and_tech_footprint, source_map)}
  {_render_html_points_section("Operational Pain Points", resolved.operational_pain_points, source_map)}

  <section>
    <h2>Tailored Action Angles</h2>
    <ul>{angles_html}</ul>
  </section>

  <section>
    <h2>High-Leverage Questions</h2>
    <ol>{questions_html}</ol>
  </section>

  {gaps_section}

  <section>
    <h2>Verified Sources</h2>
    {sources_html}
  </section>
</body>
</html>
"""


render_printable_html = render_html
