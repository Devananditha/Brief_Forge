"""Tracked web search tool and canonical SourceRegistry (Invariant I-1, I-3)."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from tavily import AsyncTavilyClient

logger = logging.getLogger(__name__)

SEARCH_BUDGET_EXHAUSTED_MSG = (
    "SEARCH_BUDGET_EXHAUSTED: Synthesize using existing workspace sources."
)


def canonicalize_url(url: str) -> str:
    """Normalize a URL by lowercasing scheme/host and stripping utm_* params and fragments."""
    cleaned = url.strip()
    if not cleaned:
        return ""
    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    filtered_query = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if not key.lower().startswith("utm_")
    ]
    query = urlencode(filtered_query, doseq=True)
    return urlunsplit((scheme, netloc, parsed.path, query, ""))


@dataclass(slots=True)
class RegisteredSource:
    """Canonical source record indexed by SourceRegistry."""

    source_id: str
    canonical_url: str
    title: str
    snippet: str
    query_used: str = ""
    referenced_in_final: bool = False


@dataclass
class SourceRegistry:
    """Per-run canonical source registry, query cache, and search budget enforcer."""

    max_calls: int = 9
    calls_made: int = 0
    sources_by_id: dict[str, RegisteredSource] = field(default_factory=dict)
    url_to_id: dict[str, str] = field(default_factory=dict)
    query_cache: dict[str, str] = field(default_factory=dict)

    @staticmethod
    def normalize_query(query: str) -> str:
        """Normalize a search query for deterministic cache lookup."""
        return " ".join(query.lower().strip().split())

    def register(
        self,
        url: str,
        title: str,
        snippet: str,
        query_used: str = "",
    ) -> RegisteredSource:
        """Register or deduplicate a source by canonical URL and return its SRC-XX record."""
        canon = canonicalize_url(url)
        if canon in self.url_to_id:
            return self.sources_by_id[self.url_to_id[canon]]

        source_id = f"SRC-{len(self.sources_by_id) + 1:02d}"
        clean_title = (title or "").strip()[:220]
        clean_snippet = (snippet or "").strip()[:900]
        entry = RegisteredSource(
            source_id=source_id,
            canonical_url=canon,
            title=clean_title,
            snippet=clean_snippet,
            query_used=query_used,
        )
        self.sources_by_id[source_id] = entry
        self.url_to_id[canon] = source_id
        return entry

    def get(self, source_id: str) -> RegisteredSource | None:
        """Return a registered source by its SRC-XX ID, if present."""
        return self.sources_by_id.get(source_id)

    def all_sources(self) -> list[RegisteredSource]:
        """Return all registered sources in deterministic insertion order."""
        return list(self.sources_by_id.values())


class TrackedSearchTool:
    """AsyncTavilyClient wrapper with query caching, URL deduplication, and hard budget caps."""

    def __init__(
        self,
        registry: SourceRegistry,
        api_key: str = "",
        timeout_sec: float = 12.0,
        default_max_results: int = 5,
        client: Any | None = None,
    ) -> None:
        self.registry = registry
        self.timeout_sec = timeout_sec
        self.default_max_results = default_max_results
        self._client = client if client is not None else AsyncTavilyClient(api_key=api_key)

    async def search(self, query: str, max_results: int | None = None) -> str:
        """Execute a budgeted web search, returning formatted [SRC-XX] blocks."""
        norm_query = self.registry.normalize_query(query)
        if not norm_query:
            return "SEARCH_ERROR: Empty search query."

        if norm_query in self.registry.query_cache:
            return self.registry.query_cache[norm_query]

        if self.registry.calls_made >= self.registry.max_calls:
            return SEARCH_BUDGET_EXHAUSTED_MSG

        self.registry.calls_made += 1
        limit = max_results if max_results is not None else self.default_max_results

        try:
            response = await asyncio.wait_for(
                self._client.search(query=query, max_results=limit),
                timeout=self.timeout_sec,
            )
        except TimeoutError:
            logger.warning("Tavily search timed out after %.1fs for query=%r", self.timeout_sec, query)
            return f"SEARCH_ERROR: Timed out after {self.timeout_sec:.1f}s."
        except Exception as exc:  # noqa: BLE001
            logger.warning("Tavily search failed for query=%r: %s", query, exc)
            return f"SEARCH_ERROR: {type(exc).__name__}: {str(exc)[:180]}"

        raw_results = response.get("results", []) if isinstance(response, dict) else []
        blocks: list[str] = []
        for item in raw_results:
            url = str(item.get("url", "")).strip()
            if not url:
                continue
            title = str(item.get("title", "Untitled"))
            snippet = str(item.get("content") or item.get("snippet") or "")
            src = self.registry.register(
                url=url,
                title=title,
                snippet=snippet,
                query_used=query,
            )
            blocks.append(
                f"[{src.source_id}] {src.title}\n"
                f"URL: {src.canonical_url}\n"
                f"Summary: {src.snippet}"
            )

        rendered = (
            "\n\n".join(blocks)
            if blocks
            else "NO_RESULTS_FOUND: No public results returned for this query."
        )
        self.registry.query_cache[norm_query] = rendered
        return rendered
