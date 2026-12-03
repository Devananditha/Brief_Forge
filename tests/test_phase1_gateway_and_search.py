"""Phase 1 offline verification tests for SourceRegistry, TrackedSearchTool, and TieredLLMGateway."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import litellm
import pytest

from briefforge.api.schemas import ExecutiveBrief
from briefforge.llm.gateway import (
    RunTokenTracker,
    TieredLLMGateway,
    TodoPlan,
    WorkerStepOutput,
    strip_json_fences,
)
from briefforge.tools.web_search import (
    SourceRegistry,
    TrackedSearchTool,
    canonicalize_url,
)
from configs.settings import Settings


class FakeTavilyClient:
    """Offline mock for AsyncTavilyClient."""

    def __init__(self, responses: list[dict] | None = None) -> None:
        self.responses = responses or []
        self.calls: list[dict] = []

    async def search(self, query: str, max_results: int = 5) -> dict:
        self.calls.append({"query": query, "max_results": max_results})
        idx = len(self.calls) - 1
        if idx < len(self.responses):
            return self.responses[idx]
        return {"results": []}


def test_canonicalize_url_strips_utm_and_deduplicates_src_id() -> None:
    url_a = "  HTTPS://Example.COM/blog/launch?utm_source=linkedin&id=42&UTM_MEDIUM=cpc#top  "
    url_b = "https://example.com/blog/launch?id=42&utm_campaign=q4"

    canon_a = canonicalize_url(url_a)
    canon_b = canonicalize_url(url_b)

    assert canon_a == "https://example.com/blog/launch?id=42"
    assert canon_b == canon_a

    registry = SourceRegistry()
    src_1 = registry.register(url=url_a, title="Launch Post", snippet="Details about launch.")
    src_2 = registry.register(url=url_b, title="Launch Post Duplicate", snippet="Duplicate.")
    src_3 = registry.register(
        url="https://example.com/pricing",
        title="Pricing",
        snippet="Enterprise tier.",
    )

    assert src_1.source_id == "SRC-01"
    assert src_2.source_id == "SRC-01"
    assert src_3.source_id == "SRC-02"
    assert len(registry.sources_by_id) == 2


@pytest.mark.asyncio
async def test_duplicate_normalized_query_hits_cache_without_incrementing_calls() -> None:
    fake_client = FakeTavilyClient(
        responses=[
            {
                "results": [
                    {
                        "url": "https://acme.io/news?utm_source=google",
                        "title": "Acme Raises Series B",
                        "content": "Acme raised $30M in Series B funding.",
                    }
                ]
            }
        ]
    )
    registry = SourceRegistry(max_calls=9)
    tool = TrackedSearchTool(registry=registry, client=fake_client)

    first = await tool.search("Acme Corp   Series B  news")
    second = await tool.search("  acme corp series b news ")

    assert "[SRC-01] Acme Raises Series B" in first
    assert "URL: https://acme.io/news" in first
    assert second == first
    assert registry.calls_made == 1
    assert len(fake_client.calls) == 1


@pytest.mark.asyncio
async def test_exceeding_max_calls_returns_budget_exhausted_without_calling_tavily() -> None:
    fake_client = FakeTavilyClient(
        responses=[
            {
                "results": [
                    {
                        "url": f"https://example.com/item-{i}",
                        "title": f"Item {i}",
                        "content": f"Snippet {i}",
                    }
                ]
            }
            for i in range(3)
        ]
    )
    registry = SourceRegistry(max_calls=2)
    tool = TrackedSearchTool(registry=registry, client=fake_client)

    out_1 = await tool.search("query one")
    out_2 = await tool.search("query two")
    out_3 = await tool.search("query three")

    assert "[SRC-01]" in out_1
    assert "[SRC-02]" in out_2
    assert out_3.startswith("SEARCH_BUDGET_EXHAUSTED")
    assert registry.calls_made == 2
    assert len(fake_client.calls) == 2


@pytest.mark.asyncio
async def test_gateway_falls_back_cleanly_on_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PLANNER_FALLBACK_MODEL", raising=False)
    settings = Settings(
        _env_file=None,
        planner_model="gemini/gemini-2.5-flash",
        worker_model="groq/llama-3.3-70b-versatile",
        fallback_model="gemini/gemini-2.5-flash-lite",
    )
    tracker = RunTokenTracker()
    gateway = TieredLLMGateway(settings=settings, tracker=tracker, retry_delays=(0.0, 0.0))

    valid_plan_json = """```json
    {
      "tasks": [
        {"worker_track": "news_financials", "task_description": "Research recent funding and news."},
        {"worker_track": "product_stack", "task_description": "Research product and tech stack."},
        {"worker_track": "pain_points", "task_description": "Research operational pain points."}
      ]
    }
    ```"""

    fallback_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=valid_plan_json))],
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=45),
    )

    rate_limit_err = litellm.RateLimitError(
        message="429 Too Many Requests",
        llm_provider="gemini",
        model=settings.planner_model,
    )

    mock_acompletion = AsyncMock(
        side_effect=[rate_limit_err, rate_limit_err, rate_limit_err, fallback_response]
    )

    with patch("litellm.acompletion", mock_acompletion):
        plan = await gateway.generate_plan([{"role": "user", "content": "Plan research"}])

    assert isinstance(plan, TodoPlan)
    assert len(plan.tasks) == 3
    assert [t.worker_track for t in plan.tasks] == [
        "news_financials",
        "product_stack",
        "pain_points",
    ]
    assert mock_acompletion.call_count == 4
    assert mock_acompletion.call_args_list[-1].kwargs["model"] == settings.fallback_model
    assert tracker.prompt_tokens == 120
    assert tracker.completion_tokens == 45
    assert tracker.calls == 1
    assert tracker.fallback_calls == 1


@pytest.mark.asyncio
async def test_gateway_worker_step_parses_structured_output() -> None:
    settings = Settings()
    gateway = TieredLLMGateway(settings=settings, retry_delays=(0.0,))
    worker_json = '{"search_queries": ["Acme Corp engineering blog"], "distilled_markdown": null}'
    mock_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=worker_json))],
        usage=SimpleNamespace(prompt_tokens=50, completion_tokens=20),
    )

    with patch("litellm.acompletion", AsyncMock(return_value=mock_response)) as mock_call:
        step = await gateway.complete_worker_step([{"role": "user", "content": "Next step"}])

    assert isinstance(step, WorkerStepOutput)
    assert step.search_queries == ["Acme Corp engineering blog"]
    assert step.distilled_markdown is None
    assert mock_call.call_args.kwargs["model"] == settings.worker_model
    assert strip_json_fences('```json\n{"a": 1}\n```') == '{"a": 1}'


@pytest.mark.asyncio
async def test_gateway_fails_over_immediately_on_cross_provider_tpm_limit() -> None:
    settings = Settings(
        planner_model="gemini/gemini-3.5-flash-lite",
        worker_model="groq/openai/gpt-oss-20b",
        fallback_model="gemini/gemini-3.5-flash-lite",
    )
    tracker = RunTokenTracker()
    gateway = TieredLLMGateway(settings=settings, tracker=tracker, retry_delays=(0.8, 1.6))

    tpm_err = litellm.RateLimitError(
        message="Rate limit reached on tokens per minute (TPM): Limit 8000",
        llm_provider="groq",
        model=settings.worker_model,
    )
    fallback_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"search_queries": ["Acme news"], "distilled_markdown": null}'
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=80, completion_tokens=20),
    )
    mock_acompletion = AsyncMock(side_effect=[tpm_err, fallback_response])

    with patch("litellm.acompletion", mock_acompletion):
        step = await gateway.complete_worker_step([{"role": "user", "content": "Next step"}])

    assert step.search_queries == ["Acme news"]
    assert mock_acompletion.call_count == 2
    assert mock_acompletion.call_args_list[0].kwargs["model"] == settings.worker_model
    assert mock_acompletion.call_args_list[1].kwargs["model"] == settings.fallback_model
    assert tracker.fallback_calls == 1


@pytest.mark.asyncio
async def test_gateway_symmetric_cross_provider_failover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PLANNER_FALLBACK_MODEL", raising=False)
    monkeypatch.delenv("WORKER_FALLBACK_MODEL", raising=False)

    # Default backwards-compatible role fallbacks when explicit overrides are unset
    default_settings = Settings(
        _env_file=None,
        planner_model="gemini/gemini-3.5-flash-lite",
        worker_model="groq/openai/gpt-oss-20b",
        fallback_model="gemini/gemini-3.5-flash-lite",
    )
    assert default_settings.planner_fallback_model == "groq/openai/gpt-oss-20b"
    assert default_settings.worker_fallback_model == "gemini/gemini-3.5-flash-lite"

    # Explicit symmetric two-way cross-provider failover
    settings = Settings(
        _env_file=None,
        planner_model="gemini/gemini-3.5-flash-lite",
        planner_fallback_model="groq/openai/gpt-oss-120b",
        worker_model="groq/openai/gpt-oss-20b",
        worker_fallback_model="gemini/gemini-3.5-flash-lite",
        fallback_model="groq/openai/gpt-oss-120b",
    )
    tracker = RunTokenTracker()
    gateway = TieredLLMGateway(settings=settings, tracker=tracker, retry_delays=(0.0,))

    assert gateway.candidate_models_for_role("synthesizer") == [
        "gemini/gemini-3.5-flash-lite",
        "groq/openai/gpt-oss-120b",
        "groq/openai/gpt-oss-20b",
    ]
    assert gateway.candidate_models_for_role("worker") == [
        "groq/openai/gpt-oss-20b",
        "gemini/gemini-3.5-flash-lite",
        "groq/openai/gpt-oss-120b",
    ]

    brief_json = """{
      "company_name": "Acme Robotics",
      "goal_mode": "SALES_PITCH",
      "executive_snapshot": "Acme builds warehouse automation.",
      "recent_signals": [{"claim": "Acme raised $30M Series B.", "source_ids": ["SRC-01"]}],
      "product_and_tech_footprint": [],
      "operational_pain_points": [],
      "tailored_action_angles": [
        {"headline": "Angle 1", "rationale": "Pitch rationale 1.", "supporting_source_ids": ["SRC-01"]},
        {"headline": "Angle 2", "rationale": "Pitch rationale 2.", "supporting_source_ids": []}
      ],
      "high_leverage_questions": ["Q1?", "Q2?", "Q3?"],
      "evidence_gaps": [],
      "verified_sources": []
    }"""

    err_503 = litellm.ServiceUnavailableError(
        message="503 UNAVAILABLE",
        llm_provider="gemini",
        model=settings.planner_model,
    )
    synth_fallback_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=brief_json))],
        usage=SimpleNamespace(prompt_tokens=200, completion_tokens=100),
    )

    synth_mock = AsyncMock(side_effect=[err_503, err_503, synth_fallback_resp])
    with patch("litellm.acompletion", synth_mock):
        brief = await gateway.generate_structured_brief([{"role": "user", "content": "Synthesize"}])

    assert isinstance(brief, ExecutiveBrief)
    assert synth_mock.call_count == 3
    assert synth_mock.call_args_list[0].kwargs["model"] == "gemini/gemini-3.5-flash-lite"
    assert synth_mock.call_args_list[1].kwargs["model"] == "gemini/gemini-3.5-flash-lite"
    assert synth_mock.call_args_list[2].kwargs["model"] == "groq/openai/gpt-oss-120b"

    err_429 = litellm.RateLimitError(
        message="429 Too Many Requests",
        llm_provider="groq",
        model=settings.worker_model,
    )
    worker_fallback_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"search_queries": ["Acme news"], "distilled_markdown": null}'
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=60, completion_tokens=25),
    )

    worker_mock = AsyncMock(side_effect=[err_429, err_429, worker_fallback_resp])
    with patch("litellm.acompletion", worker_mock):
        step = await gateway.complete_worker_step([{"role": "user", "content": "Next step"}])

    assert step.search_queries == ["Acme news"]
    assert worker_mock.call_count == 3
    assert worker_mock.call_args_list[0].kwargs["model"] == "groq/openai/gpt-oss-20b"
    assert worker_mock.call_args_list[1].kwargs["model"] == "groq/openai/gpt-oss-20b"
    assert worker_mock.call_args_list[2].kwargs["model"] == "gemini/gemini-3.5-flash-lite"
    assert tracker.fallback_calls == 2


@pytest.mark.asyncio
async def test_gateway_with_overrides_scopes_providers_and_leaves_env_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    env_snapshot = dict(os.environ)

    base_settings = Settings(
        _env_file=None,
        planner_model="gemini/gemini-3.5-flash-lite",
        planner_fallback_model="groq/openai/gpt-oss-120b",
        worker_model="groq/openai/gpt-oss-20b",
        worker_fallback_model="gemini/gemini-3.5-flash-lite",
        fallback_model="groq/openai/gpt-oss-120b",
        gemini_api_key="server-gemini-key",
        groq_api_key="server-groq-key",
    )
    base_gw = TieredLLMGateway(settings=base_settings, retry_delays=(0.0,))

    # 1. Gemini-only override
    gemini_gw = base_gw.with_overrides({"gemini": "byok-gemini-secret"})
    assert gemini_gw.candidate_models_for_role("planner") == ["gemini/gemini-3.5-flash-lite"]
    assert gemini_gw.candidate_models_for_role("worker") == ["gemini/gemini-3.5-flash-lite"]

    worker_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"search_queries": ["Acme news"], "distilled_markdown": null}'
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=30, completion_tokens=15),
    )
    gemini_mock = AsyncMock(return_value=worker_resp)
    with patch("litellm.acompletion", gemini_mock):
        await gemini_gw.complete_worker_step([{"role": "user", "content": "Search"}])
    assert gemini_mock.call_args.kwargs["model"] == "gemini/gemini-3.5-flash-lite"
    assert gemini_mock.call_args.kwargs["api_key"] == "byok-gemini-secret"

    # 2. Groq-only override
    groq_gw = base_gw.with_overrides({"groq": "byok-groq-secret"})
    assert groq_gw.candidate_models_for_role("synthesizer") == [
        "groq/openai/gpt-oss-120b",
        "groq/openai/gpt-oss-20b",
    ]
    assert groq_gw.candidate_models_for_role("worker") == [
        "groq/openai/gpt-oss-20b",
        "groq/openai/gpt-oss-120b",
    ]
    groq_mock = AsyncMock(return_value=worker_resp)
    with patch("litellm.acompletion", groq_mock):
        await groq_gw.complete_worker_step([{"role": "user", "content": "Search"}])
    assert groq_mock.call_args.kwargs["model"] == "groq/openai/gpt-oss-20b"
    assert groq_mock.call_args.kwargs["api_key"] == "byok-groq-secret"

    # Base gateway and os.environ remain completely untouched
    assert base_gw.api_key_overrides == {}
    assert base_gw.candidate_models_for_role("worker")[0] == "groq/openai/gpt-oss-20b"
    assert dict(os.environ) == env_snapshot
