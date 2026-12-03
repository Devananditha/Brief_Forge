"""Tiered LiteLLM gateway with role routing, retry/fallback, and token accounting."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

import litellm
from pydantic import BaseModel, Field, ValidationError

litellm.drop_params = True

from briefforge.api.schemas import ExecutiveBrief
from configs.settings import Settings

logger = logging.getLogger(__name__)

ModelRole = Literal["planner", "worker", "synthesizer"]
WorkerTrack = Literal["news_financials", "product_stack", "pain_points"]
T = TypeVar("T", bound=BaseModel)

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)


class PlannedTask(BaseModel):
    """Single research track task produced by the planner."""

    worker_track: WorkerTrack
    task_description: str = Field(..., min_length=5, max_length=300)


class TodoPlan(BaseModel):
    """Structured 3-track research plan."""

    tasks: list[PlannedTask] = Field(..., min_length=3, max_length=3)


class WorkerStepOutput(BaseModel):
    """Structured output for each worker reasoning turn."""

    search_queries: list[str] = Field(default_factory=list, max_length=2)
    distilled_markdown: str | None = None


@dataclass
class RunTokenTracker:
    """Cumulative token and cost telemetry for a single brief run."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    calls: int = 0
    fallback_calls: int = 0

    def record(self, response: Any, model: str, used_fallback: bool = False) -> None:
        """Accumulate usage and estimated cost from a LiteLLM response."""
        self.calls += 1
        if used_fallback:
            self.fallback_calls += 1

        usage = getattr(response, "usage", None)
        if usage is None and isinstance(response, dict):
            usage = response.get("usage")

        if usage is not None:
            p_tok = (
                usage.get("prompt_tokens", 0)
                if isinstance(usage, dict)
                else getattr(usage, "prompt_tokens", 0)
            )
            c_tok = (
                usage.get("completion_tokens", 0)
                if isinstance(usage, dict)
                else getattr(usage, "completion_tokens", 0)
            )
            self.prompt_tokens += int(p_tok or 0)
            self.completion_tokens += int(c_tok or 0)

        try:
            cost = litellm.completion_cost(completion_response=response, model=model)
            self.estimated_cost_usd += float(cost or 0.0)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Unable to compute completion cost for %s: %s", model, exc)


def strip_json_fences(raw_text: str) -> str:
    """Deterministically strip markdown code fences around JSON payloads."""
    text = raw_text.strip()
    match = _FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return text


def parse_structured_output(raw_text: str, model_cls: type[T]) -> T:
    """Strip markdown fences and validate raw JSON text against a Pydantic model."""
    cleaned = strip_json_fences(raw_text)
    try:
        return model_cls.model_validate_json(cleaned)
    except ValidationError:
        parsed = json.loads(cleaned, strict=False)
        return model_cls.model_validate(parsed)


def _extract_content(response: Any) -> str:
    """Extract assistant message text from a LiteLLM response object or dict."""
    choices = response.get("choices") if isinstance(response, dict) else getattr(response, "choices", None)
    if not choices:
        raise ValueError("LLM response contained no choices.")
    first = choices[0]
    message = first.get("message") if isinstance(first, dict) else getattr(first, "message", None)
    if message is None:
        raise ValueError("LLM response choice contained no message.")
    content = message.get("content") if isinstance(message, dict) else getattr(message, "content", None)
    if not isinstance(content, str):
        raise TypeError("LLM response message content is empty or non-string.")
    return content


def _is_transient_error(exc: Exception) -> bool:
    """Return True if the exception represents a rate-limit, timeout, or transient 5xx error."""
    transient_types = (
        TimeoutError,
        asyncio.TimeoutError,
        getattr(litellm, "RateLimitError", Exception),
        getattr(litellm, "ServiceUnavailableError", Exception),
        getattr(litellm, "Timeout", Exception),
        getattr(litellm, "APIConnectionError", Exception),
    )
    if isinstance(exc, transient_types):
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code in (429, 502, 503, 504):
        return True
    msg = str(exc).lower()
    return any(token in msg for token in ("rate limit", "rate_limit", "429", "503", "timeout"))


def _is_provider_format_failure(exc: Exception) -> bool:
    """Return True if a provider rejected structured output or Harmony tool tokens."""
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "tool choice is none",
            "tool_use_failed",
            "json_validate_failed",
        )
    )


def _provider_prefix(model: str) -> str:
    return model.split("/", 1)[0].lower() if "/" in model else ""


def _is_quota_or_tpm_limit(exc: Exception) -> bool:
    """Return True when a 429 error indicates a minute/quota cap that won't clear in 1-2s."""
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "tokens per minute",
            "(tpm)",
            "requests per minute",
            "(rpm)",
            "try again in",
            "quota",
        )
    )


class TieredLLMGateway:
    """Role-routed LiteLLM gateway with exponential backoff, fallback, and Pydantic parsing."""

    def __init__(
        self,
        settings: Settings,
        tracker: RunTokenTracker | None = None,
        retry_delays: tuple[float, ...] = (1.0,),
        api_key_overrides: dict[str, str] | None = None,
    ) -> None:
        self.settings = settings
        self.tracker = tracker if tracker is not None else RunTokenTracker()
        self.retry_delays = retry_delays
        self.api_key_overrides: dict[str, str] = {
            k.strip().lower(): v.strip()
            for k, v in (api_key_overrides or {}).items()
            if k.strip() and v and v.strip()
        }

    def with_overrides(
        self,
        api_key_overrides: dict[str, str],
        tracker: RunTokenTracker | None = None,
    ) -> TieredLLMGateway:
        """Return a request-scoped clone whose model routing matches the supplied BYOK keys."""
        cleaned = {
            k.strip().lower(): v.strip()
            for k, v in api_key_overrides.items()
            if k.strip() and v and v.strip()
        }
        has_gemini = "gemini" in cleaned
        has_groq = "groq" in cleaned
        has_openai = "openai" in cleaned

        update: dict[str, str] = {}
        if has_gemini and has_groq:
            update = {}
        elif has_gemini:
            gemini_model = (
                self.settings.planner_model
                if _provider_prefix(self.settings.planner_model) == "gemini"
                else "gemini/gemini-3.5-flash-lite"
            )
            update = {
                "planner_model": gemini_model,
                "planner_fallback_model": gemini_model,
                "worker_model": gemini_model,
                "worker_fallback_model": gemini_model,
                "fallback_model": gemini_model,
            }
        elif has_groq:
            update = {
                "planner_model": "groq/openai/gpt-oss-120b",
                "planner_fallback_model": "groq/openai/gpt-oss-20b",
                "worker_model": "groq/openai/gpt-oss-20b",
                "worker_fallback_model": "groq/openai/gpt-oss-120b",
                "fallback_model": "groq/openai/gpt-oss-120b",
            }
        elif has_openai:
            update = {
                "planner_model": "openai/gpt-4o-mini",
                "planner_fallback_model": "openai/gpt-4o-mini",
                "worker_model": "openai/gpt-4o-mini",
                "worker_fallback_model": "openai/gpt-4o-mini",
                "fallback_model": "openai/gpt-4o-mini",
            }

        scoped_settings = self.settings.model_copy(update=update)
        return TieredLLMGateway(
            settings=scoped_settings,
            tracker=tracker if tracker is not None else RunTokenTracker(),
            retry_delays=self.retry_delays,
            api_key_overrides=cleaned,
        )

    def model_for_role(self, role: ModelRole) -> str:
        """Resolve the primary LiteLLM model identifier for a logical role."""
        if role in ("planner", "synthesizer"):
            return self.settings.planner_model
        if role == "worker":
            return self.settings.worker_model
        raise ValueError(f"Unknown model role: {role}")

    def candidate_models_for_role(self, role: ModelRole) -> list[str]:
        """Build a deduplicated ordered candidate chain for symmetric failover."""
        if role in ("planner", "synthesizer"):
            raw = [
                self.settings.planner_model,
                self.settings.planner_fallback_model,
                self.settings.worker_model,
            ]
        elif role == "worker":
            raw = [
                self.settings.worker_model,
                self.settings.worker_fallback_model,
                self.settings.planner_fallback_model,
            ]
        else:
            raise ValueError(f"Unknown model role: {role}")

        seen: set[str] = set()
        candidates: list[str] = []
        for model in raw:
            cleaned = model.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                candidates.append(cleaned)
        return candidates

    def _api_key_for_model(self, model: str) -> str | None:
        """Resolve the configured provider API key from request overrides or Settings."""
        lower = model.lower()
        provider = "openai" if lower.startswith("gpt-") else _provider_prefix(lower)
        if self.api_key_overrides:
            return self.api_key_overrides.get(provider)
        if provider == "gemini":
            return self.settings.gemini_api_key or None
        if provider == "groq":
            return self.settings.groq_api_key or None
        if provider == "openai":
            return self.settings.openai_api_key or None
        return None

    async def _acompletion(
        self,
        model: str,
        messages: list[dict[str, str]],
        response_format: dict[str, Any] | None = None,
        temperature: float = 0.2,
    ) -> Any:
        """Invoke litellm.acompletion with configured timeout and provider API key."""
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "timeout": self.settings.tool_timeout_sec,
        }
        api_key = self._api_key_for_model(model)
        if api_key is not None:
            kwargs["api_key"] = api_key
        if response_format is not None:
            kwargs["response_format"] = response_format
        return await litellm.acompletion(**kwargs)

    async def call_role(
        self,
        role: ModelRole,
        messages: list[dict[str, str]],
        response_format: dict[str, Any] | None = None,
        temperature: float = 0.2,
    ) -> tuple[str, str]:
        """Call ordered candidate models for `role`, retrying primary briefly before failing over."""
        candidates = self.candidate_models_for_role(role)
        last_exc: Exception | None = None

        for idx, model in enumerate(candidates):
            is_primary = idx == 0
            has_next = idx < len(candidates) - 1
            delays = self.retry_delays if is_primary else ()
            max_attempts = 1 + len(delays)

            for attempt in range(max_attempts):
                try:
                    response = await self._acompletion(
                        model=model,
                        messages=messages,
                        response_format=response_format,
                        temperature=temperature,
                    )
                    self.tracker.record(response, model=model, used_fallback=not is_primary)
                    return _extract_content(response), model
                except Exception as exc:
                    last_exc = exc
                    if _is_provider_format_failure(exc) and has_next:
                        logger.warning(
                            "Provider format/tool rejection on %s (%s); failing over to %s: %s",
                            role,
                            model,
                            candidates[idx + 1],
                            exc,
                        )
                        break
                    if not _is_transient_error(exc):
                        raise
                    logger.warning(
                        "Transient error on %s (%s) attempt %d/%d: %s",
                        role,
                        model,
                        attempt + 1,
                        max_attempts,
                        exc,
                    )
                    if (
                        has_next
                        and _is_quota_or_tpm_limit(exc)
                        and _provider_prefix(candidates[idx + 1]) != _provider_prefix(model)
                    ):
                        logger.warning(
                            "Rate/TPM limit on %s (%s); failing over immediately to %s.",
                            role,
                            model,
                            candidates[idx + 1],
                        )
                        break
                    if attempt < len(delays):
                        await asyncio.sleep(delays[attempt])
                    elif has_next:
                        logger.warning(
                            "Failing over %s from %s to %s.",
                            role,
                            model,
                            candidates[idx + 1],
                        )

        assert last_exc is not None
        raise last_exc

    async def generate_plan(self, messages: list[dict[str, str]]) -> TodoPlan:
        """Generate a structured 3-track TodoPlan using the planner model."""
        raw, _ = await self.call_role(
            role="planner",
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.1,
        )
        return parse_structured_output(raw, TodoPlan)

    async def complete_worker_step(self, messages: list[dict[str, str]]) -> WorkerStepOutput:
        """Execute one worker reasoning turn with 1 JSON repair pass if needed."""
        raw, _ = await self.call_role(
            role="worker",
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        try:
            return parse_structured_output(raw, WorkerStepOutput)
        except (ValidationError, ValueError) as first_err:
            logger.warning("Worker JSON validation failed, running 1 repair pass: %s", first_err)
            repair_messages = [
                *messages,
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        f"Your previous output failed JSON validation ({first_err}). "
                        "Return ONLY valid escaped JSON matching "
                        '{"search_queries": ["..."], "distilled_markdown": "..."}.'
                    ),
                },
            ]
            repaired_raw, _ = await self.call_role(
                role="worker",
                messages=repair_messages,
                response_format={"type": "json_object"},
                temperature=0.0,
            )
            return parse_structured_output(repaired_raw, WorkerStepOutput)

    async def generate_structured_brief(self, messages: list[dict[str, str]]) -> ExecutiveBrief:
        """Synthesize an ExecutiveBrief with JSON fence stripping and 1 repair pass."""
        schema_hint = json.dumps(ExecutiveBrief.model_json_schema())
        raw, _ = await self.call_role(
            role="synthesizer",
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        try:
            return parse_structured_output(raw, ExecutiveBrief)
        except (ValidationError, ValueError) as first_err:
            logger.warning("Brief validation failed, running 1 repair pass: %s", first_err)
            repair_messages = [
                *messages,
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        "Your previous JSON failed Pydantic validation with error:\n"
                        f"{first_err}\n\n"
                        "Return ONLY valid JSON conforming strictly to this schema:\n"
                        f"{schema_hint}"
                    ),
                },
            ]
            repaired_raw, _ = await self.call_role(
                role="synthesizer",
                messages=repair_messages,
                response_format={"type": "json_object"},
                temperature=0.0,
            )
            return parse_structured_output(repaired_raw, ExecutiveBrief)
