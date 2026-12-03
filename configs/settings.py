"""Typed environment configuration for BriefForge."""

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "BriefForge"
    db_path: Path = Path("briefforge.db")
    allowed_origins: str = "*"

    # LiteLLM model identifiers
    planner_model: str = "gemini/gemini-2.5-flash"
    worker_model: str = "groq/llama-3.3-70b-versatile"
    fallback_model: str = "gemini/gemini-2.5-flash-lite"
    planner_fallback_model: str = ""
    worker_fallback_model: str = ""

    @model_validator(mode="after")
    def _populate_role_fallbacks(self) -> "Settings":
        if not self.planner_fallback_model:
            self.planner_fallback_model = (
                self.fallback_model
                if self.fallback_model and self.fallback_model != self.planner_model
                else self.worker_model
            )
        if not self.worker_fallback_model:
            self.worker_fallback_model = (
                self.fallback_model
                if self.fallback_model and self.fallback_model != self.worker_model
                else self.planner_model
            )
        return self

    # API Keys (loaded from env)
    tavily_api_key: str = ""
    gemini_api_key: str = ""
    groq_api_key: str = ""
    openai_api_key: str = ""

    # Execution bounds (Invariant I-3)
    max_search_calls_per_run: int = 9
    max_worker_turns: int = 3
    worker_summarize_token_threshold: int = 6000
    tool_timeout_sec: float = 12.0
    run_timeout_sec: float = 60.0
    demo_max_briefs_per_ip_per_day: int = 3


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
