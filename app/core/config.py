"""
core/config.py — Application Configuration
============================================

Uses Pydantic Settings to load all configuration from environment variables
(or a .env file). Every setting has a type annotation and a default value.

Key design choices:
  - Single `Settings` singleton accessed via `get_settings()` — avoids re-parsing
    the environment on every import.
  - Pydantic validates types at startup: a wrong API key format fails fast and
    clearly rather than breaking at runtime mid-request.
  - `model_config = SettingsConfigDict(env_file=".env")` means you can override
    any setting by putting it in a local `.env` file — no code changes needed.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMSettings(BaseSettings):
    """Settings for the LLM client (OpenAI or Ollama)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # The API key. For Ollama, any non-empty string works (e.g. "ollama").
    openai_api_key: str = Field(default="ollama", description="API key (optional for Ollama)")
    # Base URL for OpenAI-compatible providers like Ollama (http://localhost:11434/v1) or vLLM / LocalAI
    openai_base_url: str | None = Field(default=None, description="Custom base URL (e.g. http://localhost:11434/v1 for Ollama)")
    openai_model: str = Field(default="llama3.1", description="Model name (e.g. llama3.1, qwen2.5, gpt-4o-mini)")
    openai_max_tokens: int = Field(default=4096, description="Max tokens per response")
    openai_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    openai_timeout: int = Field(default=120, description="Request timeout in seconds (Ollama can be slower locally)")
    openai_max_retries: int = Field(default=3, description="Max retry attempts")


class DatabaseSettings(BaseSettings):
    """PostgreSQL connection settings."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = Field(
        default="postgresql+asyncpg://agent:agent_password@localhost:5432/ai_agent"
    )
    postgres_host: str = Field(default="localhost")
    postgres_port: int = Field(default=5432)
    postgres_db: str = Field(default="ai_agent")
    postgres_user: str = Field(default="agent")
    postgres_password: str = Field(default="agent_password")


class RedisSettings(BaseSettings):
    """Redis connection settings."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    redis_url: str = Field(default="redis://localhost:6379/0")
    # How long (seconds) a session lives in Redis before eviction.
    # Default: 24 hours.
    redis_session_ttl: int = Field(default=86400)


class AgentSettings(BaseSettings):
    """Controls agent behaviour limits and safety defaults."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Hard upper limit on the number of LLM calls per agent run.
    # Prevents infinite loops if the model keeps calling tools endlessly.
    agent_max_iterations: int = Field(default=20, ge=1, le=100)

    # Wall-clock timeout for a single agent run, in seconds.
    agent_timeout: int = Field(default=300, ge=10)

    # Safety gate: dangerous tools (shell, file deletion…) only load when this
    # is True. False by default — you must explicitly opt in.
    agent_enable_dangerous_tools: bool = Field(default=False)


class AppSettings(BaseSettings):
    """Top-level application settings."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: Literal["development", "production"] = Field(default="development")
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8000)
    app_debug: bool = Field(default=True)
    secret_key: str = Field(default="change-me-in-production")

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO")
    # "json" emits structured JSON — great for log aggregators (Datadog, Loki).
    # "console" emits coloured human-readable output for local dev.
    log_format: Literal["json", "console"] = Field(default="console")

    @field_validator("secret_key")
    @classmethod
    def warn_insecure_key(cls, v: str) -> str:
        if v == "change-me-in-production":
            import warnings
            warnings.warn(
                "SECRET_KEY is using the insecure default. Set it in .env for production.",
                stacklevel=2,
            )
        return v


class Settings(
    AppSettings,
    LLMSettings,
    DatabaseSettings,
    RedisSettings,
    AgentSettings,
):
    """
    Merged settings object.

    Inherits from all sub-settings classes so every setting is accessible
    from a single `settings` instance:

        from app.core.config import get_settings
        settings = get_settings()
        print(settings.openai_model)      # "gpt-4o-mini"
        print(settings.agent_max_iterations)  # 20
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",           # silently ignore unknown env vars
        case_sensitive=False,     # OPENAI_API_KEY == openai_api_key
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return the singleton Settings instance.

    The @lru_cache decorator ensures the .env file is only read once, even if
    get_settings() is called from many modules. This is important for performance
    and for test isolation (tests can clear the cache to inject different settings).

    Usage:
        from app.core.config import get_settings
        s = get_settings()
        print(s.openai_model)
    """
    return Settings()  # type: ignore[call-arg]
