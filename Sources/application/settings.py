"""Typed settings with explicit dotenv loading and no network/model side effects."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Environment = Literal["development", "test", "staging", "production"]
Component = Literal["agent", "database", "auth", "dispatcher"]


class ConfigurationError(ValueError):
    """A configuration error containing field names only, never input values."""


class Settings(BaseSettings):
    """Process environment overrides an explicitly selected dotenv file.

    Unknown dotenv keys are allowed because ingestion/evaluation share .env.
    Required service credentials are checked separately with validate_for().
    No settings instance is created at module import time.
    """

    model_config = SettingsConfigDict(
        env_file=None,
        env_file_encoding="utf-8-sig",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
        hide_input_in_errors=True,
    )

    app_env: Environment = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_prefix: Literal["/api/v1"] = "/api/v1"
    cors_allow_origins: tuple[str, ...] = ("http://localhost:5173",)
    health_probe_timeout_seconds: float = Field(default=3.0, gt=0, allow_inf_nan=False)
    health_cache_ttl_seconds: float = Field(default=10.0, gt=0, allow_inf_nan=False)

    generator_provider: Literal["google", "openai", "anthropic"] = "anthropic"
    generator_model: str | None = "claude-haiku-5-5"
    generator_max_tokens: int = Field(default=1024, ge=1)
    generator_reasoning_effort: Literal["none", "low", "medium", "high", "xhigh", "max"] | None = None
    google_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None

    qdrant_url: str | None = Field(default=None, repr=False)
    qdrant_api_key: SecretStr | None = None
    qdrant_host: str = "localhost"
    qdrant_port: int = Field(default=6333, ge=1, le=65535)
    qdrant_timeout: int = Field(default=60, ge=1)
    qdrant_collection: str = Field(
        default="Traffic_Law_Hybrid",
        validation_alias=AliasChoices("QDRANT_COLLECTION", "COLLECTION_NAME"),
        min_length=1,
    )
    embedding_model: str = Field(default="intfloat/multilingual-e5-base", min_length=1)
    enable_reranker: bool = False

    database_url: SecretStr | None = None
    database_pool_size: int = Field(default=5, ge=1)
    supabase_url: str | None = Field(default=None, repr=False)
    supabase_jwt_audience: str = Field(default="authenticated", min_length=1)

    execution_mode: Literal["direct", "cloud_tasks"] = "direct"
    max_active_runs: int = Field(default=5, ge=1, le=5)
    max_active_runs_per_user: int = Field(default=1, ge=1, le=1)
    max_queued_runs: int = Field(default=10, ge=1)
    shutdown_grace_seconds: int = Field(default=8, ge=1)
    run_timeout_seconds: int = Field(default=90, ge=1)
    queue_timeout_seconds: int = Field(default=120, ge=1)
    lease_heartbeat_seconds: int = Field(default=10, ge=1)
    lease_timeout_seconds: int = Field(default=60, ge=1)
    daily_user_run_limit: int = Field(default=10, ge=1)
    daily_demo_run_limit: int = Field(default=20, ge=1)

    cloud_tasks_project: str | None = None
    cloud_tasks_location: str | None = None
    cloud_tasks_queue: str | None = None
    cloud_tasks_worker_audience: str | None = Field(default=None, repr=False)
    cloud_tasks_service_account_email: str | None = None

    @field_validator(
        "google_api_key", "openai_api_key", "anthropic_api_key", "tavily_api_key",
        "qdrant_api_key", "database_url", mode="before",
    )
    @classmethod
    def empty_secret_is_unconfigured(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator(
        "generator_model", "generator_reasoning_effort", "qdrant_url", "supabase_url",
        "cloud_tasks_project", "cloud_tasks_location", "cloud_tasks_queue",
        "cloud_tasks_worker_audience", "cloud_tasks_service_account_email", mode="before",
    )
    @classmethod
    def normalize_optional_text(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("cors_allow_origins")
    @classmethod
    def explicit_origins_only(cls, origins: tuple[str, ...]) -> tuple[str, ...]:
        for origin in origins:
            try:
                parsed = urlsplit(origin)
                valid = (
                    parsed.scheme in {"http", "https"} and parsed.hostname
                    and "*" not in origin and parsed.username is None and parsed.password is None
                    and not parsed.path and not parsed.query and not parsed.fragment
                )
                # Accessing .port also rejects malformed/out-of-range ports.
                parsed.port
            except ValueError:
                valid = False
            if not valid:
                raise ValueError("CORS_ALLOW_ORIGINS requires explicit HTTP(S) origins without paths or credentials")
        return origins

    @model_validator(mode="after")
    def lease_exceeds_heartbeat(self) -> "Settings":
        if self.lease_timeout_seconds <= self.lease_heartbeat_seconds:
            raise ValueError("LEASE_TIMEOUT_SECONDS must exceed LEASE_HEARTBEAT_SECONDS")
        return self

    def validate_for(self, component: Component) -> None:
        """Check selected service inputs only; do not create clients or call APIs."""
        required: dict[str, object]
        if component == "agent":
            key_field = {"google": "google_api_key", "openai": "openai_api_key",
                         "anthropic": "anthropic_api_key"}[self.generator_provider]
            required = {key_field.upper(): getattr(self, key_field)}
            if self.generator_provider == "anthropic":
                required["GENERATOR_MODEL"] = self.generator_model
        elif component == "database":
            required = {"DATABASE_URL": self.database_url}
        elif component == "auth":
            required = {"SUPABASE_URL": self.supabase_url}
        elif component == "dispatcher":
            required = {} if self.execution_mode == "direct" else {
                name.upper(): getattr(self, name) for name in (
                    "cloud_tasks_project", "cloud_tasks_location", "cloud_tasks_queue",
                    "cloud_tasks_worker_audience", "cloud_tasks_service_account_email",
                )
            }
        else:
            raise ConfigurationError("Unknown configuration component")
        missing = [name for name, value in required.items()
                   if value is None or (isinstance(value, SecretStr) and not value.get_secret_value().strip())]
        if missing:
            raise ConfigurationError("Missing configuration: " + ", ".join(missing))


def load_settings(*, env_file: str | Path | None = None) -> Settings:
    """Read process env and, only when requested, a specific UTF-8 dotenv file."""
    if env_file is not None and not Path(env_file).is_file():
        raise ConfigurationError("The requested environment file does not exist")
    return Settings(_env_file=env_file)
