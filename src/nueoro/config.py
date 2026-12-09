"""Settings read from the environment (and an optional .env file)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(RuntimeError):
    """Raised at startup when a required setting is missing."""


LOCAL_HOSTS = ("localhost", "127.0.0.1", "0.0.0.0", "[::1]", "host.docker.internal")


class Settings(BaseSettings):
    # env_ignore_empty: a blank line like `LLM_EFFORT=` means "use the default", not "".
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    # "anthropic": native Anthropic API. "openai_compat": any OpenAI-compatible Chat Completions
    # endpoint (OpenAI, Gemini, DeepSeek, Qwen, Mistral, OpenRouter, Together, vLLM, Ollama...).
    # "fake": offline, returns the source text unchanged.
    llm_provider: Literal["anthropic", "openai_compat", "fake"] = "fake"
    llm_model: str = "fake-model"
    # Thinking/reasoning effort, sent only when set (Anthropic: output_config.effort;
    # OpenAI-compatible: reasoning_effort). Leave empty for servers that do not support it.
    llm_effort: Literal["low", "medium", "high"] | None = None

    # Generic key, used by any provider; provider-specific variables are also read.
    llm_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None

    # OpenAI-compatible endpoint, e.g. https://api.openai.com/v1 or http://localhost:8000/v1
    llm_base_url: str = "https://api.openai.com/v1"
    # How to ask for JSON: "json_schema" (strict structured outputs), "json_object" (JSON mode),
    # or "prompt" (schema in the prompt only, for servers with neither).
    llm_json_mode: Literal["json_schema", "json_object", "prompt"] = "json_schema"
    llm_timeout_s: float = 300.0

    price_in_per_mtok: float = 0.0
    price_out_per_mtok: float = 0.0

    concurrency: int = 4
    token_budget: int = 3000
    heading_level: int = 2
    max_key_terms: int = 15
    readability_tolerance: float = 5.0
    max_upload_mb: int = 50
    max_retries: int = 2
    data_dir: Path = Path("data")

    def api_key(self) -> str | None:
        """The key for the configured provider: LLM_API_KEY, else the provider's own variable."""
        specific = {"anthropic": self.anthropic_api_key, "openai_compat": self.openai_api_key}
        for k in (self.llm_api_key, specific.get(self.llm_provider)):
            if k is not None and k.get_secret_value():
                return k.get_secret_value()
        return None

    @property
    def base_url_is_local(self) -> bool:
        from urllib.parse import urlparse

        return (urlparse(self.llm_base_url).hostname or "") in {h.strip("[]") for h in LOCAL_HOSTS}

    @model_validator(mode="after")
    def _check_keys(self) -> Settings:
        if self.llm_provider == "anthropic" and not self.api_key() and not _has_anthropic_login():
            raise ConfigError(
                "Missing environment variable LLM_API_KEY or ANTHROPIC_API_KEY "
                "(needed for LLM_PROVIDER=anthropic); or sign in with `ant auth login`"
            )
        if (
            self.llm_provider == "openai_compat"
            and not self.api_key()
            and not self.base_url_is_local
        ):
            raise ConfigError(
                f"Missing environment variable LLM_API_KEY or OPENAI_API_KEY (needed for "
                f"LLM_PROVIDER=openai_compat at {self.llm_base_url}). Local servers need no key."
            )
        if self.llm_provider != "fake" and self.llm_model == "fake-model":
            raise ConfigError(f"Set LLM_MODEL for LLM_PROVIDER={self.llm_provider}")
        return self

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "nueoro.db"

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        return (
            tokens_in * self.price_in_per_mtok + tokens_out * self.price_out_per_mtok
        ) / 1_000_000


def _has_anthropic_login() -> bool:
    """The Anthropic SDK also accepts ANTHROPIC_AUTH_TOKEN or an `ant auth login` profile."""
    import os

    if os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    cfg = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "anthropic"
    return cfg.is_dir() and any(cfg.iterdir())


class RedactSecrets:
    """Logging filter that removes API keys from every record (R13.4)."""

    def __init__(self, secrets: list[str]):
        self.secrets = [x for x in secrets if x and len(x) >= 8]

    def filter(self, record) -> bool:
        if self.secrets:
            msg = record.getMessage()
            for x in self.secrets:
                msg = msg.replace(x, "[redacted]")
            record.msg, record.args = msg, None
        return True


def install_log_redaction(settings: Settings) -> None:
    import logging
    import os

    secrets = [os.environ.get("ANTHROPIC_AUTH_TOKEN", "")]
    for k in (settings.llm_api_key, settings.anthropic_api_key, settings.openai_api_key):
        if k is not None:
            secrets.append(k.get_secret_value())
    f = RedactSecrets(secrets)
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig()
    for h in root.handlers:
        h.addFilter(f)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    install_log_redaction(s)
    return s
