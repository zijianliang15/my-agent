"""Configuration and LLM client factory.

Priority (highest to lowest):
1. Environment variables (AGENT_*, OPENAI_*, ANTHROPIC_*)
2. Fixed config file
3. Built-in defaults
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .llm.anthropic_client import AnthropicClient
from .llm.base import LLMClient
from .llm.openai_client import OpenAIClient

DEFAULT_CONFIG: dict[str, Any] = {
    "provider": "openai",
    "model": "gpt-4o",
    "api_key": None,
    "base_url": None,
    "max_context_window": None,
}


class Config:
    """Application configuration loaded from env vars and a fixed config file."""

    def __init__(self, config_path: str | Path | None = None) -> None:
        # 1. Start with built-in defaults
        self._data = dict(DEFAULT_CONFIG)

        # 2. Load from config file (if exists)
        file_data = self._load_config_file(config_path)
        if file_data:
            self._data.update(file_data)

        # 3. Override with environment variables (highest priority)
        self._apply_env_overrides()

    def _load_config_file(self, config_path: str | Path | None = None) -> dict[str, Any] | None:
        """Find and load the config file. Returns None if not found."""
        paths_to_try: list[Path] = []

        if config_path:
            paths_to_try.append(Path(config_path))
        else:
            # Search order: AGENT_CONFIG env -> ./config.json -> ~/.config/my-agent/config.json
            agent_config_env = os.environ.get("AGENT_CONFIG")
            if agent_config_env:
                paths_to_try.append(Path(agent_config_env))

            paths_to_try.append(Path("config.json").resolve())
            paths_to_try.append(
                Path.home() / ".config" / "my-agent" / "config.json"
            )

        for path in paths_to_try:
            if path.exists():
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    return data if isinstance(data, dict) else None
                except (json.JSONDecodeError, OSError):
                    continue
        return None

    def _apply_env_overrides(self) -> None:
        """Override config values with environment variables."""
        if os.environ.get("AGENT_PROVIDER"):
            self._data["provider"] = os.environ["AGENT_PROVIDER"].lower()
        if os.environ.get("AGENT_MODEL"):
            self._data["model"] = os.environ["AGENT_MODEL"]
        if os.environ.get("AGENT_API_KEY"):
            self._data["api_key"] = os.environ["AGENT_API_KEY"]
        if os.environ.get("AGENT_BASE_URL"):
            self._data["base_url"] = os.environ["AGENT_BASE_URL"]
        if os.environ.get("AGENT_MAX_CONTEXT_WINDOW"):
            try:
                self._data["max_context_window"] = int(os.environ["AGENT_MAX_CONTEXT_WINDOW"])
            except ValueError:
                pass
        if os.environ.get("FIRECRAWL_API_KEY"):
            self._data["firecrawl_api_key"] = os.environ["FIRECRAWL_API_KEY"]

        # Fallback to provider-specific env vars for api_key
        if not self._data.get("api_key"):
            self._data["api_key"] = (
                os.environ.get("OPENAI_API_KEY")
                or os.environ.get("ANTHROPIC_API_KEY")
                or None
            )

        # Fallback to OPENAI_BASE_URL for base_url
        if not self._data.get("base_url"):
            self._data["base_url"] = os.environ.get("OPENAI_BASE_URL") or None

    @property
    def provider(self) -> str:
        return self._data.get("provider", "openai")

    @provider.setter
    def provider(self, value: str) -> None:
        self._data["provider"] = value

    @property
    def model(self) -> str:
        return self._data.get("model", "gpt-4o")

    @model.setter
    def model(self, value: str) -> None:
        self._data["model"] = value

    @property
    def api_key(self) -> str | None:
        return self._data.get("api_key")

    @api_key.setter
    def api_key(self, value: str | None) -> None:
        self._data["api_key"] = value

    @property
    def base_url(self) -> str | None:
        return self._data.get("base_url")

    @base_url.setter
    def base_url(self, value: str | None) -> None:
        self._data["base_url"] = value

    @property
    def max_context_window(self) -> int | None:
        val = self._data.get("max_context_window")
        return int(val) if val is not None else None

    @max_context_window.setter
    def max_context_window(self, value: int | None) -> None:
        self._data["max_context_window"] = value

    @property
    def firecrawl_api_key(self) -> str | None:
        return self._data.get("firecrawl_api_key")

    @firecrawl_api_key.setter
    def firecrawl_api_key(self, value: str | None) -> None:
        self._data["firecrawl_api_key"] = value

    def create_llm(self) -> LLMClient:
        """Factory method to create the appropriate LLM client."""
        if self.provider == "anthropic":
            return AnthropicClient(
                model=self.model,
                api_key=self.api_key,
                base_url=self.base_url,
            )
        # Default to OpenAI-compatible
        return OpenAIClient(
            model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
        )
