"""Model context window configurations."""

from __future__ import annotations

# Mapping of provider -> model_name -> context_window
MODEL_CONTEXT_WINDOWS: dict[str, dict[str, int]] = {
    "openai": {
        "gpt-4o": 128000,
        "gpt-4o-mini": 128000,
        "gpt-4-turbo": 128000,
        "gpt-4": 8192,
        "gpt-3.5-turbo": 16385,
    },
    "anthropic": {
        "claude-3-5-sonnet-20241022": 200000,
        "claude-3-5-sonnet": 200000,
        "claude-3-5-haiku-20241022": 200000,
        "claude-3-5-haiku": 200000,
        "claude-3-opus-20240229": 200000,
        "claude-3-opus": 200000,
        "claude-3-sonnet-20240229": 200000,
        "claude-3-sonnet": 200000,
        "claude-3-haiku-20240307": 200000,
        "claude-3-haiku": 200000,
    },
}

# Provider-agnostic fallback mapping (checked if provider-specific not found)
MODEL_FALLBACK_WINDOWS: dict[str, int] = {
    "gpt-4o": 128000,
    "gpt-4o-mini": 128000,
    "gpt-4-turbo": 128000,
    "gpt-4": 8192,
    "gpt-3.5-turbo": 16385,
    "claude-3-5-sonnet-20241022": 200000,
    "claude-3-5-sonnet": 200000,
    "claude-3-5-haiku": 200000,
    "claude-3-opus": 200000,
    "claude-3-sonnet": 200000,
    "claude-3-haiku": 200000,
    "deepseek-chat": 64000,
    "deepseek-reasoner": 64000,
    "deepseek-coder": 64000,
    "qwen-max": 32768,
    "qwen-plus": 131072,
    "qwen-turbo": 131072,
    "qwen2.5-72b-instruct": 131072,
}

DEFAULT_CONTEXT_WINDOW = 8000


def get_model_context_window(
    provider: str,
    model: str,
    override: int | None = None,
) -> int:
    """Get the maximum context window for a given provider and model.

    Args:
        provider: LLM provider name (e.g. "openai", "anthropic").
        model: Model name (e.g. "gpt-4o", "claude-3-5-sonnet").
        override: Optional user-configured override value.

    Returns:
        Context window size in tokens.
    """
    if override is not None and override > 0:
        return override

    # Try provider-specific mapping first
    provider_map = MODEL_CONTEXT_WINDOWS.get(provider.lower(), {})
    if model in provider_map:
        return provider_map[model]

    # Try fallback mapping
    if model in MODEL_FALLBACK_WINDOWS:
        return MODEL_FALLBACK_WINDOWS[model]

    # Partial match for model prefixes (e.g. "gpt-4o-2024-08-06" -> "gpt-4o")
    for key, value in MODEL_FALLBACK_WINDOWS.items():
        if model.startswith(key):
            return value

    for key, value in provider_map.items():
        if model.startswith(key):
            return value

    return DEFAULT_CONTEXT_WINDOW
