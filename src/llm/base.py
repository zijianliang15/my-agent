"""Base LLM client abstraction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Literal


@dataclass
class ContentChunk:
    """A chunk of text content from the LLM stream."""

    type: Literal["content"] = "content"
    content: str = ""


@dataclass
class ToolCallChunk:
    """A tool call emitted by the LLM."""

    type: Literal["tool_call"] = "tool_call"
    id: str = ""
    name: str = ""
    arguments: str = ""  # JSON string


@dataclass
class UsageInfo:
    """Token usage information from an LLM response."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


StreamChunk = ContentChunk | ToolCallChunk


class LLMClient(ABC):
    """Abstract base class for LLM clients."""

    def __init__(self, model: str, api_key: str | None = None, base_url: str | None = None) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.reasoning_content: str | None = None  # For DeepSeek thinking mode
        self.last_usage: UsageInfo | None = None

    @abstractmethod
    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream chat completions with optional tool definitions.

        Yields ContentChunk for text and ToolCallChunk for tool calls.
        """
        ...

    @abstractmethod
    async def complete(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        max_tokens: int = 2048,
    ) -> str:
        """Non-streaming chat completion returning a single string."""
        ...
