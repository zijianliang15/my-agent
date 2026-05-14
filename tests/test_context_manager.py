"""Tests for context manager compression logic."""

from __future__ import annotations

from typing import Any, AsyncIterator

import pytest

from src.context_manager import ContextManager
from src.llm.base import ContentChunk, LLMClient, ToolCallChunk


class FakeLLM(LLMClient):
    """Fake LLM that returns a fixed summary."""

    def __init__(self, summary: str = "(summary)") -> None:
        super().__init__(model="fake")
        self.summary = summary

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
    ) -> AsyncIterator[ContentChunk | ToolCallChunk]:
        yield ContentChunk(content=self.summary)

    async def complete(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        max_tokens: int = 2048,
    ) -> str:
        return self.summary


@pytest.mark.asyncio
async def test_no_compression_when_under_threshold() -> None:
    cm = ContextManager(max_context_window=10000)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    result = await cm.compress(messages)
    assert result == messages


@pytest.mark.asyncio
async def test_compression_preserves_system_and_recent() -> None:
    llm = FakeLLM(summary="Test summary")
    cm = ContextManager(llm=llm, max_context_window=100)
    # Create many messages to exceed 85% threshold
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "system prompt here"},
    ]
    for i in range(20):
        messages.append({"role": "user", "content": f"message {i} " * 50})
        messages.append({"role": "assistant", "content": f"reply {i} " * 50})

    result = await cm.compress(messages)

    # System message preserved
    assert result[0]["role"] == "system"

    # Summary inserted after system
    assert any("[Context Summary]" in (m.get("content") or "") for m in result)

    # Recent messages preserved at the end
    assert result[-1]["role"] == "assistant"


@pytest.mark.asyncio
async def test_force_compression() -> None:
    llm = FakeLLM(summary="Forced summary")
    # Use a small context window so that force=True compresses the middle portion
    cm = ContextManager(llm=llm, max_context_window=50)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "a" * 30},
        {"role": "assistant", "content": "b" * 30},
        {"role": "user", "content": "c" * 30},
        {"role": "assistant", "content": "d" * 30},
    ]
    result = await cm.compress(messages, force=True)
    assert any("[Context Summary]" in (m.get("content") or "") for m in result)


def test_estimate_tokens() -> None:
    cm = ContextManager()
    messages = [
        {"role": "user", "content": "hello world"},
    ]
    tokens = cm.estimate_tokens(messages)
    assert tokens > 0


def test_estimate_tokens_for_message() -> None:
    cm = ContextManager()
    msg = {"role": "user", "content": "hello"}
    tokens = cm.estimate_tokens_for_message(msg)
    assert tokens > 0


def test_select_messages_to_compress() -> None:
    cm = ContextManager(max_context_window=100)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "a" * 100},
        {"role": "assistant", "content": "b" * 100},
        {"role": "user", "content": "c" * 100},
        {"role": "assistant", "content": "d" * 100},
    ]
    system, to_compress, preserved = cm._select_messages_to_compress(messages)
    assert len(system) == 1
    assert len(preserved) >= 1  # at least the last message
    assert len(to_compress) + len(preserved) == 4  # all non-system messages
