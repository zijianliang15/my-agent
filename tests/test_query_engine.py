"""Tests for query engine."""

from __future__ import annotations

from typing import Any, AsyncIterator

import pytest

from src.llm.base import ContentChunk, LLMClient, ToolCallChunk
from src.permissions import PermissionManager, PermissionMode
from src.query_engine import QueryEngine
from src.tools import BashTool, ToolRegistry
from src.ui import ConsoleUI


class FakeLLM(LLMClient):
    """Fake LLM for testing the query engine loop."""

    def __init__(self, responses: list[list[ContentChunk | ToolCallChunk]]) -> None:
        super().__init__(model="fake")
        self.responses = responses
        self.call_index = 0

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
    ) -> AsyncIterator[ContentChunk | ToolCallChunk]:
        if self.call_index < len(self.responses):
            for chunk in self.responses[self.call_index]:
                yield chunk
            self.call_index += 1

    async def complete(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        max_tokens: int = 2048,
    ) -> str:
        return "fake complete"


@pytest.mark.asyncio
async def test_query_engine_simple_response() -> None:
    llm = FakeLLM(responses=[[ContentChunk(content="Hello!")]])
    tools = ToolRegistry()
    tools.register(BashTool())
    permissions = PermissionManager(mode=PermissionMode.AUTO)
    ui = ConsoleUI()
    engine = QueryEngine(llm=llm, tools=tools, permissions=permissions, ui=ui)

    await engine.run("hi")
    # user + assistant
    assert len(engine.messages) == 2
    assert engine.messages[0]["role"] == "user"
    assert engine.messages[1]["role"] == "assistant"


@pytest.mark.asyncio
async def test_query_engine_with_tool_call() -> None:
    llm = FakeLLM(
        responses=[
            [
                ToolCallChunk(id="1", name="bash", arguments='{"command": "echo test"}'),
            ],
            [ContentChunk(content="Done")],
        ]
    )
    tools = ToolRegistry()
    tools.register(BashTool())
    permissions = PermissionManager(mode=PermissionMode.AUTO)
    ui = ConsoleUI()
    engine = QueryEngine(llm=llm, tools=tools, permissions=permissions, ui=ui)

    await engine.run("run echo test")
    # user + assistant(tool_call) + tool_result + assistant response
    assert len(engine.messages) >= 4
