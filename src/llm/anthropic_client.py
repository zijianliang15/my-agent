"""Anthropic Claude LLM client."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

from anthropic import AsyncAnthropic

from .base import ContentChunk, LLMClient, ToolCallChunk, UsageInfo


class AnthropicClient(LLMClient):
    """LLM client for Anthropic Claude API."""

    def __init__(self, model: str, api_key: str | None = None, base_url: str | None = None) -> None:
        super().__init__(model, api_key, base_url)
        self.client = AsyncAnthropic(api_key=api_key, base_url=base_url)

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
    ) -> AsyncIterator[ContentChunk | ToolCallChunk]:
        # Convert OpenAI-style tool definitions to Anthropic format
        anthropic_tools: list[dict[str, Any]] = []
        if tools:
            for t in tools:
                func = t.get("function", {})
                anthropic_tools.append(
                    {
                        "name": func.get("name", ""),
                        "description": func.get("description", ""),
                        "input_schema": func.get("parameters", {}),
                    }
                )

        # Anthropic expects system as a top-level param, not in messages
        stream = self.client.messages.stream(
            model=self.model,
            max_tokens=4096,
            system=system or "",
            messages=messages,  # type: ignore[arg-type]
            tools=anthropic_tools or None,
        )

        current_block: dict[str, Any] = {}
        self.last_usage = None
        async with stream as event_stream:
            async for event in event_stream:
                if event.type == "content_block_delta":
                    delta = event.delta
                    if delta.type == "text_delta":
                        yield ContentChunk(type="content", content=delta.text)
                    elif delta.type == "input_json_delta":
                        current_block.setdefault("arguments", "")
                        current_block["arguments"] += delta.partial_json
                elif event.type == "content_block_start":
                    block = event.content_block
                    if block.type == "tool_use":
                        current_block = {
                            "id": block.id,
                            "name": block.name,
                            "arguments": "",
                        }
                elif event.type == "content_block_stop":
                    if current_block.get("name"):
                        yield ToolCallChunk(
                            type="tool_call",
                            id=current_block.get("id", ""),
                            name=current_block.get("name", ""),
                            arguments=current_block.get("arguments", ""),
                        )
                        current_block = {}
                elif event.type == "message_stop":
                    # Capture usage from the final message
                    message = getattr(event, "message", None)
                    if message and getattr(message, "usage", None):
                        u = message.usage
                        self.last_usage = UsageInfo(
                            prompt_tokens=getattr(u, "input_tokens", 0),
                            completion_tokens=getattr(u, "output_tokens", 0),
                            total_tokens=getattr(u, "input_tokens", 0) + getattr(u, "output_tokens", 0),
                        )

    async def complete(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        max_tokens: int = 2048,
    ) -> str:
        response = await self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system or "",
            messages=messages,  # type: ignore[arg-type]
        )
        if response.content and len(response.content) > 0:
            return response.content[0].text
        return ""
