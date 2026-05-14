"""OpenAI-compatible LLM client (supports OpenAI, DeepSeek, Qwen, etc.)."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

from openai import AsyncOpenAI

from .base import ContentChunk, LLMClient, ToolCallChunk, UsageInfo


class OpenAIClient(LLMClient):
    """LLM client for OpenAI-compatible APIs."""

    def __init__(self, model: str, api_key: str | None = None, base_url: str | None = None) -> None:
        super().__init__(model, api_key, base_url)
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
    ) -> AsyncIterator[ContentChunk | ToolCallChunk]:
        request_messages: list[dict[str, Any]] = []
        if system:
            request_messages.append({"role": "system", "content": system})
        request_messages.extend(messages)

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": request_messages,
            "stream": True,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        # Request usage info in streaming mode if supported
        try:
            kwargs["stream_options"] = {"include_usage": True}
        except Exception:
            pass

        stream = await self.client.chat.completions.create(**kwargs)

        self.reasoning_content = None
        self.last_usage = None
        async for chunk in stream:
            # Capture usage from the final chunk (choices may be empty)
            if getattr(chunk, "usage", None):
                u = chunk.usage
                self.last_usage = UsageInfo(
                    prompt_tokens=getattr(u, "prompt_tokens", 0),
                    completion_tokens=getattr(u, "completion_tokens", 0),
                    total_tokens=getattr(u, "total_tokens", 0),
                )
                continue

            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta
            # Capture DeepSeek reasoning_content
            rc = getattr(delta, "reasoning_content", None)
            if rc:
                self.reasoning_content = (self.reasoning_content or "") + rc
            if delta.content:
                yield ContentChunk(type="content", content=delta.content)
            if delta.tool_calls:
                for tc in delta.tool_calls:
                    yield ToolCallChunk(
                        type="tool_call",
                        id=tc.id or "",
                        name=tc.function.name or "",
                        arguments=tc.function.arguments or "",
                    )

    async def complete(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        max_tokens: int = 2048,
    ) -> str:
        request_messages: list[dict[str, Any]] = []
        if system:
            request_messages.append({"role": "system", "content": system})
        request_messages.extend(messages)

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=request_messages,
            max_tokens=max_tokens,
            stream=False,
        )
        return response.choices[0].message.content or ""
