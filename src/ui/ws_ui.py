"""WebSocket UI adapter – replaces ConsoleUI for the Electron frontend."""

from __future__ import annotations

import asyncio
from typing import Any

from ..llm.base import ToolCallChunk


class WebSocketUI:
    """UI that streams events over a WebSocket connection."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._buffer = ""

    # ------------------------------------------------------------------
    # Producer API (called by QueryEngine, PermissionManager, etc.)
    # ------------------------------------------------------------------

    def print(self, text: str, style: str | None = None) -> None:
        self._put({"type": "info", "message": text})

    def print_stream(self, text: str) -> None:
        """Print text incrementally (for streaming LLM output)."""
        self._buffer += text
        self._put({"type": "stream", "content": text})

    def flush_stream(self) -> None:
        """Finish streaming and print a newline."""
        if self._buffer:
            self._put({"type": "stream", "content": "\n"})
            self._buffer = ""

    def print_tool_calls(self, tool_calls: list[ToolCallChunk]) -> None:
        """Display pending tool calls."""
        calls = [
            {"id": c.id, "name": c.name, "arguments": c.arguments or ""}
            for c in tool_calls
        ]
        self._put({"type": "tool_calls", "calls": calls})

    def print_tool_result(self, name: str, result: str) -> None:
        """Display tool execution result."""
        lines = result.splitlines()
        if len(lines) > 2:
            display = "\n".join(lines[:2]) + f"\n... ({len(lines) - 2} more lines)"
        else:
            display = result

        if len(display) > 2000:
            display = display[:2000] + "\n... (truncated)"

        self._put({"type": "tool_result", "name": name, "result": display})

    def print_error(self, message: str) -> None:
        self._put({"type": "error", "message": message})

    def print_info(self, message: str) -> None:
        self._put({"type": "info", "message": message})

    def assistant_done(self, duration: int | None = None) -> None:
        """Signal that a single assistant message is complete (one LLM call)."""
        event: dict[str, Any] = {"type": "assistant_done"}
        if duration is not None:
            event["duration"] = duration
        self._put(event)

    def done(self) -> None:
        """Signal that the current turn is complete."""
        self._put({"type": "done"})

    # ------------------------------------------------------------------
    # Consumer API (used by the WebSocket handler)
    # ------------------------------------------------------------------

    async def next_event(self) -> dict[str, Any]:
        """Wait for the next UI event."""
        return await self._queue.get()

    def _put(self, event: dict[str, Any]) -> None:
        """Enqueue an event (safe to call from sync contexts)."""
        try:
            loop = asyncio.get_running_loop()
            loop.call_soon_threadsafe(self._queue.put_nowait, event)
        except RuntimeError:
            # No loop running – unlikely in our async server, but keep safe
            pass
