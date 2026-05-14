"""WebSocket permission manager – replaces terminal prompts."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from ..permissions import AbortCommand, PermissionMode


class WebSocketPermissionManager:
    """Permission manager that asks the user via WebSocket UI."""

    def __init__(self, ui, mode: PermissionMode = PermissionMode.ASK) -> None:
        self.mode = mode
        self.ui = ui
        self._pending: dict[str, asyncio.Event] = {}
        self._results: dict[str, bool] = {}

    def set_mode(self, mode: PermissionMode) -> None:
        self.mode = mode

    async def check(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        """Return True if the tool call is allowed to proceed."""
        if self.mode == PermissionMode.AUTO:
            return True

        req_id = str(uuid.uuid4())
        event = asyncio.Event()
        self._pending[req_id] = event

        args_str = "\n".join(f"  {k}: {v}" for k, v in arguments.items())
        self.ui._queue.put_nowait({
            "type": "permission_request",
            "id": req_id,
            "tool_name": tool_name,
            "arguments": arguments,
            "display": f"Approve {tool_name}?\n{args_str}",
        })

        await event.wait()
        result = self._results.pop(req_id, False)
        self._pending.pop(req_id, None)
        return result

    def respond(self, req_id: str, approved: bool) -> None:
        """Called by the WebSocket handler when the user clicks approve/deny."""
        self._results[req_id] = approved
        event = self._pending.pop(req_id, None)
        if event:
            event.set()

    def abort(self) -> None:
        """Abort all pending permission checks."""
        for req_id, event in list(self._pending.items()):
            self._results[req_id] = False
            event.set()
