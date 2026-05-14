"""Permission system for tool execution."""

from __future__ import annotations

import asyncio
from enum import Enum
from typing import Any

from prompt_toolkit import prompt
from rich.console import Console


class AbortCommand(Exception):
    """Raised when the user explicitly aborts the session."""

    pass


class PermissionMode(Enum):
    ASK = "ask"
    AUTO = "auto"


class PermissionManager:
    """Manages whether tool calls require user approval."""

    def __init__(self, mode: PermissionMode = PermissionMode.ASK) -> None:
        self.mode = mode
        self.console = Console()

    def set_mode(self, mode: PermissionMode) -> None:
        self.mode = mode

    async def check(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        """Return True if the tool call is allowed to proceed.

        Raises AbortCommand if the user types /abort.
        """
        if self.mode == PermissionMode.AUTO:
            return True

        args_str = "\n".join(f"  {k}: {v}" for k, v in arguments.items())
        self.console.print(f"[bold yellow]Approve {tool_name}?[/bold yellow]\n{args_str}")

        loop = asyncio.get_event_loop()
        answer: str = await loop.run_in_executor(
            None,
            lambda: prompt("Execute (y/n) or /abort > "),
        )
        answer = answer.strip().lower()
        if answer in {"/abort", "/quit", "/exit"}:
            raise AbortCommand("User aborted.")
        return answer in {"y", "yes", "", "true"}
