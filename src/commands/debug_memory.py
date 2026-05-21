"""/debug-memory command – dump the full messages array for debugging."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from .base import Command

if TYPE_CHECKING:
    from ..query_engine import QueryEngine


class DebugMemoryCommand(Command):
    """Print the entire messages array as formatted JSON."""

    name = "debug-memory"
    description = "Dump the full messages array for debugging"

    async def execute(self, engine: "QueryEngine", args: list[str]) -> None:
        if not engine.messages:
            engine.ui.print("[dim]No messages in memory.[/dim]")
            return

        engine.ui.print(f"[bold cyan]Messages in memory[/bold cyan] ({len(engine.messages)} total):\n")
        for idx, msg in enumerate(engine.messages, 1):
            role = msg.get("role", "unknown")
            role_color = {
                "system": "yellow",
                "user": "blue",
                "assistant": "green",
                "tool": "magenta",
            }.get(role, "white")

            header = f"[bold]{idx:>2}.[/bold] [{role_color}]{role}[/{role_color}]"
            # Compact single-line JSON
            compact = json.dumps(msg, ensure_ascii=False)
            engine.ui.print(f"{header}     {compact}")
