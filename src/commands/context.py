"""/context command – list current messages in the conversation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .base import Command

if TYPE_CHECKING:
    from ..query_engine import QueryEngine


class ContextCommand(Command):
    """Display the current conversation context (messages array)."""

    name = "context"
    description = 'List current messages (add "--include-system" to show system messages)'

    async def execute(self, engine: "QueryEngine", args: list[str]) -> None:
        ui = engine.ui
        messages = engine.messages

        if not messages:
            ui.print("[dim]No messages in context.[/dim]")
            return

        include_system = "--include-system" in args

        ui.print(
            f"[bold magenta]Context[/bold magenta] "
            f"({len(messages)} total messages)\n"
        )

        shown = 0
        for idx, msg in enumerate(messages, 1):
            role = msg.get("role", "unknown")
            content = msg.get("content", "") or ""

            if role == "system" and not include_system:
                continue

            shown += 1
            # Truncate very long content for readability
            display_content = content
            if len(display_content) > 500:
                display_content = display_content[:500] + "\n... [truncated]"

            # Use different colors per role
            role_color = {
                "system": "dim",
                "user": "blue",
                "assistant": "green",
                "tool": "yellow",
            }.get(role, "white")

            ui.print(f"  [bold]{idx:>2}.[/bold] [{role_color}]{role}[/{role_color}]")
            for line in display_content.splitlines():
                ui.print(f"      {line}")

        if not include_system:
            system_count = sum(1 for m in messages if m.get("role") == "system")
            if system_count:
                ui.print(
                    f"\n[dim]({system_count} system message(s) hidden; "
                    f'use /context --include-system to show)[/dim]'
                )

        ui.print("")
