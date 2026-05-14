"""/compact command – trigger context compression manually."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .base import Command

if TYPE_CHECKING:
    from ..query_engine import QueryEngine


class CompactCommand(Command):
    """Compress conversation context on demand."""

    name = "compact"
    description = "Trigger context compression manually (Layer 1–3)"

    async def execute(self, engine: "QueryEngine", args: list[str]) -> None:
        ui = engine.ui
        cm = engine.context_manager

        before_count = len(engine.messages)
        before_tokens = cm.estimate_tokens(engine.messages)

        if before_count == 0:
            ui.print("[dim]No messages to compress.[/dim]")
            return

        # Run full compression pipeline with force=True so Layer 3 always fires
        engine.messages = await cm.compress(engine.messages, force=True)

        after_count = len(engine.messages)
        after_tokens = cm.estimate_tokens(engine.messages)

        ui.print(
            f"[bold green]✓ Compressed[/bold green]  "
            f"{before_count} → {after_count} messages,  "
            f"{before_tokens} → {after_tokens} tokens"
        )
