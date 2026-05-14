"""/history command – show recent conversation rounds."""

from __future__ import annotations

from .base import Command


class HistoryCommand(Command):
    """Display the last 50 conversation rounds."""

    name = "history"
    description = "Show recent conversation history (last 50 rounds)"

    async def execute(self, engine, args: list[str]) -> None:
        if not engine.history:
            engine.ui.print("[dim]No conversation history yet.[/dim]")
            return

        engine.ui.print(
            f"[bold magenta]Conversation History[/bold magenta] "
            f"({len(engine.history)} rounds, max 50):\n"
        )

        for idx, entry in enumerate(engine.history, 1):
            user_text = entry.get("user", "")
            user_text = user_text[:50] + "..." if len(user_text) > 50 else user_text

            assistant_text = entry.get("assistant", "")
            if not assistant_text.strip():
                assistant_text = "(no text)"
            assistant_text = (
                assistant_text[:50] + "..."
                if len(assistant_text) > 50
                else assistant_text
            )

            tools = entry.get("tools", [])
            tools_str = f" [dim](tools: {', '.join(tools)})[/dim]" if tools else ""

            ts = entry.get("timestamp", "")
            if ts:
                try:
                    from datetime import datetime
                    dt = datetime.fromisoformat(ts)
                    ts = dt.strftime("%H:%M:%S")
                except Exception:
                    pass
                ts_str = f" [dim]{ts}[/dim]"
            else:
                ts_str = ""

            engine.ui.print(
                f"  [bold]{idx:>2}.[/bold] [blue]User:[/blue] {user_text}{ts_str}"
            )
            engine.ui.print(
                f"      [green]Assistant:[/green] {assistant_text}{tools_str}"
            )

        engine.ui.print("")
