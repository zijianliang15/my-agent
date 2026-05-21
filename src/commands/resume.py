"""/resume command – list and restore previous sessions."""

from __future__ import annotations

import asyncio

from .base import Command


class ResumeCommand(Command):
    """Resume a previous conversation session."""

    name = "resume"
    description = "List recent sessions and resume one"

    async def execute(self, engine, args: list[str]) -> None:
        sessions = engine.session_manager.list_sessions()
        # Exclude current session
        sessions = [s for s in sessions if s.get("session_id") != engine.session_id]

        if not sessions:
            engine.ui.print("[dim]No previous sessions found.[/dim]")
            return

        engine.ui.print("[bold magenta]Recent sessions[/bold magenta] (newest first):\n")
        for idx, s in enumerate(sessions, 1):
            sid = s.get("session_id", "?")
            desc = s.get("description", "") or "(no description)"
            ts = s.get("last_active_at", "?")
            # Format timestamp nicely
            if ts != "?":
                try:
                    from datetime import datetime
                    dt = datetime.fromisoformat(ts)
                    ts = dt.strftime("%Y-%m-%d %H:%M")
                except Exception:
                    pass
            count = s.get("message_count", 0)
            engine.ui.print(
                f"  [bold]{idx:>2}.[/bold] [{sid}] {desc}  "
                f"([dim]{count} msgs, {ts}[/dim])"
            )

        engine.ui.print("")
        loop = asyncio.get_event_loop()
        try:
            choice = await loop.run_in_executor(
                None, lambda: input("Select number to resume (or Enter to cancel): ")
            )
        except (EOFError, KeyboardInterrupt):
            engine.ui.print("[dim]Cancelled.[/dim]")
            return

        choice = choice.strip()
        if not choice:
            engine.ui.print("[dim]Cancelled.[/dim]")
            return

        if not choice.isdigit():
            engine.ui.print("[red]Invalid selection.[/red]")
            return

        idx = int(choice) - 1
        if idx < 0 or idx >= len(sessions):
            engine.ui.print("[red]Invalid selection.[/red]")
            return

        target_session_id = sessions[idx]["session_id"]
        engine.load_session(target_session_id)
        conv_count = len(engine.conversation)
        engine.ui.print(
            f"\n[bold green]✓ Resumed session[/bold green] {target_session_id} "
            f"([dim]{conv_count} conversation rounds[/dim])"
        )
