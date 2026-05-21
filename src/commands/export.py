"""/export command - export the current session messages.json to a file."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING

from .base import Command

if TYPE_CHECKING:
    from ..query_engine import QueryEngine


class ExportCommand(Command):
    """Export the current session's messages.json to an external file."""

    name = "export"
    description = "Export current session messages to a file (--path optional)"

    async def execute(self, engine: "QueryEngine", args: list[str]) -> None:
        ui = engine.ui
        session_manager = engine.session_manager
        session_id = engine.session_id

        if session_manager is None or session_id is None:
            ui.print_error("No active session to export.")
            return

        # Parse --path argument
        export_path: Path | None = None
        for i, arg in enumerate(args):
            if arg == "--path" and i + 1 < len(args):
                export_path = Path(args[i + 1]).expanduser().resolve()
                break

        if export_path is None:
            ts = int(time.time())
            export_path = Path.cwd() / f"session_export_{session_id}_{ts}.json"

        # Ensure parent directory exists
        export_path.parent.mkdir(parents=True, exist_ok=True)

        # Copy messages.json
        messages_file = session_manager.get_session_dir(session_id) / "messages.json"
        if not messages_file.exists():
            ui.print_error(f"No messages.json found for session {session_id}.")
            return

        try:
            shutil.copy2(str(messages_file), str(export_path))
            ui.print(
                f"[bold green]✓ Exported[/bold green] session {session_id} to {export_path}"
            )
        except Exception as e:
            ui.print_error(f"Failed to export: {e}")
