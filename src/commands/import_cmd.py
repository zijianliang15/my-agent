"""/import command - import an external messages.json and create a new session."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

from .base import Command

if TYPE_CHECKING:
    from ..query_engine import QueryEngine


class ImportCommand(Command):
    """Import an external messages.json file as a new session."""

    name = "import"
    description = "Import messages from a file (--path required)"

    async def execute(self, engine: "QueryEngine", args: list[str]) -> None:
        ui = engine.ui
        session_manager = engine.session_manager

        if session_manager is None:
            ui.print_error("Session manager not available.")
            return

        # Parse --path argument
        import_path: Path | None = None
        for i, arg in enumerate(args):
            if arg == "--path" and i + 1 < len(args):
                import_path = Path(args[i + 1]).expanduser().resolve()
                break

        if import_path is None:
            ui.print_error("Usage: /import --path <file>")
            return

        if not import_path.exists():
            ui.print_error(f"File not found: {import_path}")
            return

        # Validate JSON structure
        try:
            raw_data = json.loads(import_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            ui.print_error(f"Invalid JSON in {import_path}: {e}")
            return

        if not isinstance(raw_data, list):
            ui.print_error("Imported file must contain a JSON array of messages.")
            return

        # Create a new session and copy the file in
        new_session_id = session_manager.create_session()
        session_dir = session_manager.get_session_dir(new_session_id)
        messages_file = session_dir / "messages.json"

        try:
            shutil.copy2(str(import_path), str(messages_file))
        except Exception as e:
            ui.print_error(f"Failed to copy file: {e}")
            return

        # Load the new session into the engine
        engine.load_session(new_session_id)

        msg_count = len(engine.messages)
        ui.print(
            f"[bold green]✓ Imported[/bold green] {import_path} → session {new_session_id} "
            f"({msg_count} messages)"
        )
