"""Slash command system inspired by Claude Code.

Commands are triggered via "/name [args...]" input in the REPL.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..query_engine import QueryEngine


class Command(ABC):
    """Base class for slash commands."""

    name: str
    description: str

    @abstractmethod
    async def execute(self, engine: "QueryEngine", args: list[str]) -> None:
        """Execute the command.

        Args:
            engine: The running QueryEngine instance.
            args: Command-line arguments provided after the command name.
        """


class CommandRegistry:
    """Registry and parser for slash commands."""

    def __init__(self) -> None:
        self._commands: dict[str, Command] = {}

    def register(self, command: Command) -> None:
        self._commands[command.name] = command

    def get(self, name: str) -> Command | None:
        return self._commands.get(name)

    def list_commands(self) -> list[Command]:
        return list(self._commands.values())

    def format_help(self) -> str:
        """Return a formatted list of all registered commands."""
        lines = ["[bold]Available commands:[/bold]"]
        for cmd in sorted(self._commands.values(), key=lambda c: c.name):
            lines.append(f"  [cyan]/{cmd.name}[/cyan] – {cmd.description}")
        return "\n".join(lines)

    @staticmethod
    def parse(text: str) -> tuple[str | None, list[str]]:
        """Parse "/name arg1 arg2" into ("name", ["arg1", "arg2"]).

        Returns (None, []) for invalid or empty input.
        """
        if not text.startswith("/"):
            return None, []
        parts = text[1:].strip().split()
        if not parts:
            return None, []
        return parts[0], parts[1:]
