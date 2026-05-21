"""Rich-based terminal UI."""

from __future__ import annotations

from typing import Any

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.spinner import Spinner
from rich.text import Text

from ..llm.base import ToolCallChunk


class ConsoleUI:
    """Terminal UI using Rich."""

    def __init__(self) -> None:
        self.console = Console()
        self._buffer = ""
        self._live: Live | None = None

    def print(self, text: str, style: str | None = None) -> None:
        self.console.print(text, style=style)

    def print_stream(self, text: str) -> None:
        """Print text incrementally (for streaming LLM output)."""
        self._buffer += text
        # Simple approach: print as we go; Rich doesn't stream easily without Live
        self.console.print(text, end="")

    def flush_stream(self) -> None:
        """Finish streaming and print a newline."""
        if self._buffer:
            self.console.print()
            self._buffer = ""

    def print_tool_calls(self, tool_calls: list[ToolCallChunk]) -> None:
        """Display pending tool calls."""
        for call in tool_calls:
            title = f"[bold cyan]▶ {call.name}[/bold cyan]"
            self.console.print(Panel(call.arguments or "", title=title, border_style="cyan"))

    def print_tool_result(self, name: str, result: str) -> None:
        """Display tool execution result."""
        lines = result.splitlines()
        if len(lines) > 2:
            display = "\n".join(lines[:2]) + f"\n[dim]... ({len(lines) - 2} more lines)[/dim]"
        else:
            display = result

        if len(display) > 2000:
            display = display[:2000] + "\n... (truncated)"

        self.console.print(Panel(display, title=f"[bold green]✓ {name} result[/bold green]", border_style="green"))

    def print_error(self, message: str) -> None:
        self.console.print(f"[bold red]Error:[/bold red] {message}")

    def print_info(self, message: str) -> None:
        self.console.print(f"[dim]{message}[/dim]")

    def assistant_done(self, duration: int | None = None) -> None:
        """No-op for terminal UI (duration is not displayed)."""
        pass
