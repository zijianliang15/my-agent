"""CLI entrypoint and REPL session."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import click
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory

from .commands import CommandRegistry, CompactCommand, ContextCommand, DebugMemoryCommand, HistoryCommand, ResumeCommand
from .config import Config
from .permissions import AbortCommand, PermissionManager, PermissionMode
from .query_engine import QueryEngine
from .session_manager import SessionManager
from .tools import (
    BashTool,
    FileEditTool,
    FileReadTool,
    FileWriteTool,
    GrepTool,
    TodoTool,
    ToolRegistry,
    WebExtractTool,
)
from .ui import ConsoleUI
from .workspace_memory import WorkspaceMemory


@click.command()
@click.option(
    "--provider",
    type=click.Choice(["openai", "anthropic"], case_sensitive=False),
    help="LLM provider (overrides AGENT_PROVIDER env var).",
)
@click.option("--model", help="Model name (overrides AGENT_MODEL env var).")
@click.option("--auto", is_flag=True, help="Auto-approve safe tool calls without asking.")
@click.argument("prompt", required=False)
def main(provider: str | None, model: str | None, auto: bool, prompt: str | None) -> None:
    """MyAgent - A Python CLI agent inspired by Claude Code.

    Set AGENT_API_KEY, AGENT_MODEL, and optionally AGENT_PROVIDER/AGENT_BASE_URL.
    """
    config = Config()
    if provider:
        config.provider = provider
    if model:
        config.model = model

    if not config.api_key:
        click.echo(
            "Error: No API key found. Set AGENT_API_KEY or provider-specific env var (OPENAI_API_KEY / ANTHROPIC_API_KEY).",
            err=True,
        )
        sys.exit(1)

    llm = config.create_llm()
    tools = ToolRegistry()
    tools.register(BashTool())
    tools.register(FileReadTool())
    tools.register(FileWriteTool())
    tools.register(FileEditTool())
    tools.register(GrepTool())
    tools.register(WebExtractTool())
    tools.register(TodoTool())

    permissions = PermissionManager(
        mode=PermissionMode.AUTO if auto else PermissionMode.ASK
    )
    ui = ConsoleUI()

    session_manager = SessionManager()
    session_id = session_manager.create_session()
    ui.print(f"[dim]Session {session_id} started.[/dim]\n")

    engine = QueryEngine(
        llm=llm,
        tools=tools,
        permissions=permissions,
        ui=ui,
        session_manager=session_manager,
        session_id=session_id,
        max_context_window=config.max_context_window,
        provider=config.provider,
    )

    asyncio.run(_run(engine, ui, prompt))


async def _run(engine: QueryEngine, ui: ConsoleUI, initial_prompt: str | None) -> None:
    # ── Slash command registry ──────────────────────────────────────
    commands = CommandRegistry()
    commands.register(CompactCommand())
    commands.register(ContextCommand())
    commands.register(DebugMemoryCommand())
    commands.register(HistoryCommand())
    commands.register(ResumeCommand())

    # ── Persistent input history ────────────────────────────────────
    history_path = Path(".agent_memory") / ".input_history"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    session = PromptSession(history=FileHistory(str(history_path)))

    if initial_prompt:
        ui.print(f"[bold blue]User:[/bold blue] {initial_prompt}\n")
        try:
            await engine.run(initial_prompt)
        except (KeyboardInterrupt, asyncio.CancelledError, AbortCommand):
            ui.print("\n[dim]Interrupted.[/dim]")
        return

    ui.print("[bold magenta]MyAgent[/bold magenta] ready. Type your message or [bold]exit[/bold] to quit. Press [bold]Ctrl+C[/bold] to abort at any time.\n")
    while True:
        try:
            loop = asyncio.get_event_loop()
            user_input = await loop.run_in_executor(None, lambda: session.prompt("You > "))
        except (EOFError, KeyboardInterrupt):
            ui.print("\nGoodbye!")
            break
        user_input = user_input.strip()
        if user_input.lower() in {"exit", "quit"}:
            ui.print("Goodbye!")
            break
        if not user_input:
            continue

        # ── Slash command dispatch ──────────────────────────────────
        if user_input.startswith("/"):
            cmd_name, args = CommandRegistry.parse(user_input)
            if not cmd_name or cmd_name == "help":
                ui.print(commands.format_help())
                continue

            command = commands.get(cmd_name)
            if command is None:
                ui.print(
                    f"[yellow]Unknown command: /{cmd_name}.[/yellow]\n"
                    f"{commands.format_help()}"
                )
                continue

            try:
                await command.execute(engine, args)
            except Exception as e:
                ui.print(f"[red]Error executing /{cmd_name}: {e}[/red]")
            continue

        # ── Normal chat flow ────────────────────────────────────────
        try:
            await engine.run(user_input)
        except (KeyboardInterrupt, asyncio.CancelledError, AbortCommand):
            ui.print("\n[bold yellow]⚠ Interrupted[/bold yellow]")
            return
        ui.print("")


if __name__ == "__main__":
    main()
