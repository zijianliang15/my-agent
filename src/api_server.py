"""FastAPI WebSocket server – backend for the Electron React frontend."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .commands import (
    CommandRegistry,
    CompactCommand,
    ContextCommand,
    DebugMemoryCommand,
    ExportCommand,
    HistoryCommand,
    ImportCommand,
    ResumeCommand,
)
from .config import Config
from .permissions import PermissionMode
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
from .ui import ConsoleUI, WebSocketPermissionManager, WebSocketUI


# ------------------------------------------------------------------
# Active connection tracking for graceful shutdown
# ------------------------------------------------------------------
_active_connections: set[Any] = set()


# ------------------------------------------------------------------
# Lifespan: ensure memory dirs exist + graceful shutdown
# ------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    Path(".agent_memory").mkdir(parents=True, exist_ok=True)
    yield
    # Graceful shutdown: close all active WebSocket connections
    for state in list(_active_connections):
        await state.stop()
        try:
            await state.ws.close()
        except Exception:
            pass
    _active_connections.clear()


app = FastAPI(title="MyAgent API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------
# Message conversion helpers
# ------------------------------------------------------------------

def _convert_message_for_frontend(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Convert an internal engine message to the format expected by the React frontend."""
    role = msg.get("role")
    if role == "user":
        return {"role": "user", "content": msg.get("content") or ""}

    if role == "assistant":
        content = msg.get("content") or ""
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            calls = [
                {
                    "id": tc.get("id", ""),
                    "name": tc.get("function", {}).get("name", ""),
                    "arguments": tc.get("function", {}).get("arguments", ""),
                }
                for tc in tool_calls
            ]
            return {
                "role": "assistant",
                "content": content,
                "streaming": False,
                "toolCalls": calls,
            }
        return {
            "role": "assistant",
            "content": content,
            "streaming": False,
            "toolCalls": [],
        }

    if role == "tool":
        return {
            "role": "tool",
            "name": msg.get("name") or "",
            "content": msg.get("content") or "",
        }

    if role == "system":
        return {"role": "system", "content": msg.get("content") or ""}

    return None


def _convert_conversation_for_frontend(
    conversation: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert the conversation log to frontend message format.

    Unlike _convert_message_for_frontend (which works on raw engine messages
    and includes system/boundary/summary/tool noise), this uses the
    human-readable conversation log so the frontend sees a clean chat history.
    """
    messages: list[dict[str, Any]] = []
    for entry in conversation:
        user_text = entry.get("user", "")
        if user_text:
            messages.append({"role": "user", "content": user_text})

        output = entry.get("output", "")
        reasoning = entry.get("reasoning", "")
        tools = entry.get("tools", [])

        parts: list[str] = []
        if reasoning and reasoning.strip():
            parts.append(f"**Reasoning:**\n{reasoning}")
        if output and output.strip():
            parts.append(output)

        content = "\n\n".join(parts)

        # Convert tool names to lightweight toolCall badges for display.
        tool_calls = [
            {"id": f"hist-{len(messages)}-{i}", "name": name, "arguments": ""}
            for i, name in enumerate(tools or [])
        ]

        # Avoid empty content which makes the frontend show "Thinking..."
        if not content:
            if tool_calls:
                content = f"*(No text response – used {len(tool_calls)} tool{'s' if len(tool_calls) > 1 else ''})*"
            else:
                content = "*(No text response)*"

        messages.append(
            {
                "role": "assistant",
                "content": content,
                "streaming": False,
                "toolCalls": tool_calls,
            }
        )
    return messages


# ------------------------------------------------------------------
# Connection state
# ------------------------------------------------------------------
class ConnectionState:
    """Holds per-connection runtime state."""

    def __init__(self, ws: WebSocket) -> None:
        self.ws = ws
        self.ui = WebSocketUI()
        self.permissions = WebSocketPermissionManager(self.ui, mode=PermissionMode.ASK)
        self.config = Config()
        self.llm = self.config.create_llm()
        self.tools = ToolRegistry()
        self.tools.register(BashTool())
        self.tools.register(FileReadTool())
        self.tools.register(FileWriteTool())
        self.tools.register(FileEditTool())
        self.tools.register(GrepTool())
        self.tools.register(TodoTool())
        self.tools.register(WebExtractTool())
        self.session_manager = SessionManager()
        self.session_id: str | None = None
        self._has_chat_turn = False
        self.statistics_enabled = False
        self.engine = self._create_engine()
        self._consumer_task: asyncio.Task | None = None
        self._runner_task: asyncio.Task | None = None
        self._lock = asyncio.Lock()

    def _create_engine(self, session_id: str | None = None) -> QueryEngine:
        return QueryEngine(
            llm=self.llm,
            tools=self.tools,
            permissions=self.permissions,
            ui=self.ui,
            session_manager=self.session_manager if session_id else None,
            session_id=session_id,
        )

    async def start_consumer(self) -> None:
        """Start the background task that forwards UI events to the WebSocket."""
        self._consumer_task = asyncio.create_task(self._consume_events())

    async def stop(self) -> None:
        """Cancel background tasks."""
        if self._runner_task and not self._runner_task.done():
            self._runner_task.cancel()
        if self._consumer_task and not self._consumer_task.done():
            self._consumer_task.cancel()
            try:
                await self._consumer_task
            except asyncio.CancelledError:
                pass

    async def _consume_events(self) -> None:
        """Pump UI events from the queue into the WebSocket."""
        try:
            while True:
                event = await self.ui.next_event()
                await self.ws.send_json(event)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass


# ------------------------------------------------------------------
# WebSocket endpoint
# ------------------------------------------------------------------
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    state = ConnectionState(ws)
    _active_connections.add(state)
    await state.start_consumer()

    try:
        await ws.send_json({"type": "status", "message": "Ready. Waiting for first message to start session."})
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await ws.send_json({"type": "error", "message": "Invalid JSON"})
                continue

            msg_type = msg.get("type")

            if msg_type == "send_message":
                text = msg.get("text", "").strip()
                if not text:
                    continue
                # Lazy session creation on first user input
                if state.session_id is None:
                    state.session_id = state.session_manager.create_session()
                    state.engine = state._create_engine(state.session_id)
                    await ws.send_json({"type": "status", "message": f"Session {state.session_id} started."})
                # Cancel any running turn to avoid overlapping runs
                if state._runner_task and not state._runner_task.done():
                    state._runner_task.cancel()
                    try:
                        await state._runner_task
                    except asyncio.CancelledError:
                        pass
                state._runner_task = asyncio.create_task(_handle_turn(state, text))

            elif msg_type == "permission_response":
                req_id = msg.get("id")
                approved = msg.get("approved", False)
                state.permissions.respond(req_id, approved)

            elif msg_type == "set_auto_approve":
                enabled = msg.get("enabled", False)
                state.permissions.set_mode(
                    PermissionMode.AUTO if enabled else PermissionMode.ASK
                )
                await ws.send_json(
                    {
                        "type": "status",
                        "message": f"Auto-approve {'enabled' if enabled else 'disabled'}",
                    }
                )

            elif msg_type == "toggle_statistics":
                state.statistics_enabled = msg.get("enabled", False)
                state.engine.statistics_enabled = state.statistics_enabled
                await ws.send_json(
                    {
                        "type": "status",
                        "message": f"Statistics {'enabled' if state.statistics_enabled else 'disabled'}",
                    }
                )

            elif msg_type == "list_sessions":
                sessions = state.session_manager.list_sessions()
                await ws.send_json({"type": "sessions", "sessions": sessions})

            elif msg_type == "load_session":
                sid = msg.get("session_id")
                if sid:
                    try:
                        # Cancel any running turn to avoid overlapping runs
                        if state._runner_task and not state._runner_task.done():
                            state._runner_task.cancel()
                            try:
                                await state._runner_task
                            except asyncio.CancelledError:
                                pass

                        state.engine = state._create_engine(sid)
                        state.engine.load_session(sid)
                        state.session_id = sid
                        state._has_chat_turn = True

                        # Send conversation history (not raw engine messages) to frontend.
                        # Raw messages contain system/boundary/summary/tool noise;
                        # conversation.json holds the clean human-readable log.
                        frontend_messages = _convert_conversation_for_frontend(
                            state.engine.conversation
                        )
                        await ws.send_json(
                            {
                                "type": "session_loaded",
                                "session_id": sid,
                                "messages": frontend_messages,
                            }
                        )
                    except Exception as e:
                        traceback.print_exc()
                        await ws.send_json(
                            {
                                "type": "error",
                                "message": f"Failed to load session {sid}: {e}",
                            }
                        )

            elif msg_type == "new_session":
                sid = state.session_manager.create_session()
                state.session_id = sid
                state.engine = state._create_engine(sid)
                state._has_chat_turn = False
                await ws.send_json(
                    {"type": "status", "message": f"New session {sid} started."}
                )

            elif msg_type == "delete_session":
                sid = msg.get("session_id")
                if sid:
                    ok = state.session_manager.delete_session(sid)
                    if ok:
                        await ws.send_json(
                            {"type": "status", "message": f"Deleted session {sid}"}
                        )
                    else:
                        await ws.send_json(
                            {"type": "error", "message": f"Session {sid} not found"}
                        )
                    # Refresh session list after deletion
                    sessions = state.session_manager.list_sessions()
                    await ws.send_json({"type": "sessions", "sessions": sessions})

            else:
                await ws.send_json({"type": "error", "message": f"Unknown type: {msg_type}"})

    except WebSocketDisconnect:
        pass
    finally:
        _active_connections.discard(state)
        await state.stop()


# ------------------------------------------------------------------
# Turn handler (runs in background so WS can still receive commands)
# ------------------------------------------------------------------
async def _generate_title(llm, user_input: str, assistant_reply: str) -> str:
    """Generate a short title (<=10 chars) from the first turn."""
    prompt = [
        {
            "role": "system",
            "content": (
                "Identify the user's core intent and summarize it as a concise title. "
                "The title must be no more than 10 characters. "
                "Output only the raw title text without quotes, brackets, or punctuation."
            ),
        },
        {"role": "user", "content": f"User: {user_input}\nAssistant: {assistant_reply}"},
    ]
    title = ""
    try:
        async for chunk in llm.stream_chat(messages=prompt, tools=None, system=None):
            if chunk.type == "content":
                title += chunk.content
    except Exception:
        pass
    title = title.strip().replace('"', "").replace("'", "").replace("\n", " ")[:10]
    return title or user_input[:10]


async def _handle_turn(state: ConnectionState, text: str) -> None:
    ws = state.ws
    commands = CommandRegistry()
    commands.register(CompactCommand())
    commands.register(ContextCommand())
    commands.register(DebugMemoryCommand())
    commands.register(ExportCommand())
    commands.register(HistoryCommand())
    commands.register(ImportCommand())
    commands.register(ResumeCommand())

    try:
        # Sync statistics toggle before every turn
        state.engine.statistics_enabled = state.statistics_enabled

        # Slash command dispatch
        if text.startswith("/"):
            cmd_name, args = CommandRegistry.parse(text)
            if not cmd_name or cmd_name == "help":
                state.ui.print(commands.format_help())
                state.ui.done()
                return

            command = commands.get(cmd_name)
            if command is None:
                state.ui.print(
                    f"Unknown command: /{cmd_name}.\n{commands.format_help()}"
                )
                state.ui.done()
                return

            try:
                await command.execute(state.engine, args)
                # After /import, notify the frontend to reload conversation history
                # so the imported session appears just like a resumed one.
                if cmd_name == "import" and state.engine.session_id is not None:
                    state.session_id = state.engine.session_id
                    state._has_chat_turn = True
                    frontend_messages = _convert_conversation_for_frontend(
                        state.engine.conversation
                    )
                    await ws.send_json(
                        {
                            "type": "session_loaded",
                            "session_id": state.session_id,
                            "messages": frontend_messages,
                        }
                    )
            except Exception as e:
                state.ui.print(f"Error executing /{cmd_name}: {e}")
            state.ui.done()
            return

        # Normal chat flow
        await state.engine.run(text)
        state.ui.done()

        # Generate title after the very first chat turn
        if not state._has_chat_turn and state.session_id is not None:
            state._has_chat_turn = True
            assistant_reply = ""
            for msg in reversed(state.engine.messages):
                if msg.get("role") == "assistant":
                    content = msg.get("content", "") or ""
                    assistant_reply = content
                    break
            if assistant_reply:
                title = await _generate_title(state.llm, text, assistant_reply)
                state.session_manager.save_session(
                    state.session_id,
                    conversation=state.engine.conversation,
                    extra_metadata={"description": title},
                    message_count=len(state.engine.messages),
                )
                await ws.send_json(
                    {"type": "status", "message": f"Session title: {title}"}
                )

    except asyncio.CancelledError:
        state.ui.print("\nInterrupted.")
        state.ui.done()
    except Exception as e:
        state.ui.print_error(str(e))
        traceback.print_exc()
        state.ui.done()


# ------------------------------------------------------------------
# HTTP helpers
# ------------------------------------------------------------------
@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


# ------------------------------------------------------------------
# Entrypoint
# ------------------------------------------------------------------
def main() -> None:
    import uvicorn
    import os
    import sys

    port = int(os.environ.get("AGENT_PORT", "8765"))
    host = os.environ.get("AGENT_HOST", "127.0.0.1")
    reload = os.environ.get("AGENT_RELOAD", "").lower() in ("1", "true", "yes")

    if reload:
        # Ensure project root is in sys.path so uvicorn reload supervisor
        # can import src.api_server:app
        project_root = Path(__file__).resolve().parent.parent
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
        uvicorn.run(
            "src.api_server:app",
            host=host,
            port=port,
            log_level="warning",
            reload=True,
            reload_dirs=[str(project_root / "src")],
        )
    else:
        uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
