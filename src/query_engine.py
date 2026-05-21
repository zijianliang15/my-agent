"""Query Engine - LLM interaction loop with tool calling."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .context import build_system_prompt
from .context_manager import ContextManager
from .llm.base import LLMClient, ToolCallChunk, UsageInfo
from .llm.model_config import get_model_context_window
from .permissions import PermissionManager
from .session_manager import SessionManager
from .tools.base import ToolRegistry
from .ui.console import ConsoleUI
from .workspace_memory import WorkspaceMemory


# Prefix used to identify injected todo messages in the messages array
_TODO_MSG_PREFIX = "[Current TODOs]"


class QueryEngine:
    """Orchestrates the conversation loop with an LLM and tools."""

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry,
        permissions: PermissionManager,
        ui: ConsoleUI,
        workspace_memory: WorkspaceMemory | None = None,
        session_manager: SessionManager | None = None,
        session_id: str | None = None,
        max_context_window: int | None = None,
        provider: str = "openai",
        max_tool_rounds: int = 10,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.permissions = permissions
        self.ui = ui
        self.messages: list[dict[str, Any]] = []
        self._pending_disk_messages: list[dict[str, Any]] = []
        self.conversation: list[dict[str, Any]] = []
        self.todos: list[dict[str, Any]] = []
        self.session_manager = session_manager
        self.session_id = session_id
        self._total_usage = UsageInfo()
        self.max_tool_rounds = max_tool_rounds
        self.statistics_enabled = False

        if max_context_window is None:
            max_context_window = get_model_context_window(provider, llm.model)

        self.max_context_window = max_context_window

        if session_manager is not None and session_id is not None:
            self._init_session_memory()
        else:
            # Legacy path (e.g. tests) without session persistence
            archive_dir = (
                workspace_memory.base_dir / "archive" / "conversations"
                if workspace_memory
                else Path(".agent_memory") / "archive" / "conversations"
            )
            self.system_prompt = build_system_prompt()
            self.context_manager = ContextManager(
                llm=llm,
                max_context_window=max_context_window,
                archive_dir=archive_dir,
            )

    def _init_session_memory(self) -> None:
        """Initialise context manager for the current session."""
        session_dir = self.session_manager.get_session_dir(self.session_id)
        archive_dir = session_dir / "archive" / "conversations"
        self.system_prompt = build_system_prompt()
        self.context_manager = ContextManager(
            llm=self.llm,
            max_context_window=self.max_context_window,
            archive_dir=archive_dir,
        )

    def load_session(self, session_id: str) -> None:
        """Switch to a different session, loading its context."""
        if self.session_manager is None:
            self.ui.print_error("Session manager not available.")
            return
        # Only save current session if we are actually switching to a different session
        if self.session_id is not None and self.session_id != session_id:
            self._save_session()
        self.session_id = session_id
        messages, conversation, metadata = self.session_manager.load_session(session_id)
        self.messages = messages
        # Detect and recover from corrupted conversation.json that was
        # mistakenly written with raw messages (contains "role" keys)
        # instead of the conversation log format.
        if conversation and isinstance(conversation, list):
            if any(
                isinstance(item, dict) and "role" in item for item in conversation
            ):
                conversation = []
        self.conversation = conversation
        # Restore total usage if available
        usage_meta = metadata.get("usage", {})
        if usage_meta:
            self._total_usage = UsageInfo(
                prompt_tokens=usage_meta.get("prompt_tokens", 0),
                completion_tokens=usage_meta.get("completion_tokens", 0),
                total_tokens=usage_meta.get("total_tokens", 0),
            )
        # Restore todo list if available
        self.todos = metadata.get("todos", [])
        # Sync todos into the todo tool so it doesn't start empty
        todo_tool = self.tools.get("todo")
        if todo_tool is not None:
            todo_tool.todos = list(self.todos)
            todo_tool._next_id = max((t["id"] for t in self.todos), default=0) + 1
        self._init_session_memory()
        self._save_session()

    def _save_session(self) -> None:
        if self.session_manager is not None and self.session_id is not None:
            extra_metadata = {
                "usage": {
                    "prompt_tokens": self._total_usage.prompt_tokens,
                    "completion_tokens": self._total_usage.completion_tokens,
                    "total_tokens": self._total_usage.total_tokens,
                },
                "todos": self.todos,
            }
            # Flush pending messages to disk incrementally
            if self._pending_disk_messages:
                self.session_manager.append_messages(
                    self.session_id, self._pending_disk_messages
                )
                self._pending_disk_messages.clear()
            self.session_manager.save_session(
                self.session_id,
                conversation=self.conversation,
                extra_metadata=extra_metadata,
                message_count=len(self.messages),
            )

    @staticmethod
    def _is_todo_msg(msg: dict[str, Any]) -> bool:
        content = msg.get("content", "") or ""
        return msg.get("role") == "user" and content.startswith(_TODO_MSG_PREFIX)

    @staticmethod
    def _sanitize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Strip private underscore-prefixed fields and system messages before sending to LLM.

        The real system prompt is passed via the dedicated `system` parameter,
        so any system-role messages in the conversation history (including
        boundary markers) should not be sent to the model.

        Also filters out orphaned tool messages that lack a preceding assistant
        message with matching tool_calls, which can happen if context compression
        splits an assistant/tool pair.
        """
        sanitized: list[dict[str, Any]] = []
        for m in messages:
            if m.get("role") == "system":
                continue
            raw = {k: v for k, v in m.items() if not k.startswith("_")}
            if m.get("role") == "tool":
                tool_call_id = m.get("tool_call_id")
                found = False
                for prev in reversed(sanitized):
                    if prev.get("role") == "assistant" and prev.get("tool_calls"):
                        ids = [tc.get("id") for tc in prev["tool_calls"]]
                        if tool_call_id in ids:
                            found = True
                            break
                if not found:
                    continue  # skip orphaned tool result
            sanitized.append(raw)
        return sanitized

    def _inject_todo_messages(self) -> None:
        """Remove stale todo messages and append the current todo list."""
        self.messages = [m for m in self.messages if not self._is_todo_msg(m)]
        self._pending_disk_messages = [
            m for m in self._pending_disk_messages if not self._is_todo_msg(m)
        ]
        if self.todos:
            lines = [_TODO_MSG_PREFIX]
            for todo in self.todos:
                icon = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}.get(
                    todo["status"], "[ ]"
                )
                lines.append(f"  {icon} #{todo['id']}: {todo['content']}")
            todo_msg = {"role": "user", "content": "\n".join(lines)}
            self.messages.append(todo_msg)
            self._pending_disk_messages.append(todo_msg)

    def _record_conversation(
        self, user_input: str, assistant_output: str, tools: list[str]
    ) -> None:
        """Append a round to the conversation log, keeping only the last 50."""
        # Extract reasoning from the most recent assistant message
        reasoning = ""
        for m in reversed(self.messages):
            if m.get("role") == "assistant" and m.get("reasoning_content"):
                reasoning = m["reasoning_content"]
                break

        self.conversation.append(
            {
                "user": user_input,
                "output": assistant_output,
                "reasoning": reasoning,
                "tools": tools,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        if len(self.conversation) > 50:
            self.conversation = self.conversation[-50:]

    def _accumulate_usage(self) -> None:
        """Accumulate the last LLM call's usage into session totals."""
        if self.llm.last_usage:
            self._total_usage.prompt_tokens += self.llm.last_usage.prompt_tokens
            self._total_usage.completion_tokens += self.llm.last_usage.completion_tokens
            self._total_usage.total_tokens += self.llm.last_usage.total_tokens

    def _tool_can_parallel(self, call: ToolCallChunk) -> bool:
        tool = self.tools.get(call.name)
        return getattr(tool, "can_parallel", False) if tool else True

    def _can_run_tool_now(self, call: ToolCallChunk, running_parallel: dict[str, bool]) -> bool:
        new_parallel = self._tool_can_parallel(call)
        if not new_parallel:
            return len(running_parallel) == 0
        for p in running_parallel.values():
            if not p:
                return False
        return True

    async def _execute_single_tool(
        self, call: ToolCallChunk, permission_lock: asyncio.Lock
    ) -> dict[str, Any]:
        """Execute a single tool call and return the tool result message dict."""
        tool = self.tools.get(call.name)
        if tool is None:
            result = f"Error: unknown tool '{call.name}'"
        else:
            try:
                args = json.loads(call.arguments) if call.arguments else {}
            except json.JSONDecodeError:
                result = f"Error: invalid JSON arguments for {call.name}"
                args = {}
                tool = None

        tool_start = time.time() if self.statistics_enabled else None
        if tool is not None:
            if call.name == "todo":
                tool.todos = list(self.todos)

            async with permission_lock:
                approved = await self.permissions.check(call.name, args)
            if not approved:
                result = f"Tool '{call.name}' was denied by user."
            else:
                try:
                    result = await tool.execute(**args)
                except Exception as e:
                    result = f"Error executing {call.name}: {e}"

            if call.name == "todo":
                self.todos = list(tool.todos)

        tool_duration_ms = None
        if self.statistics_enabled and tool_start is not None:
            tool_duration_ms = int((time.time() - tool_start) * 1000)

        from .result_offload import (
            ALLOWLIST,
            TRUNCATE_LIMIT,
            offload_result,
            should_offload,
            truncate_content,
        )

        if should_offload(result, call.name):
            result = await offload_result(call.name, result)
        elif call.name not in ALLOWLIST and len(result) > TRUNCATE_LIMIT:
            result = truncate_content(result) + (
                "\n\n[Content truncated due to length. "
                "Use file_read to read the full file if applicable.]"
            )

        self.ui.print_tool_result(call.name, result)
        tool_msg: dict[str, Any] = {
            "tool_call_id": call.id,
            "role": "tool",
            "name": call.name,
            "content": result,
        }
        if tool_duration_ms is not None:
            tool_msg["duration"] = tool_duration_ms
        return tool_msg

    async def run(self, user_input: str) -> None:
        """Process a single user turn, handling any tool calls."""
        user_msg = {"role": "user", "content": user_input}
        self.messages.append(user_msg)
        self._pending_disk_messages.append(user_msg)

        # Context compression (semantic summarization when over 85% threshold)
        self.messages = await self.context_manager.compress(self.messages)
        # Persist the full compressed state at once so boundary compactMeta
        # references the correct preserved range.  Overwriting is necessary
        # because only appending the meta messages leaves _wrap_messages()
        # with no preserved context.
        if self.session_manager is not None and self.session_id is not None:
            self.session_manager.overwrite_messages(self.session_id, self.messages)
            self._pending_disk_messages.clear()

        # Inject current todo list AFTER compression so it is never lost
        self._inject_todo_messages()

        # Persist compressed state + todos immediately
        self._save_session()

        tools_used: list[str] = []
        assistant_reply = ""
        tool_rounds = 0

        while True:
            # Re-inject todos before each LLM call in case tool execution changed them
            self._inject_todo_messages()

            completed_tool_calls: list[ToolCallChunk] = []
            running_tasks: dict[str, asyncio.Task] = {}
            running_parallel: dict[str, bool] = {}
            pending_calls: list[ToolCallChunk] = []
            tool_results_map: dict[str, dict[str, Any]] = {}
            permission_lock = asyncio.Lock()

            current_call: dict[str, Any] | None = None

            async def _submit_call(call: ToolCallChunk) -> None:
                if self._can_run_tool_now(call, running_parallel):
                    task = asyncio.create_task(_run_and_cleanup(call))
                    running_tasks[call.id] = task
                    running_parallel[call.id] = self._tool_can_parallel(call)
                else:
                    pending_calls.append(call)

            async def _run_and_cleanup(call: ToolCallChunk) -> None:
                try:
                    result_msg = await self._execute_single_tool(call, permission_lock)
                    tool_results_map[call.id] = result_msg
                finally:
                    running_tasks.pop(call.id, None)
                    running_parallel.pop(call.id, None)
                    await _drain_pending()

            async def _drain_pending() -> None:
                i = 0
                while i < len(pending_calls):
                    call = pending_calls[i]
                    if self._can_run_tool_now(call, running_parallel):
                        pending_calls.pop(i)
                        task = asyncio.create_task(_run_and_cleanup(call))
                        running_tasks[call.id] = task
                        running_parallel[call.id] = self._tool_can_parallel(call)
                    else:
                        i += 1

            assistant_content = ""
            call_start = time.time() if self.statistics_enabled else None
            async for chunk in self.llm.stream_chat(
                messages=self._sanitize_messages(self.messages),
                tools=self.tools.definitions(),
                system=self.system_prompt,
            ):
                await asyncio.sleep(0)  # yield control to allow cancellation
                if chunk.type == "content":
                    assistant_content += chunk.content
                    self.ui.print_stream(chunk.content)
                elif chunk.type == "tool_call":
                    if chunk.id and chunk.name:
                        if current_call:
                            completed = ToolCallChunk(
                                id=current_call["id"],
                                name=current_call["name"],
                                arguments=current_call.get("arguments", ""),
                            )
                            completed_tool_calls.append(completed)
                            await _submit_call(completed)
                        current_call = {"id": chunk.id, "name": chunk.name, "arguments": chunk.arguments or ""}
                    elif current_call and chunk.arguments:
                        current_call["arguments"] += chunk.arguments

            if current_call:
                completed = ToolCallChunk(
                    id=current_call["id"],
                    name=current_call["name"],
                    arguments=current_call.get("arguments", ""),
                )
                completed_tool_calls.append(completed)
                await _submit_call(completed)

            # Accumulate actual token usage from this LLM call
            self._accumulate_usage()

            call_duration_ms: int | None = None
            if self.statistics_enabled and call_start is not None:
                call_duration_ms = int((time.time() - call_start) * 1000)

            if not completed_tool_calls:
                self.ui.print_stream("\n")
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": assistant_content}
                if self.llm.reasoning_content:
                    assistant_msg["reasoning_content"] = self.llm.reasoning_content
                    self.llm.reasoning_content = None
                if call_duration_ms is not None:
                    assistant_msg["duration"] = call_duration_ms
                self.messages.append(assistant_msg)
                self._pending_disk_messages.append(assistant_msg)
                self.ui.assistant_done(call_duration_ms)
                assistant_reply = assistant_content
                break

            # Execute tools BEFORE checking limit so the current round is always completed
            self.ui.print_tool_calls(completed_tool_calls)

            # Wait for all running and pending tools to finish
            while running_tasks or pending_calls:
                if running_tasks:
                    await asyncio.wait(
                        set(running_tasks.values()),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                else:
                    await _drain_pending()
                    if not running_tasks and not pending_calls:
                        break
                    if not running_tasks:
                        await asyncio.sleep(0.01)

            tool_results = [tool_results_map[call.id] for call in completed_tool_calls]
            tools_used.extend([call.name for call in completed_tool_calls])

            # Append assistant's tool_calls placeholder and results
            # OpenAI format expects assistant message with tool_calls
            assistant_tool_calls = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments,
                    },
                }
                for call in completed_tool_calls
            ]
            assistant_msg = {"role": "assistant", "content": None, "tool_calls": assistant_tool_calls}
            if self.llm.reasoning_content:
                assistant_msg["reasoning_content"] = self.llm.reasoning_content
                self.llm.reasoning_content = None
            if call_duration_ms is not None:
                assistant_msg["duration"] = call_duration_ms
            self.messages.append(assistant_msg)
            self._pending_disk_messages.append(assistant_msg)
            self.messages.extend(tool_results)
            self._pending_disk_messages.extend(tool_results)
            self.ui.assistant_done(call_duration_ms)

            tool_rounds += 1
            if tool_rounds >= self.max_tool_rounds:
                self.ui.print_error(
                    f"\n[Tool loop limit reached] The agent has already used tools {tool_rounds} times. "
                    f"Stopping further tool calls to prevent an infinite loop."
                )
                # Force the LLM to answer without tools by injecting a system reminder
                limit_msg = {
                    "role": "system",
                    "content": (
                        "You have already used many tool calls. Stop calling tools now. "
                        "Answer the user directly based on the information you already have. "
                        "If you still cannot answer, honestly tell the user what you tried and why you cannot complete the request."
                    ),
                }
                self.messages.append(limit_msg)
                self._pending_disk_messages.append(limit_msg)
                # Re-run ONE final time without tools to force a text answer
                assistant_content = ""
                call_start = time.time() if self.statistics_enabled else None
                async for chunk in self.llm.stream_chat(
                    messages=self._sanitize_messages(self.messages),
                    tools=None,
                    system=self.system_prompt,
                ):
                    await asyncio.sleep(0)
                    if chunk.type == "content":
                        assistant_content += chunk.content
                        self.ui.print_stream(assistant_content)
                call_duration_ms = None
                if self.statistics_enabled and call_start is not None:
                    call_duration_ms = int((time.time() - call_start) * 1000)
                self.ui.print_stream("\n")
                assistant_msg = {"role": "assistant", "content": assistant_content}
                if self.llm.reasoning_content:
                    assistant_msg["reasoning_content"] = self.llm.reasoning_content
                    self.llm.reasoning_content = None
                if call_duration_ms is not None:
                    assistant_msg["duration"] = call_duration_ms
                self.messages.append(assistant_msg)
                self._pending_disk_messages.append(assistant_msg)
                self.ui.assistant_done(call_duration_ms)
                assistant_reply = assistant_content
                break

        self._record_conversation(user_input, assistant_reply, tools_used)
        self._save_session()
