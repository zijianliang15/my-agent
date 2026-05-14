"""Session management for the agent.

Each run creates a new session with a unique ID and its own memory directory.
Recent sessions are tracked in an index file for quick resumption.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


MAX_SESSIONS = 50


class SessionManager:
    """Manages conversation sessions: creation, persistence, listing, loading."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        self.base_dir = Path(base_dir).resolve() if base_dir else Path(".agent_memory").resolve()
        self.sessions_dir = self.base_dir / "sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.index_file = self.base_dir / "sessions_index.json"

    @staticmethod
    def _new_session_id() -> str:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        uid = uuid.uuid4().hex[:6]
        return f"{ts}_{uid}"

    def create_session(self) -> str:
        """Create a new session directory and return its ID."""
        session_id = self._new_session_id()
        session_dir = self.sessions_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        (session_dir / "archive").mkdir(exist_ok=True)

        metadata = {
            "session_id": session_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "last_active_at": datetime.now(timezone.utc).isoformat(),
            "message_count": 0,
            "token_count": 0,
            "description": "(new session)",
        }
        self._write_metadata(session_id, metadata)
        self._update_index(metadata)
        return session_id

    def get_session_dir(self, session_id: str) -> Path:
        return self.sessions_dir / session_id

    def save_session(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        history: list[dict[str, Any]] | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> None:
        """Persist messages, history and update metadata for a session."""
        session_dir = self.get_session_dir(session_id)
        session_dir.mkdir(parents=True, exist_ok=True)

        messages_file = session_dir / "messages.json"
        messages_file.write_text(
            json.dumps(messages, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if history is not None:
            history_file = session_dir / "history.json"
            history_file.write_text(
                json.dumps(history, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        metadata = self._read_metadata(session_id)
        metadata["last_active_at"] = datetime.now(timezone.utc).isoformat()
        metadata["message_count"] = len(messages)
        description = self._extract_description(messages)
        if description and description != "(empty session)":
            metadata["description"] = description
        if extra_metadata:
            metadata.update(extra_metadata)
        # Sync usage.total_tokens to token_count for index consistency
        usage = metadata.get("usage", {})
        if isinstance(usage, dict) and usage.get("total_tokens"):
            metadata["token_count"] = usage["total_tokens"]
        self._write_metadata(session_id, metadata)
        self._update_index(metadata)

    def load_session(
        self, session_id: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        """Load messages, history and metadata for a session."""
        session_dir = self.get_session_dir(session_id)
        messages_file = session_dir / "messages.json"
        history_file = session_dir / "history.json"
        metadata = self._read_metadata(session_id)

        if messages_file.exists():
            messages = json.loads(messages_file.read_text(encoding="utf-8"))
        else:
            messages = []

        if history_file.exists():
            history = json.loads(history_file.read_text(encoding="utf-8"))
        else:
            history = []
        return messages, history, metadata

    def list_sessions(self, limit: int = MAX_SESSIONS) -> list[dict[str, Any]]:
        """Return recent sessions sorted by last_active_at desc."""
        index = self._read_index()
        index.sort(key=lambda x: x.get("last_active_at", ""), reverse=True)
        return index[:limit]

    def delete_session(self, session_id: str) -> bool:
        """Delete a session directory and remove it from the index.

        Returns True if the session was found and deleted, False otherwise.
        """
        session_dir = self.get_session_dir(session_id)
        if not session_dir.exists():
            return False

        import shutil

        shutil.rmtree(session_dir)

        index = self._read_index()
        index = [e for e in index if e.get("session_id") != session_id]
        self._write_index(index)
        return True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _read_metadata(self, session_id: str) -> dict[str, Any]:
        path = self.get_session_dir(session_id) / "metadata.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return {}

    def _write_metadata(self, session_id: str, metadata: dict[str, Any]) -> None:
        path = self.get_session_dir(session_id) / "metadata.json"
        path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _read_index(self) -> list[dict[str, Any]]:
        if self.index_file.exists():
            return json.loads(self.index_file.read_text(encoding="utf-8"))
        return []

    def _write_index(self, index: list[dict[str, Any]]) -> None:
        self.index_file.write_text(
            json.dumps(index, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _update_index(self, metadata: dict[str, Any]) -> None:
        index = self._read_index()
        # Remove existing entry with same session_id
        index = [e for e in index if e.get("session_id") != metadata["session_id"]]
        # Add new entry (keep only key fields to keep index small)
        index_entry = {
            "session_id": metadata["session_id"],
            "created_at": metadata.get("created_at", ""),
            "last_active_at": metadata.get("last_active_at", ""),
            "message_count": metadata.get("message_count", 0),
            "description": metadata.get("description", ""),
        }
        index.append(index_entry)
        # Sort by last_active_at desc and keep MAX_SESSIONS
        index.sort(key=lambda x: x.get("last_active_at", ""), reverse=True)
        index = index[:MAX_SESSIONS]
        self._write_index(index)

    @staticmethod
    def _extract_description(messages: list[dict[str, Any]]) -> str:
        for m in messages:
            if m.get("role") == "user" and m.get("content"):
                content = str(m["content"]).strip()
                if content:
                    return content[:60] + "..." if len(content) > 60 else content
        return "(empty session)"
