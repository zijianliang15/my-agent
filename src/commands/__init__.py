"""Slash commands for the agent CLI."""

from __future__ import annotations

from .base import Command, CommandRegistry
from .compact import CompactCommand
from .history import HistoryCommand
from .resume import ResumeCommand

__all__ = ["Command", "CommandRegistry", "CompactCommand", "HistoryCommand", "ResumeCommand"]
