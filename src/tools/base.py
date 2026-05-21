"""Base Tool abstraction and registry."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any, Callable, TypeVar

from pydantic import BaseModel


class Tool(ABC):
    """Abstract base class for all tools."""

    name: str = ""
    description: str = ""
    Input: type[BaseModel] | None = None
    can_parallel: bool = False

    @abstractmethod
    async def execute(self, **kwargs: Any) -> str:
        """Execute the tool with validated arguments and return a string result."""
        ...

    def schema(self) -> dict[str, Any]:
        """Return the JSON Schema for this tool's input."""
        if self.Input is None:
            return {"type": "object", "properties": {}}
        schema = self.Input.model_json_schema()
        # OpenAI/Anthropic expect a subset of JSON Schema
        return {
            "type": "object",
            "properties": schema.get("properties", {}),
            "required": schema.get("required", []),
        }

    def to_definition(self) -> dict[str, Any]:
        """Return the tool definition for LLM function calling."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.schema(),
            },
        }


F = TypeVar("F", bound=Callable[..., Any])


def tool(name: str, description: str) -> Callable[[F], F]:
    """Decorator to convert a function into a Tool."""

    def decorator(func: F) -> F:
        class _Tool(Tool):
            Input = None

            async def execute(self, **kwargs: Any) -> str:
                return str(await func(**kwargs) if callable(func) else func(**kwargs))

        _Tool.name = name
        _Tool.description = description
        # Attempt to infer Input schema from type hints if using pydantic
        return func

    return decorator


class ToolRegistry:
    """Registry for managing available tools."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool_instance: Tool) -> None:
        self._tools[tool_instance.name] = tool_instance

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def definitions(self) -> list[dict[str, Any]]:
        return [t.to_definition() for t in self._tools.values()]
