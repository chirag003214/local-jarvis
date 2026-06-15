"""Tool registry and execution.

A :class:`ToolRegistry` holds the assistant's callable tools alongside their
OpenAI function-calling schemas. Each tool is a plain Python function that takes
a single ``dict`` of arguments and returns a ``str`` result.

The registry never raises out of :meth:`execute` — it returns an error string
instead, so a misbehaving tool can't crash the conversation loop.
"""

from __future__ import annotations

from typing import Any, Callable

# A tool is a function: dict (arguments) -> str (result).
ToolFunc = Callable[[dict], str]


class ToolRegistry:
    """Registers tools with their schemas and executes them by name."""

    def __init__(self) -> None:
        """Create an empty registry. Tools are added via :meth:`register`."""
        self._funcs: dict[str, ToolFunc] = {}
        self._schemas: dict[str, dict] = {}

    def register(self, name: str, func: ToolFunc, schema: dict) -> None:
        """Add a tool to the registry.

        Args:
            name: The tool name the LLM uses to call it. Must match the
                ``function.name`` inside ``schema``.
            func: The implementation: takes an arguments dict, returns a string.
            schema: The OpenAI function-calling schema describing the tool::

                {"type": "function",
                 "function": {"name": ..., "description": ..., "parameters": {...}}}
        """
        self._funcs[name] = func
        self._schemas[name] = schema

    def get_schemas(self) -> list[dict]:
        """Return the schemas of all registered tools (for the LLM request)."""
        return list(self._schemas.values())

    def execute(self, name: str, input_dict: dict | None = None) -> str:
        """Run a registered tool and return its result as a string.

        Args:
            name: The tool to run.
            input_dict: The arguments dict (as parsed from the model's JSON).

        Returns:
            The tool's string output, or a descriptive error string if the tool
            is unknown or raises.
        """
        func = self._funcs.get(name)
        if func is None:
            return f"Error: unknown tool '{name}'."

        try:
            result = func(input_dict or {})
        except Exception as exc:  # last-resort guard; tools handle their own errors
            return f"Error executing tool '{name}': {exc}"

        return result if isinstance(result, str) else str(result)

    def __len__(self) -> int:
        """Number of registered tools (used for the startup count)."""
        return len(self._funcs)
