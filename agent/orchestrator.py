"""The shared agent brain — used by both text mode (main.py) and voice mode
(jarvis.py).

One :class:`Orchestrator` owns the complete agent cycle for a session:

    text -> retrieve memories -> build messages -> call LLM ->
    (run chained tool calls) -> respond -> store memory

It is I/O-agnostic: callers just feed it a string via :meth:`process` and get a
string back. Errors at every level (network, API, tool crashes) are caught so a
single turn can fail without taking down the session.

Use :func:`build_orchestrator` to construct a ready-to-use instance (validates
config, builds the tool registry, opens the memory store).
"""

from __future__ import annotations

import logging

from typing import Iterator

import config
from agent.llm import complete_tool_call, send_message, send_message_streaming
from agent.memory import MemoryStore
from agent.tools import ToolRegistry
from tools import notes, system_info, weather

logger = logging.getLogger(__name__)

# Tool modules whose `TOOLS` lists are registered at startup.
TOOL_MODULES = (system_info, weather, notes)

# Keep the session context bounded: at most this many user-initiated turns.
MAX_HISTORY_TURNS = 20
# Safety valve so a misbehaving model can't loop forever on tool calls.
MAX_TOOL_STEPS = 10


def build_registry() -> ToolRegistry:
    """Create a tool registry and register every tool from the tool modules."""
    registry = ToolRegistry()
    for module in TOOL_MODULES:
        for tool in module.TOOLS:
            registry.register(tool["name"], tool["func"], tool["schema"])
    return registry


def build_orchestrator() -> "Orchestrator":
    """Validate config and build an Orchestrator with tools + memory wired up."""
    config.validate()
    registry = build_registry()
    memory = MemoryStore()
    return Orchestrator(registry, memory)


def _trim_history(history: list[dict], max_turns: int = MAX_HISTORY_TURNS) -> list[dict]:
    """Trim history to the last ``max_turns`` user-initiated turns.

    Cutting on ``user`` message boundaries keeps each turn's assistant/tool
    message chain intact, which the API requires when the history is replayed.
    """
    user_indices = [i for i, m in enumerate(history) if m.get("role") == "user"]
    if len(user_indices) <= max_turns:
        return history
    return history[user_indices[-max_turns]:]


class Orchestrator:
    """Drives one session: tools + memory + conversation history."""

    def __init__(self, registry: ToolRegistry, memory: MemoryStore) -> None:
        self.registry = registry
        self.memory = memory
        self.tool_schemas = registry.get_schemas()
        # Session history of message dicts (no system message; that is rebuilt
        # each turn so we can fold in freshly-retrieved memories).
        self.history: list[dict] = []
        # Set True when the most recent turn invoked a tool (voice mode uses
        # this to label TTFA: tool-call turns are expected to be slower).
        self.last_turn_used_tools: bool = False

    # -- public API ---------------------------------------------------------
    def process(self, text: str) -> str:
        """Run the full agent cycle for one user turn and return the reply.

        Retrieves relevant memories, calls the LLM (resolving any chained tool
        calls), stores the exchange, and returns the final text response. This
        is the single shared entry point for both text and voice modes.
        """
        # Retrieve relevant memories (best-effort).
        try:
            memories = self.memory.retrieve(text, n_results=3)
        except Exception as exc:
            logger.warning("Memory retrieval failed: %s", exc)
            memories = []

        # Build the messages array: system prompt + memory + history.
        system_content = config.SYSTEM_PROMPT
        if memories:
            system_content += (
                "\n\nRelevant context from past conversations:\n"
                + "\n".join(f"- {m}" for m in memories)
            )
        messages = [{"role": "system", "content": system_content}] + self.history

        # Call the LLM and resolve any (chained) tool calls.
        response, ok = self._run_agent(text, messages)

        # Persist the updated session history (drop the system message).
        self.history = _trim_history(messages[1:])

        # Store the exchange — but never store failed turns.
        if ok:
            self._store_exchange(text, response)

        return response

    def process_streaming(self, text: str) -> Iterator[str]:
        """Streaming variant of :meth:`process` for low-latency voice mode.

        Yields complete sentences as the LLM produces them (so TTS can start
        speaking immediately), runs the same memory retrieval, tool execution,
        and memory storage as :meth:`process`. Memory is stored once the caller
        has fully consumed the generator.
        """
        self.last_turn_used_tools = False

        # Retrieve relevant memories (best-effort).
        try:
            memories = self.memory.retrieve(text, n_results=3)
        except Exception as exc:
            logger.warning("Memory retrieval failed: %s", exc)
            memories = []

        # Build the messages array: system prompt + memory + history.
        system_content = config.SYSTEM_PROMPT
        if memories:
            system_content += (
                "\n\nRelevant context from past conversations:\n"
                + "\n".join(f"- {m}" for m in memories)
            )
        messages = [{"role": "system", "content": system_content}] + self.history

        # Stream sentences out, collecting the full text for memory storage.
        parts: list[str] = []
        try:
            for sentence in send_message_streaming(
                text,
                messages,
                self.tool_schemas,
                execute_tool=self._safe_execute,
            ):
                parts.append(sentence)
                yield sentence
        finally:
            # Persist the updated session history even if the consumer stops early.
            self.history = _trim_history(messages[1:])

        # Store the exchange after a full, successful turn.
        response = " ".join(parts).strip()
        if response:
            self._store_exchange(text, response)

    def _safe_execute(self, name: str, args: dict) -> str:
        """Run a tool by name, recording that this turn used a tool."""
        self.last_turn_used_tools = True
        try:
            return self.registry.execute(name, args)
        except Exception as exc:
            return f"Error running tool '{name}': {exc}"

    def clear_history(self) -> None:
        """Reset the in-session conversation history (memory is untouched)."""
        self.history = []

    def recent_memories(self, n: int = 5) -> str:
        """Format the last ``n`` stored memories for display."""
        items = self.memory.recent(n)
        if not items:
            return "No memories stored yet."
        lines = []
        for document, meta in items:
            meta = meta or {}
            role = meta.get("role", "?")
            stamp = meta.get("timestamp", "")
            lines.append(f"[{stamp}] {role}: {document}")
        return "\n".join(lines)

    # -- internals ----------------------------------------------------------
    def _run_agent(self, user_input: str, messages: list[dict]) -> tuple[str, bool]:
        """Send the turn and loop over tool calls until a final text reply.

        Returns (response_text, ok). ``ok`` is False when an API/LLM error
        ended the turn, so the caller can skip storing it.
        """
        result = send_message(user_input, messages, self.tool_schemas)

        steps = 0
        while result["type"] == "tool_call":
            if steps >= MAX_TOOL_STEPS:
                return ("Stopped: too many chained tool calls.", False)
            steps += 1

            # Execute the tool. The registry never raises, but guard anyway.
            try:
                output = self.registry.execute(
                    result["tool_name"], result["tool_arguments"]
                )
            except Exception as exc:
                output = f"Error running tool '{result['tool_name']}': {exc}"

            # Feed the result back; the model may chain another tool call.
            result = complete_tool_call(
                messages,
                result["assistant_message"],
                result["tool_call_id"],
                output,
                self.tool_schemas,
            )

        if result["type"] == "error":
            return (f"(LLM error) {result['content']}", False)
        return (result["content"], True)

    def _store_exchange(self, user_input: str, response: str) -> None:
        """Store both sides of the exchange in memory (best-effort)."""
        try:
            self.memory.store_conversation_turn("user", user_input)
            self.memory.store_conversation_turn("assistant", response)
        except Exception as exc:
            logger.warning("Failed to store exchange: %s", exc)
