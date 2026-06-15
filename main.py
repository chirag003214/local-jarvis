"""local-jarvis text mode — a terminal REPL over the shared agent brain.

The full agent cycle (memory + LLM + tools) lives in
:mod:`agent.orchestrator`, which voice mode (jarvis.py) reuses. This file is
just the text-mode I/O: read a line, call ``orchestrator.process``, print it.

Run with:

    python main.py
"""

from __future__ import annotations

import logging
import sys

from agent.orchestrator import Orchestrator, build_orchestrator

logger = logging.getLogger(__name__)


def _print_startup(orchestrator: Orchestrator) -> None:
    """Print the JARVIS startup banner."""
    print("JARVIS v0.1 — Text Mode")
    print(f"{len(orchestrator.registry)} tools loaded")
    print(f"{orchestrator.memory.count()} memories in ChromaDB")
    print("Ready.\n")


def _handle_command(command: str, orchestrator: Orchestrator) -> bool:
    """Handle a /command. Returns True if the loop should exit."""
    if command in {"/quit", "/exit"}:
        print("Jarvis offline.")
        return True
    if command == "/clear":
        orchestrator.clear_history()
        print("Conversation history cleared.\n")
        return False
    if command == "/memories":
        print(orchestrator.recent_memories(5) + "\n")
        return False
    print("Unknown command. Available: /clear, /memories, /quit\n")
    return False


def main() -> None:
    """Initialize Jarvis and run the REPL until the user exits."""
    # Ensure non-ASCII output (em dash, °C, …) renders on Windows terminals.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    # Startup: build the shared brain, then print the banner.
    try:
        orchestrator = build_orchestrator()
    except Exception as exc:
        print(f"Startup failed: {exc}")
        return

    _print_startup(orchestrator)

    while True:
        # (a) Get user input. Ctrl+C / Ctrl+D shut down gracefully.
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nJarvis offline.")
            break

        if not user_input:
            continue
        if user_input.startswith("/"):
            if _handle_command(user_input.lower(), orchestrator):
                break
            continue

        # Run the agent cycle. Nothing in here is allowed to crash the loop.
        try:
            response = orchestrator.process(user_input)
            print(f"jarvis> {response}\n")
        except KeyboardInterrupt:
            print("\nJarvis offline.")
            break
        except Exception as exc:
            logger.exception("Unexpected error handling input")
            print(f"jarvis> (something went wrong: {exc})\n")


if __name__ == "__main__":
    main()
