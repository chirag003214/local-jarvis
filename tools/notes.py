"""Personal notes tools, persisted to a local JSON file.

Notes are stored as a list of objects in ``config.NOTES_PATH``::

    [{"title": ..., "content": ..., "created": <ISO timestamp>}, ...]

All file and parsing errors are caught and returned as strings — these
functions never raise.
"""

from __future__ import annotations

import json
import os
from datetime import datetime

import config


def _load_notes() -> list[dict]:
    """Read notes from disk, returning an empty list if none exist yet."""
    if not os.path.exists(config.NOTES_PATH):
        return []
    with open(config.NOTES_PATH, "r", encoding="utf-8") as fh:
        content = fh.read().strip()
    if not content:
        return []
    return json.loads(content)


def _save_notes(notes: list[dict]) -> None:
    """Write the full notes list back to disk as pretty JSON."""
    with open(config.NOTES_PATH, "w", encoding="utf-8") as fh:
        json.dump(notes, fh, indent=2, ensure_ascii=False)


def save_note(args: dict | None = None) -> str:
    """Save a note with a title and content.

    Args:
        args: Dict with ``"title"`` and ``"content"`` keys.

    Returns:
        A confirmation message, or an error message.
    """
    args = args or {}
    title = str(args.get("title", "")).strip()
    content = str(args.get("content", "")).strip()
    if not title or not content:
        return "Error: both 'title' and 'content' are required to save a note."

    try:
        notes = _load_notes()
        notes.append(
            {
                "title": title,
                "content": content,
                "created": datetime.now().isoformat(timespec="seconds"),
            }
        )
        _save_notes(notes)
    except (OSError, ValueError) as exc:
        return f"Error saving note: {exc}"

    return f"Saved note '{title}'."


def search_notes(args: dict | None = None) -> str:
    """Search notes by substring across titles and content.

    Args:
        args: Dict with a ``"query"`` key.

    Returns:
        Matching notes formatted for display, or a 'no matches' message.
    """
    query = str((args or {}).get("query", "")).strip()
    if not query:
        return "Error: a 'query' is required to search notes."

    try:
        notes = _load_notes()
    except (OSError, ValueError) as exc:
        return f"Error reading notes: {exc}"

    needle = query.lower()
    matches = [
        note
        for note in notes
        if needle in note.get("title", "").lower()
        or needle in note.get("content", "").lower()
    ]
    if not matches:
        return f"No notes found matching '{query}'."

    return "\n".join(
        f"- {note['title']}: {note['content']}" for note in matches
    )


def list_notes(args: dict | None = None) -> str:
    """List the titles of all saved notes.

    Args:
        args: Unused; present to satisfy the tool calling convention.

    Returns:
        A bullet list of note titles, or a 'no notes' message.
    """
    try:
        notes = _load_notes()
    except (OSError, ValueError) as exc:
        return f"Error reading notes: {exc}"

    if not notes:
        return "No notes saved yet."

    return "\n".join(f"- {note.get('title', '(untitled)')}" for note in notes)


# --- Tool schemas (OpenAI function-calling format) --------------------------
SAVE_NOTE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "save_note",
        "description": "Save a personal note with a title and content.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Short title for the note."},
                "content": {"type": "string", "description": "The note body."},
            },
            "required": ["title", "content"],
        },
    },
}

SEARCH_NOTES_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_notes",
        "description": "Search saved notes by a substring query.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Text to search for."}
            },
            "required": ["query"],
        },
    },
}

LIST_NOTES_SCHEMA = {
    "type": "function",
    "function": {
        "name": "list_notes",
        "description": "List the titles of all saved notes.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

# Registered by main.py at startup: (name, func, schema).
TOOLS = [
    {"name": "save_note", "func": save_note, "schema": SAVE_NOTE_SCHEMA},
    {"name": "search_notes", "func": search_notes, "schema": SEARCH_NOTES_SCHEMA},
    {"name": "list_notes", "func": list_notes, "schema": LIST_NOTES_SCHEMA},
]
