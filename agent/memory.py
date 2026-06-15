"""Conversation memory backed by a local, persistent ChromaDB vector store.

Uses ChromaDB in persistent mode with its built-in default embedding function
(all-MiniLM-L6-v2, run locally — no OpenAI key required). Data is written to
``config.CHROMA_PERSIST_DIR`` (``./data/chromadb/``) so memories survive across
sessions: close and reopen the app and the collection is still there.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime

import chromadb

import config

logger = logging.getLogger(__name__)


class MemoryStore:
    """Persistent vector store for conversation memories."""

    def __init__(self) -> None:
        """Open (or create) the persistent ChromaDB collection.

        ``PersistentClient`` creates the storage directory if it does not exist
        and reloads any previously stored data, giving cross-session memory.
        """
        self.client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)
        # No embedding_function passed -> ChromaDB uses its default
        # (all-MiniLM-L6-v2), which runs locally.
        self.collection = self.client.get_or_create_collection(
            name=config.MEMORY_COLLECTION
        )

    def store(self, text: str, metadata: dict | None = None) -> None:
        """Embed and store a text chunk with timestamp metadata.

        Args:
            text: The text to remember. Blank text is ignored.
            metadata: Optional extra metadata merged with the timestamp.
        """
        if not text or not text.strip():
            return

        meta = {"timestamp": datetime.now().isoformat(timespec="seconds")}
        if metadata:
            meta.update(metadata)

        try:
            self.collection.add(
                documents=[text],
                metadatas=[meta],
                ids=[uuid.uuid4().hex],  # unique id per memory
            )
        except Exception as exc:  # never let memory writes break the conversation
            logger.warning("Failed to store memory: %s", exc)

    def retrieve(self, query: str, n_results: int = 3) -> list[str]:
        """Return the top-N most relevant past memories for a query.

        Args:
            query: The text to search against (typically the user's input).
            n_results: Maximum number of memories to return.

        Returns:
            A list of memory strings, most relevant first (possibly empty).
        """
        if not query or not query.strip():
            return []

        # query() on an empty collection can error; guard with a count check.
        try:
            available = self.collection.count()
            if available == 0:
                return []
            result = self.collection.query(
                query_texts=[query],
                n_results=min(n_results, available),
            )
        except Exception as exc:
            logger.warning("Failed to retrieve memories: %s", exc)
            return []

        # query() returns lists-of-lists keyed by query; we sent one query.
        documents = (result.get("documents") or [[]])[0]
        return documents

    def store_conversation_turn(self, role: str, content: str) -> None:
        """Store a single conversation turn with its role and a timestamp.

        Args:
            role: Who produced the turn, e.g. ``"user"`` or ``"assistant"``.
            content: The text of the turn.
        """
        self.store(content, metadata={"role": role})

    def count(self) -> int:
        """Return the total number of stored memories."""
        try:
            return self.collection.count()
        except Exception as exc:
            logger.warning("Failed to count memories: %s", exc)
            return 0

    def recent(self, n: int = 5) -> list[tuple[str, dict]]:
        """Return the most recently stored memories, newest first.

        Args:
            n: Maximum number of memories to return.

        Returns:
            A list of ``(document, metadata)`` tuples ordered by timestamp
            descending (possibly empty).
        """
        try:
            data = self.collection.get(include=["documents", "metadatas"])
        except Exception as exc:
            logger.warning("Failed to read recent memories: %s", exc)
            return []

        documents = data.get("documents") or []
        metadatas = data.get("metadatas") or []
        items = list(zip(documents, metadatas))
        # Timestamps are ISO strings, so lexicographic sort == chronological.
        items.sort(key=lambda pair: (pair[1] or {}).get("timestamp", ""), reverse=True)
        return items[:n]
