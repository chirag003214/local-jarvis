"""Configuration for local-jarvis.

Loads API keys and model settings from environment variables via python-dotenv.
Copy `.env.example` to `.env` and fill in your values.
"""

import os

from dotenv import load_dotenv

# Load variables from a local .env file (if present) into the environment.
load_dotenv()

# --- API keys ---------------------------------------------------------------
GROQ_API_KEY: str | None = os.getenv("GROQ_API_KEY")
WEATHER_API_KEY: str | None = os.getenv("WEATHER_API_KEY")

# --- Model configuration ----------------------------------------------------
# Groq exposes an OpenAI-compatible API. Default to a fast, capable model.
MODEL: str = os.getenv("JARVIS_MODEL", "llama-3.3-70b-versatile")
MAX_TOKENS: int = int(os.getenv("JARVIS_MAX_TOKENS", "1024"))
TEMPERATURE: float = float(os.getenv("JARVIS_TEMPERATURE", "1.0"))

# System prompt that defines the assistant's persona.
SYSTEM_PROMPT: str = (
    "You are Jarvis, a local AI assistant. You have access to memories from "
    "past conversations. Use them when relevant but don't mention the memory "
    "system to the user. Be concise, direct, and slightly witty. Never sugarcoat."
)

# --- Memory / vector store --------------------------------------------------
# Directory where ChromaDB persists conversation memory (kept under ./data/,
# which is git-ignored). Persists across sessions.
CHROMA_PERSIST_DIR: str = os.getenv("JARVIS_CHROMA_DIR", "./data/chromadb")
MEMORY_COLLECTION: str = "conversations"

# --- Notes ------------------------------------------------------------------
# File where personal notes are stored.
NOTES_PATH: str = os.getenv("JARVIS_NOTES_PATH", "./notes.json")

# --- Audio / voice mode -----------------------------------------------------
# No credentials needed: openWakeWord, Piper, and edge-tts are all key-free.

# Shared audio settings. 16 kHz mono is what openWakeWord, Silero VAD, and
# Whisper all expect, so the whole pipeline runs at this rate.
AUDIO_SAMPLE_RATE: int = 16000

# Wake word: a built-in openWakeWord model (e.g. "hey_jarvis").
WAKE_WORD: str = os.getenv("JARVIS_WAKE_WORD", "hey_jarvis")
WAKE_WORD_THRESHOLD: float = float(os.getenv("JARVIS_WAKE_THRESHOLD", "0.5"))

# Speech-to-text (faster-whisper). Model size: tiny/base/small/medium/large-v3.
WHISPER_MODEL_SIZE: str = os.getenv("JARVIS_WHISPER_MODEL", "base")
WHISPER_DEVICE: str = os.getenv("JARVIS_WHISPER_DEVICE", "auto")  # auto/cpu/cuda

# Text-to-speech backend: "piper" (local, default) or "edge" (online edge-tts).
TTS_BACKEND: str = os.getenv("JARVIS_TTS_BACKEND", "piper")
# Path to a Piper voice .onnx model (its .onnx.json must sit beside it).
PIPER_MODEL_PATH: str = os.getenv("JARVIS_PIPER_MODEL", "")
# edge-tts voice (e.g. "en-US-GuyNeural" or the British "en-GB-RyanNeural").
EDGE_VOICE: str = os.getenv("JARVIS_EDGE_VOICE", "en-US-GuyNeural")


def validate() -> None:
    """Raise a clear error if required configuration is missing."""
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
        )
