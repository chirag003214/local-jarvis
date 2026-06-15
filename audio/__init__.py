"""Audio / voice-mode package for local-jarvis.

The pipeline is modular so each stage can be hot-swapped (local <-> cloud)
without touching the orchestrator:

    wake_word -> vad -> stt -> (agent) -> tts

- :mod:`audio.wake_word` — Porcupine wake-word detection ("jarvis").
- :mod:`audio.vad`       — Silero Voice Activity Detection (speech start/stop).
- :mod:`audio.stt`       — faster-whisper speech-to-text (local, GPU optional).
- :mod:`audio.tts`       — Piper (local) or ElevenLabs (cloud) text-to-speech.
- :mod:`audio.echo_test` — mic -> STT -> TTS smoke test (PRD Step 2).

Heavy/GPU model loading is deferred (see the TODOs in each module) and audio
backends are imported lazily, so importing this package is cheap and does not
require the audio dependencies to be installed.
"""
