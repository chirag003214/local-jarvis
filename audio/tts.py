"""Text-to-speech with two hot-swappable backends.

Both backends are exposed through one :class:`TextToSpeech` class so the rest
of the app can switch local <-> online by changing a single argument:

- ``backend="piper"`` — fully local, free, offline, no API key (the MVP default).
- ``backend="edge"``  — Microsoft Edge online TTS (``edge_tts``): natural neural
  voices, free, no API key. Async + streaming, which matters for the Step 3B
  latency work. Falls back to Piper automatically when offline.

Each backend implements a common internal ``_synthesize(text) -> int16 audio``
at ``self.sample_rate``, so playback (and the streaming path) is shared.

    tts = TextToSpeech()                 # Piper, en_US-lessac-medium
    tts = TextToSpeech(backend="edge")   # en-US-GuyNeural (online)
    tts.speak("Hello, I am Jarvis.")
    tts.speak_streaming(text_chunks)     # Step 3: speak as chunks arrive
"""

from __future__ import annotations

import asyncio
import io
import logging
import queue
import threading
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

import config

logger = logging.getLogger(__name__)

# Default local Piper voice — a clear, good-quality US English voice.
_DEFAULT_PIPER_VOICE = "en_US-lessac-medium"
# Where Piper voices are downloaded/cached (git-ignored under ./data/).
_PIPER_VOICE_DIR = Path("./data/piper")

# Default edge-tts voice. "en-US-GuyNeural" is a natural US male voice;
# "en-GB-RyanNeural" (British) is a more Jarvis-like alternative.
_DEFAULT_EDGE_VOICE = "en-US-GuyNeural"
# edge-tts streams 24 kHz mono MP3 by default.
_EDGE_SAMPLE_RATE = 24000

# Bound on the synthesis-ahead queue (sentences pre-rendered while one plays).
_AUDIO_QUEUE_MAX = 8


class TextToSpeech:
    """Speaks text aloud via a local (Piper) or online (edge-tts) backend."""

    def __init__(self, backend: str | None = None, voice: str | None = None) -> None:
        """Initialize the chosen TTS backend.

        Args:
            backend: "piper" (default) or "edge". Falls back to
                ``config.TTS_BACKEND``.
            voice: Backend-specific voice name. For Piper, a voice key like
                "en_US-lessac-medium"; for edge, a voice like "en-US-GuyNeural".
        """
        self.backend = (backend or config.TTS_BACKEND).lower()
        self.sample_rate = config.AUDIO_SAMPLE_RATE  # overridden per backend
        # Lazily-created Piper instance used as the offline fallback for edge.
        self._piper_fallback: TextToSpeech | None = None

        if self.backend == "piper":
            self._init_piper(voice or _DEFAULT_PIPER_VOICE)
        elif self.backend == "edge":
            self._init_edge(voice or config.EDGE_VOICE)
        else:
            raise ValueError(
                f"Unknown TTS backend {self.backend!r} (expected 'piper' or 'edge')"
            )

    # -- backend setup ------------------------------------------------------
    def _init_piper(self, voice_name: str) -> None:
        """Download (if needed) and load a Piper voice model."""
        from piper import PiperVoice
        from piper.download_voices import download_voice

        # Honor an explicit model path from config; otherwise cache by name.
        if config.PIPER_MODEL_PATH:
            model_path = Path(config.PIPER_MODEL_PATH)
            download_dir = model_path.parent
        else:
            download_dir = _PIPER_VOICE_DIR
            model_path = download_dir / f"{voice_name}.onnx"

        download_dir.mkdir(parents=True, exist_ok=True)
        if not model_path.exists():
            logger.info("Downloading Piper voice '%s'...", voice_name)
            download_voice(voice_name, download_dir)

        self.voice_name = voice_name
        self.voice = PiperVoice.load(str(model_path))
        # The voice dictates its own output sample rate (medium voices = 22.05 kHz).
        self.sample_rate = self.voice.config.sample_rate

    def _init_edge(self, voice: str) -> None:
        """Configure the edge-tts (online) backend."""
        # Import eagerly so a missing dependency is reported at construction.
        import edge_tts

        self._edge_tts = edge_tts
        self.voice_name = voice
        self.sample_rate = _EDGE_SAMPLE_RATE

    # -- synthesis (uniform int16 output per backend) -----------------------
    def _synthesize(self, text: str) -> np.ndarray:
        """Synthesize ``text`` into a mono int16 buffer at ``self.sample_rate``."""
        if self.backend == "piper":
            return self._synthesize_piper(text)
        return self._synthesize_edge(text)

    def _synthesize_piper(self, text: str) -> np.ndarray:
        """Run Piper and concatenate its audio chunks into one int16 array."""
        chunks = [chunk.audio_int16_array for chunk in self.voice.synthesize(text)]
        if not chunks:
            return np.zeros(0, dtype=np.int16)
        return np.concatenate(chunks)

    def _synthesize_edge(self, text: str) -> np.ndarray:
        """Synthesize via edge-tts; fall back to Piper if the network fails."""
        try:
            mp3_bytes = self._edge_collect_mp3(text)
        except Exception as exc:
            # edge-tts needs internet; degrade gracefully to fully-local Piper.
            logger.warning("edge-tts failed (%s); falling back to Piper.", exc)
            return self._fallback_piper(text)
        return self._decode_mp3(mp3_bytes, self.sample_rate)

    def _edge_collect_mp3(self, text: str) -> bytes:
        """Run the async edge-tts stream and gather the MP3 audio bytes."""

        async def _run() -> bytes:
            communicate = self._edge_tts.Communicate(text, self.voice_name)
            buffer = bytearray()
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    buffer.extend(chunk["data"])
            return bytes(buffer)

        return asyncio.run(_run())

    def _fallback_piper(self, text: str) -> np.ndarray:
        """Synthesize with Piper and resample to this backend's sample rate."""
        if self._piper_fallback is None:
            self._piper_fallback = TextToSpeech(backend="piper")
        audio = self._piper_fallback._synthesize_piper(text)
        return _resample_int16(
            audio, self._piper_fallback.sample_rate, self.sample_rate
        )

    @staticmethod
    def _decode_mp3(data: bytes, target_rate: int) -> np.ndarray:
        """Decode MP3 bytes to mono int16 at ``target_rate`` using PyAV."""
        if not data:
            return np.zeros(0, dtype=np.int16)

        import av

        resampler = av.AudioResampler(format="s16", layout="mono", rate=target_rate)
        pieces: list[np.ndarray] = []
        with av.open(io.BytesIO(data)) as container:
            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    pieces.append(resampled.to_ndarray().reshape(-1))
            # Flush any audio buffered inside the resampler.
            for resampled in resampler.resample(None):
                pieces.append(resampled.to_ndarray().reshape(-1))

        if not pieces:
            return np.zeros(0, dtype=np.int16)
        return np.concatenate(pieces).astype(np.int16)

    # -- playback -----------------------------------------------------------
    def speak(self, text: str) -> None:
        """Synthesize ``text`` and play it through the speakers (blocking)."""
        if not text or not text.strip():
            return
        audio = self._synthesize(text)
        self._play(audio)

    def speak_streaming(
        self,
        sentence_iterator: Iterator[str],
        on_first_audio: Callable[[], None] | None = None,
    ) -> None:
        """Speak a stream of sentences with overlapped synthesis and playback.

        Accepts an iterator of complete sentence strings (e.g. from
        :func:`agent.llm.send_message_streaming`). A background thread
        synthesizes each sentence and pushes the audio onto a queue, while this
        (the playback) thread plays from the queue:

            sentence iterator -> [synthesis thread] -> audio queue -> playback

        So while sentence N plays, sentence N+1 is already being synthesized and
        TTS never waits for the full LLM response — this is what drives the TTFA
        down.

        Args:
            sentence_iterator: Iterable yielding complete sentences.
            on_first_audio: Optional callback invoked right before the first
                audio is played (used to measure time-to-first-audio).
        """
        import sounddevice as sd

        audio_queue: queue.Queue = queue.Queue(maxsize=_AUDIO_QUEUE_MAX)
        _SENTINEL = None

        def synthesize_worker() -> None:
            """Render each sentence to audio and enqueue it (runs off-thread)."""
            try:
                for sentence in sentence_iterator:
                    if not sentence or not sentence.strip():
                        continue
                    audio = self._synthesize(sentence)
                    if audio.size:
                        audio_queue.put(audio)
            except Exception as exc:
                logger.warning("Streaming synthesis failed: %s", exc)
            finally:
                audio_queue.put(_SENTINEL)  # signal completion

        worker = threading.Thread(target=synthesize_worker, daemon=True)
        worker.start()

        stream = sd.OutputStream(
            samplerate=self.sample_rate, channels=1, dtype="int16"
        )
        stream.start()
        first = True
        try:
            while True:
                audio = audio_queue.get()
                if audio is _SENTINEL:
                    break
                if first:
                    first = False
                    if on_first_audio is not None:
                        on_first_audio()
                stream.write(audio)
        finally:
            stream.stop()
            stream.close()
            worker.join(timeout=1.0)

    def _play(self, audio_int16: np.ndarray) -> None:
        """Play a mono int16 buffer (blocking) via sounddevice."""
        if audio_int16.size == 0:
            return
        import sounddevice as sd

        sd.play(audio_int16, self.sample_rate)
        sd.wait()


def _resample_int16(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample a mono int16 buffer via linear interpolation."""
    if audio.size == 0 or src_rate == dst_rate:
        return audio
    duration = audio.size / src_rate
    dst_len = int(round(duration * dst_rate))
    if dst_len <= 0:
        return np.zeros(0, dtype=np.int16)
    src_idx = np.linspace(0, audio.size - 1, num=dst_len)
    resampled = np.interp(src_idx, np.arange(audio.size), audio.astype(np.float32))
    return resampled.astype(np.int16)
