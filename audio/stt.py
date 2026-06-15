"""Speech-to-text using faster-whisper (local, GPU optional).

faster-whisper is a CTranslate2 reimplementation of OpenAI Whisper — markedly
faster and lighter than the reference implementation, CPU-friendly, and able to
use a GPU transparently when one is available.

Typical use::

    stt = SpeechToText(model_size="base")
    text = stt.transcribe(audio)   # audio: float32 mono @ 16 kHz from the VAD
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
import wave

import numpy as np

import config

logger = logging.getLogger(__name__)


class SpeechToText:
    """Transcribes audio to text with a local Whisper model."""

    def __init__(
        self,
        model_size: str = "base",
        device: str | None = None,
        compute_type: str | None = None,
    ) -> None:
        """Load the faster-whisper model.

        Args:
            model_size: One of "tiny", "base", "small", "medium" (larger = more
                accurate but slower). "base" is a good speed/quality default.
            device: "cpu", "cuda", or None/"auto" to pick CUDA when available.
            compute_type: CTranslate2 compute type. Defaults to "float16" on GPU
                and "int8" on CPU (fast and low-memory).
        """
        self.model_size = model_size or config.WHISPER_MODEL_SIZE
        self.device = self._resolve_device(device)
        self.compute_type = compute_type or (
            "float16" if self.device == "cuda" else "int8"
        )
        self.sample_rate = config.AUDIO_SAMPLE_RATE

        # Lazy import keeps the module importable without faster-whisper.
        from faster_whisper import WhisperModel

        logger.info(
            "Loading Whisper '%s' on %s (%s)...",
            self.model_size,
            self.device,
            self.compute_type,
        )
        # Downloads the model weights on first use; cached thereafter.
        self.model = WhisperModel(
            self.model_size, device=self.device, compute_type=self.compute_type
        )

    @staticmethod
    def _resolve_device(device: str | None) -> str:
        """Return the device to use, auto-detecting CUDA when asked."""
        if device and device != "auto":
            return device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def transcribe(self, audio_array, sample_rate: int = 16000) -> str:
        """Transcribe a mono audio buffer to text.

        Args:
            audio_array: 1-D float32 numpy array in [-1, 1], typically straight
                from :func:`audio.vad.record_until_silence`.
            sample_rate: Sample rate of ``audio_array`` (16 kHz by default).

        Returns:
            The recognized text (stripped); empty string if nothing was heard.
        """
        audio = np.asarray(audio_array, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return ""

        # faster-whisper accepts a file path, so persist the buffer to a temp WAV.
        wav_path = self._write_temp_wav(audio, sample_rate)
        try:
            start = time.monotonic()
            # Consuming the generator (in the join) is what does the work, so
            # the timer must wrap it.
            segments, _info = self.model.transcribe(wav_path, language="en")
            text = " ".join(segment.text for segment in segments).strip()
            elapsed = time.monotonic() - start

            audio_seconds = audio.size / sample_rate
            rtf = elapsed / audio_seconds if audio_seconds else 0.0
            logger.info(
                "Transcribed %.2fs of audio in %.2fs (RTF %.2fx)",
                audio_seconds,
                elapsed,
                rtf,
            )
        finally:
            try:
                os.unlink(wav_path)
            except OSError:
                pass

        return text

    @staticmethod
    def _write_temp_wav(audio: np.ndarray, sample_rate: int) -> str:
        """Write a float32 [-1, 1] buffer to a temp 16-bit mono WAV file.

        Returns:
            The path to the temporary WAV file (caller is responsible for
            deleting it).
        """
        pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)

        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        with wave.open(path, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)  # 16-bit
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm16.tobytes())
        return path
