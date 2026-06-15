"""Voice Activity Detection using the Silero VAD model.

Silero VAD is a tiny (~1-2 MB of weights) Torch model that scores how likely a
short audio frame contains speech. It is the *gatekeeper* of voice mode: it
decides when the user starts talking and — more importantly — when they have
stopped, so we can capture a complete utterance and hand it to STT.

Silero (v4/v5) is strict about its input: at 16 kHz it expects exactly
**512-sample** float32 frames in [-1, 1]. The model is also *stateful* — it
carries hidden state between calls, which is exactly what we want for streaming
detection. Call :meth:`reset` at the start of each new utterance.

Typical use::

    vad = VoiceActivityDetector()
    audio = record_until_silence(vad)   # blocks; returns the spoken audio
"""

from __future__ import annotations

import time

import numpy as np

import config

# Silero @ 16 kHz requires this exact frame size.
_SILERO_FRAME_SIZE = 512


class VoiceActivityDetector:
    """Frame-level speech detector backed by Silero VAD."""

    def __init__(
        self,
        threshold: float = 0.5,
        sample_rate: int | None = None,
        silence_duration: float = 0.8,
    ) -> None:
        """Load the Silero VAD model.

        Args:
            threshold: Speech-probability cutoff in [0, 1]; frames scoring above
                this are treated as speech.
            sample_rate: Audio sample rate. Defaults to ``config.AUDIO_SAMPLE_RATE``
                (16 kHz). Silero only supports 8 kHz and 16 kHz.
            silence_duration: Trailing silence (seconds) that marks end-of-speech.
        """
        self.threshold = threshold
        self.sample_rate = sample_rate or config.AUDIO_SAMPLE_RATE
        self.silence_duration = silence_duration
        self.frame_size = _SILERO_FRAME_SIZE

        # Lazy import keeps the module importable without torch installed.
        import torch

        self._torch = torch
        # Load the pretrained model from the Silero hub repo. trust_repo avoids
        # the interactive prompt; weights are cached after the first download.
        model, _utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            trust_repo=True,
        )
        model.eval()
        self.model = model

    def reset(self) -> None:
        """Clear the model's streaming state before a new utterance."""
        # Silero exposes reset_states(); guard in case the API shifts.
        reset = getattr(self.model, "reset_states", None)
        if callable(reset):
            reset()

    def is_speech(self, audio_chunk) -> bool:
        """Return whether a single audio frame contains speech.

        Args:
            audio_chunk: ~512 float32 samples in [-1, 1] (numpy array). Shorter
                chunks are zero-padded and longer chunks are truncated to the
                512-sample frame Silero requires.

        Returns:
            True if the model's speech probability meets ``threshold``.
        """
        torch = self._torch

        # Normalize to a contiguous float32 frame of exactly frame_size samples.
        chunk = np.ascontiguousarray(audio_chunk, dtype=np.float32).reshape(-1)
        if chunk.shape[0] < self.frame_size:
            chunk = np.pad(chunk, (0, self.frame_size - chunk.shape[0]))
        elif chunk.shape[0] > self.frame_size:
            chunk = chunk[: self.frame_size]

        tensor = torch.from_numpy(chunk)
        with torch.no_grad():
            prob = self.model(tensor, self.sample_rate).item()
        return prob >= self.threshold


def record_until_silence(
    detector: VoiceActivityDetector | None = None,
    timeout: float = 5.0,
    max_duration: float = 15.0,
):
    """Capture a single spoken utterance from the microphone.

    Waits up to ``timeout`` seconds for speech to begin, then records until
    ``detector.silence_duration`` of trailing silence — bounded by
    ``max_duration`` so it never records forever.

    Args:
        detector: A loaded :class:`VoiceActivityDetector`. One is created if
            omitted (reuse an instance to avoid reloading the model).
        timeout: Max seconds to wait for speech to *start* before giving up.
        max_duration: Hard cap on total recording length, in seconds.

    Returns:
        A 1-D float32 numpy array of mono audio at the detector's sample rate,
        or an empty array if no speech was detected within ``timeout``.
    """
    det = detector or VoiceActivityDetector()
    sample_rate = det.sample_rate
    frame_size = det.frame_size

    # How many consecutive silent frames count as "done".
    frame_seconds = frame_size / sample_rate
    silence_frames_needed = max(1, int(round(det.silence_duration / frame_seconds)))

    # Lazy import so the module loads without sounddevice present.
    import sounddevice as sd

    det.reset()
    collected: list[np.ndarray] = []
    speech_started = False
    silence_run = 0
    start = time.monotonic()

    with sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        blocksize=frame_size,
    ) as stream:
        while True:
            now = time.monotonic()
            # Give up if speech never started within the timeout window.
            if not speech_started and (now - start) > timeout:
                break
            # Absolute cap once we are recording, so we never run forever.
            if speech_started and (now - start) > max_duration:
                break

            data, _overflowed = stream.read(frame_size)
            frame = np.asarray(data, dtype=np.float32).reshape(-1)

            if det.is_speech(frame):
                speech_started = True
                silence_run = 0
                collected.append(frame)
            elif speech_started:
                # Keep trailing silence so the utterance isn't clipped, but stop
                # once we've seen enough of it.
                silence_run += 1
                collected.append(frame)
                if silence_run >= silence_frames_needed:
                    break

    if not collected:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(collected)
