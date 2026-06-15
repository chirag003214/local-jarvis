"""Wake-word detection using openWakeWord.

openWakeWord is a fully-local, open-source wake-word engine — no API key and no
account required. It ships pretrained models (including "hey_jarvis") and works
on 16 kHz audio: feed it int16 frames and it returns per-model prediction
scores; a score above the threshold (0.5) means the wake word was spoken.

openWakeWord recommends ~80 ms chunks (1280 samples @ 16 kHz). It also needs a
small shared feature-extraction model (melspectrogram + embedding), downloaded
automatically on first use.

Typical use::

    detector = WakeWordDetector()      # model "hey_jarvis"
    detector.listen()                  # blocks until "hey jarvis" is heard
    # ... hand off to VAD + STT ...
    detector.cleanup()
"""

from __future__ import annotations

import config

# openWakeWord's recommended frame size: 80 ms at 16 kHz.
_FRAME_LENGTH = 1280


class WakeWordDetector:
    """Detects a wake word in a microphone stream via openWakeWord."""

    def __init__(
        self,
        model_name: str = "hey_jarvis",
        threshold: float | None = None,
        inference_framework: str = "onnx",
    ) -> None:
        """Load the openWakeWord model and open a matching microphone stream.

        Args:
            model_name: A built-in openWakeWord model. Default "hey_jarvis"
                (the bundled file is hey_jarvis_v0.1.onnx). "hey_jarvis_v0.1"
                also works.
            threshold: Score in [0, 1] above which the wake word counts as
                detected. Defaults to ``config.WAKE_WORD_THRESHOLD`` (0.5).
            inference_framework: "onnx" (default, uses onnxruntime) or "tflite".
                onnx avoids the tflite-runtime dependency, which is awkward on
                Windows.
        """
        self.model_name = model_name
        self.threshold = (
            threshold if threshold is not None else config.WAKE_WORD_THRESHOLD
        )
        self.sample_rate: int = config.AUDIO_SAMPLE_RATE  # openWakeWord uses 16 kHz
        self.frame_length: int = _FRAME_LENGTH

        # Lazy imports keep this module importable without the audio deps.
        import openwakeword
        from openwakeword.model import Model

        try:
            self._model = Model(
                wakeword_models=[self.model_name],
                inference_framework=inference_framework,
            )
        except Exception:
            # First run: the pretrained + feature models aren't cached yet.
            openwakeword.utils.download_models()
            self._model = Model(
                wakeword_models=[self.model_name],
                inference_framework=inference_framework,
            )

        import sounddevice as sd

        self._sd = sd
        # Mono int16 stream sized to one openWakeWord frame per read.
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=self.frame_length,
        )

    def process(self, frame) -> bool:
        """Score one audio frame and report whether the wake word fired.

        Args:
            frame: ``frame_length`` int16 PCM samples (numpy array) @ 16 kHz.

        Returns:
            True if any loaded model's score meets ``threshold``.
        """
        predictions = self._model.predict(frame)
        # Only one wake word is loaded, so the max score is that model's score;
        # taking the max is robust to the exact prediction-key naming.
        score = max(predictions.values()) if predictions else 0.0
        return score >= self.threshold

    def listen(self) -> bool:
        """Block until the wake word is detected, then return True.

        Continuously reads frames from the microphone and feeds each to the
        model. Prints a subtle "🔵 Listening..." indicator while waiting.
        """
        if not self._stream.active:
            self._stream.start()

        self._status("🔵 Listening...")
        try:
            while True:
                # Read exactly one frame; reshape (frame_length, 1) -> (frame_length,).
                data, _overflowed = self._stream.read(self.frame_length)
                frame = data.reshape(-1)

                if self.process(frame):
                    self._status("🟢 Wake word detected.\n")
                    return True
        finally:
            # Release the mic between activations.
            if self._stream.active:
                self._stream.stop()

    def cleanup(self) -> None:
        """Release the audio stream (the model needs no explicit teardown)."""
        stream = getattr(self, "_stream", None)
        if stream is not None:
            try:
                if stream.active:
                    stream.stop()
                stream.close()
            except Exception:
                pass
            self._stream = None
        self._model = None

    @staticmethod
    def _status(message: str) -> None:
        """Print an in-place status line, falling back to ASCII if needed."""
        try:
            print(message, end="\r" if message.endswith("...") else "", flush=True)
        except UnicodeEncodeError:
            ascii_msg = message.encode("ascii", "ignore").decode().strip()
            print(ascii_msg, end="\r" if message.endswith("...") else "", flush=True)
