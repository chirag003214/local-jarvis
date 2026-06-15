"""Full-duplex audio: play TTS while monitoring the mic for barge-in.

:class:`DuplexAudioManager` plays a stream of TTS audio chunks while a second
thread watches the microphone. If the user starts speaking, it sets an
interrupt event (halting playback within ~100-300 ms), captures the interrupting
utterance, and returns it so the caller can transcribe and act on it.

Threads (all joined before :meth:`play_with_interrupt` returns, so repeated
calls never leak):

    producer : pulls TTS audio chunks, slices them into ~100 ms frames, and
               feeds the playback queue (lets us check the interrupt flag often)
    playback : pulls frames from the queue and plays them; stops on interrupt
    monitor  : reads the mic, runs Silero VAD, triggers + records on speech

Signaling uses ``threading.Event`` (never shared booleans); audio frames pass
through ``queue.Queue``. Audio streams are always released in ``finally``.

NOTE on acoustic echo: this monitors the mic *while the speaker plays*, so
without acoustic echo cancellation (or headphones) Jarvis can hear its own
voice and interrupt itself. The 0.5 s minimum-speech gate stops brief noise but
not sustained self-audio — see ``min_speech_sec`` and the module docs. AEC is a
follow-up; for now use headphones for reliable barge-in.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
from collections import deque

import numpy as np

logger = logging.getLogger(__name__)

# Playback frame size so we can check the interrupt flag ~every 100 ms.
_PLAYBACK_CHUNK_MS = 100
# Default TTS (edge-tts) sample rate.
_DEFAULT_PLAYBACK_RATE = 24000
# Hard cap on a captured interrupt utterance.
_MAX_INTERRUPT_SECONDS = 15.0


class DuplexAudioManager:
    """Plays TTS audio while letting the user interrupt by speaking."""

    def __init__(
        self,
        vad,
        wake_word_model=None,
        playback_sample_rate: int = _DEFAULT_PLAYBACK_RATE,
        min_speech_sec: float = 0.5,
    ) -> None:
        """Store dependencies and create the signaling primitives.

        Args:
            vad: A loaded :class:`audio.vad.VoiceActivityDetector` (provides
                ``is_speech``, ``sample_rate``, ``frame_size``,
                ``silence_duration``, ``reset``).
            wake_word_model: Optional openWakeWord model (kept for future
                wake-word-gated interrupts; VAD speech is the trigger today).
            playback_sample_rate: Sample rate of the TTS audio chunks.
            min_speech_sec: Sustained speech required before triggering an
                interrupt (filters brief noise / throat-clearing).
        """
        self.vad = vad
        self.wake_word_model = wake_word_model
        self.playback_sample_rate = playback_sample_rate
        self.min_speech_sec = min_speech_sec

        # Signaling (Events, not booleans).
        self.interrupt_event = threading.Event()
        self._playback_done = threading.Event()

        # Thread-safe hand-off of playback frames.
        self.playback_queue: queue.Queue = queue.Queue(maxsize=32)

        # Result slot for the captured interrupt audio (set by the monitor).
        self._interrupt_audio: np.ndarray | None = None

    # -- public API ---------------------------------------------------------
    def play_with_interrupt(
        self, audio_chunks_iterator, sample_rate: int | None = None
    ) -> tuple[bool, np.ndarray | None]:
        """Play TTS audio, returning early if the user interrupts.

        Args:
            audio_chunks_iterator: Iterable of mono int16 numpy arrays (e.g. one
                per synthesized sentence) at ``sample_rate``.
            sample_rate: Sample rate of the audio chunks; defaults to
                ``playback_sample_rate``.

        Returns:
            ``(was_interrupted, interrupt_audio)``. When interrupted,
            ``interrupt_audio`` is a float32 mono buffer at the VAD's sample
            rate (ready for STT); otherwise ``(False, None)``.
        """
        sample_rate = sample_rate or self.playback_sample_rate

        # Reset state for this call (so two rapid interrupts stay clean).
        self.interrupt_event.clear()
        self._playback_done.clear()
        self._interrupt_audio = None
        self._drain_queue()

        producer = threading.Thread(
            target=self._producer_worker,
            args=(audio_chunks_iterator, sample_rate),
            daemon=True,
        )
        playback = threading.Thread(
            target=self._playback_worker, args=(sample_rate,), daemon=True
        )
        monitor = threading.Thread(target=self._monitor_worker, daemon=True)

        try:
            monitor.start()
            producer.start()
            playback.start()

            # Wait for playback to end — naturally or via interrupt.
            playback.join()

            if self.interrupt_event.is_set():
                # Monitor is capturing the interrupting utterance; wait for it.
                monitor.join()
            else:
                # Natural end: tell the monitor to stop watching.
                self._playback_done.set()
                monitor.join()

            return (self.interrupt_event.is_set(), self._interrupt_audio)
        finally:
            # Guarantee every thread winds down and nothing keeps the mic/speaker.
            self._playback_done.set()
            self.interrupt_event.set()  # unblock any thread waiting on playback
            for thread in (producer, playback, monitor):
                if thread.is_alive():
                    thread.join(timeout=1.0)
            self._drain_queue()

    # -- threads ------------------------------------------------------------
    def _producer_worker(self, audio_chunks_iterator, sample_rate: int) -> None:
        """Slice TTS chunks into ~100 ms frames and feed the playback queue."""
        frame_len = max(1, int(sample_rate * _PLAYBACK_CHUNK_MS / 1000))
        try:
            for chunk in audio_chunks_iterator:
                if self.interrupt_event.is_set():
                    break
                samples = np.asarray(chunk, dtype=np.int16).reshape(-1)
                for start in range(0, samples.size, frame_len):
                    if self.interrupt_event.is_set():
                        break
                    frame = samples[start:start + frame_len]
                    # Bounded put with timeout so we keep checking the flag.
                    while not self.interrupt_event.is_set():
                        try:
                            self.playback_queue.put(frame, timeout=0.1)
                            break
                        except queue.Full:
                            continue
        except Exception as exc:
            logger.warning("Playback producer error: %s", exc)
        finally:
            # Cancel any still-generating upstream source (e.g. the LLM stream).
            close = getattr(audio_chunks_iterator, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
            # Always signal end-of-stream to the playback thread.
            try:
                self.playback_queue.put(None, timeout=0.5)
            except queue.Full:
                pass

    def _playback_worker(self, sample_rate: int) -> None:
        """Play queued frames; stop immediately when interrupted."""
        try:
            import sounddevice as sd

            with sd.OutputStream(
                samplerate=sample_rate, channels=1, dtype="int16"
            ) as stream:
                while True:
                    if self.interrupt_event.is_set():
                        self._drain_queue()
                        return
                    try:
                        frame = self.playback_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if frame is None:  # producer finished
                        self._playback_done.set()
                        return
                    if self.interrupt_event.is_set():
                        self._drain_queue()
                        return
                    stream.write(frame)
        except Exception as exc:
            # PortAudio / device errors: don't strand the monitor thread.
            logger.warning("Playback error: %s", exc)
            self._playback_done.set()

    def _monitor_worker(self) -> None:
        """Watch the mic; on sustained speech, interrupt and record the utterance."""
        sr = self.vad.sample_rate
        frame_size = self.vad.frame_size
        frame_sec = frame_size / sr
        min_speech_frames = max(1, math.ceil(self.min_speech_sec / frame_sec))
        silence_frames = max(1, math.ceil(self.vad.silence_duration / frame_sec))
        max_frames = int(_MAX_INTERRUPT_SECONDS / frame_sec)

        # Pre-roll buffer so the captured audio includes the speech that
        # triggered the interrupt (not just what comes after).
        preroll: deque = deque(maxlen=min_speech_frames + 4)

        triggered = False
        speech_run = 0
        silence_run = 0
        captured: list[np.ndarray] = []

        try:
            import sounddevice as sd

            self.vad.reset()
            with sd.InputStream(
                samplerate=sr, channels=1, dtype="float32", blocksize=frame_size
            ) as stream:
                while True:
                    # Stop watching if playback ended without an interrupt.
                    if not triggered and self._playback_done.is_set():
                        break

                    data, _overflowed = stream.read(frame_size)
                    frame = np.asarray(data, dtype=np.float32).reshape(-1)
                    is_speech = self.vad.is_speech(frame)

                    if not triggered:
                        preroll.append(frame)
                        speech_run = speech_run + 1 if is_speech else 0
                        if speech_run >= min_speech_frames:
                            # (a) Barge-in: halt playback now.
                            triggered = True
                            self.interrupt_event.set()
                            # (b) Begin from the pre-roll so we keep the onset.
                            captured = list(preroll)
                            silence_run = 0
                    else:
                        # (c) Keep recording until trailing silence.
                        captured.append(frame)
                        if is_speech:
                            silence_run = 0
                        else:
                            silence_run += 1
                            if silence_run >= silence_frames:
                                break
                        if len(captured) >= max_frames:
                            break
        except Exception as exc:
            logger.warning("Mic monitor error: %s", exc)

        # (d) Store the captured utterance for the caller to transcribe.
        if triggered and captured:
            self._interrupt_audio = np.concatenate(captured)

    # -- helpers ------------------------------------------------------------
    def _drain_queue(self) -> None:
        """Empty the playback queue without blocking."""
        try:
            while True:
                self.playback_queue.get_nowait()
        except queue.Empty:
            pass
