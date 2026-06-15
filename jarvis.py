"""local-jarvis voice mode — wake word + STT + agent + TTS.

Connects the audio pipeline to the shared agent brain
(:mod:`agent.orchestrator`), so voice mode and text mode (main.py) run the exact
same memory + LLM + tools logic.

Flow per turn:

    wait for "Hey Jarvis"  ->  beep  ->  record until silence  ->  transcribe
    ->  stream orchestrator reply  ->  speak it (interruptible)  ->  back to waiting

Streaming + full-duplex: the reply is streamed sentence by sentence and played
while the mic is monitored, so the user can barge in mid-answer with a new
command. TTFA (end-of-speech to first audio) is measured each turn.

Run with:

    python jarvis.py
"""

from __future__ import annotations

import logging
import sys
import time

import numpy as np

import config
from agent.orchestrator import build_orchestrator
from audio.duplex import DuplexAudioManager
from audio.stt import SpeechToText
from audio.tts import TextToSpeech
from audio.vad import VoiceActivityDetector, record_until_silence
from audio.wake_word import WakeWordDetector

logger = logging.getLogger(__name__)

# Activation beep parameters.
_BEEP_FREQ = 440
_BEEP_DURATION = 0.15  # 150 ms
_BEEP_SAMPLE_RATE = 16000
_BEEP_VOLUME = 0.3

# Jarvis-like British voice for edge-tts.
_VOICE = "en-GB-RyanNeural"

# TTFA target for direct (non-tool) answers.
_TTFA_TARGET = 1.5


def _announce(sentences):
    """Print sentences as they stream past, then pass them through to TTS."""
    print("Jarvis: ", end="", flush=True)
    for sentence in sentences:
        print(sentence + " ", end="", flush=True)
        yield sentence
    print()


def _report_ttfa(ttfa: float | None, used_tools: bool) -> None:
    """Print the time-to-first-audio, labeled by query type."""
    if ttfa is None:
        return
    if used_tools:
        print(f"  [TTFA: {ttfa:.2f}s — tool-call query (slower, expected)]")
    else:
        verdict = "OK" if ttfa < _TTFA_TARGET else f"over {_TTFA_TARGET:.1f}s target"
        print(f"  [TTFA: {ttfa:.2f}s — direct answer, target <{_TTFA_TARGET:.1f}s: {verdict}]")


def _synth_chunks(tts: TextToSpeech, sentences):
    """Synthesize each streamed sentence into an int16 audio chunk.

    A generator so synthesis stays lazy: the duplex producer pulls chunks as it
    needs them, and closing this generator (on interrupt) cancels the upstream
    LLM stream too.
    """
    for sentence in sentences:
        audio = tts._synthesize(sentence)
        if audio.size:
            yield audio


def _timed_first(chunks, start_time: float, ttfa: dict):
    """Pass chunks through, recording the time of the first one as TTFA."""
    first = True
    for chunk in chunks:
        if first:
            ttfa["seconds"] = time.monotonic() - start_time
            first = False
        yield chunk


def _play_beep() -> None:
    """Play a short 440 Hz activation beep through the speakers."""
    try:
        import sounddevice as sd

        t = np.linspace(
            0, _BEEP_DURATION, int(_BEEP_SAMPLE_RATE * _BEEP_DURATION), endpoint=False
        )
        tone = (_BEEP_VOLUME * np.sin(2 * np.pi * _BEEP_FREQ * t)).astype(np.float32)
        sd.play(tone, _BEEP_SAMPLE_RATE)
        sd.wait()
    except Exception as exc:
        # A missing audio device shouldn't break the loop.
        logger.debug("Beep failed: %s", exc)


def _init_components():
    """Build the orchestrator and all audio components, or return None on error."""
    print("Initializing models (first run downloads weights)...")
    try:
        orchestrator = build_orchestrator()
        wake = WakeWordDetector()  # openWakeWord "hey_jarvis", threshold 0.5
        vad = VoiceActivityDetector()
        stt = SpeechToText(model_size=config.WHISPER_MODEL_SIZE)
        tts = TextToSpeech(backend="edge", voice=_VOICE)
    except Exception as exc:
        print(f"\nStartup failed: {exc}")
        return None
    return orchestrator, wake, vad, stt, tts


def main() -> None:
    """Run the voice loop until Ctrl+C."""
    # Ensure emoji/indicators render on Windows terminals.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    components = _init_components()
    if components is None:
        return
    orchestrator, wake, vad, stt, tts = components

    # (a) Full-duplex playback manager: plays the reply while watching the mic
    #     so the user can interrupt. Shares the VAD and wake-word model.
    duplex = DuplexAudioManager(
        vad,
        wake_word_model=getattr(wake, "_model", None),
        playback_sample_rate=tts.sample_rate,
    )

    # (a) + (b) Banner.
    print("JARVIS v0.1 — Voice Mode Active")
    print("Say 'Hey Jarvis' to begin...\n")

    try:
        while True:
            # (c) Block until the wake word is detected.
            wake.listen()

            # (d) Activation beep + (e) listening indicator.
            _play_beep()
            print("🔵 Listening...")

            try:
                # (f) Record until the user stops speaking.
                audio = record_until_silence(vad)
                if audio.size == 0:
                    print("  (heard nothing)\n")
                    continue

                # Start the clock at end-of-speech (capture returned).
                t_end_of_speech = time.monotonic()

                # (g) Transcribe.
                text = stt.transcribe(audio, sample_rate=vad.sample_rate)
                # (h) Show what was heard.
                print(f"You: {text}")
                if not text:
                    print("  (empty transcription)\n")
                    continue

                # (i)-(k) Stream the reply and play it with barge-in. If the
                #     user interrupts, transcribe the new command and repeat —
                #     so interrupts can chain without returning to the wake word.
                command = text
                while command:
                    ttfa: dict[str, float] = {}
                    sentences = _announce(orchestrator.process_streaming(command))
                    chunks = _timed_first(
                        _synth_chunks(tts, sentences), t_end_of_speech, ttfa
                    )

                    # Play while monitoring the mic; returns on natural end or barge-in.
                    was_interrupted, interrupt_audio = duplex.play_with_interrupt(
                        chunks, sample_rate=tts.sample_rate
                    )
                    _report_ttfa(ttfa.get("seconds"), orchestrator.last_turn_used_tools)

                    if not was_interrupted or interrupt_audio is None:
                        break  # spoke the full reply (or nothing to capture)

                    # (d) Interrupted: closing `chunks` already cancelled the
                    #     pending LLM/TTS. Transcribe the new command and loop.
                    print("  (interrupted)")
                    command = stt.transcribe(interrupt_audio, sample_rate=vad.sample_rate)
                    print(f"You (interrupt): {command}")
                    t_end_of_speech = time.monotonic()  # reset clock for the new reply
                print()
            except Exception as exc:
                # One bad turn shouldn't end the session.
                logger.exception("Error during voice turn")
                print(f"  (something went wrong: {exc})\n")

            # (m) Loop back to waiting for the wake word.

    except KeyboardInterrupt:
        print("\nShutting down. Jarvis offline.")
    finally:
        # Clean up audio resources (wake word holds a mic stream open).
        wake.cleanup()


if __name__ == "__main__":
    main()
