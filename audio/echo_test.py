"""Echo test (PRD Step 2): the full wake -> VAD -> STT -> TTS pipeline.

A standalone smoke test for voice mode. Say the wake word ("Jarvis"), speak a
phrase, and Jarvis echoes it back — exercising the microphone, Porcupine,
Silero VAD, Whisper, and Piper end to end, with a per-stage latency breakdown.

The number that matters is the **processing latency**: the time from the end of
your speech (when capture returns) to the start of TTS playback. That is
STT + TTS-synthesis, and the target is **< 1 second**. If it is slower, the
breakdown tells us exactly which stage to optimize before we add the LLM.

Run with:

    python -m audio.echo_test

Press Ctrl+C to quit.
"""

from __future__ import annotations

import logging
import sys
import time

import config
from audio.stt import SpeechToText
from audio.tts import TextToSpeech
from audio.vad import VoiceActivityDetector, record_until_silence
from audio.wake_word import WakeWordDetector

logger = logging.getLogger("echo_test")

# Latency budget (seconds) for capture-end -> playback-start.
LATENCY_TARGET = 1.0


def _print_breakdown(
    capture: float, stt: float, synth: float, play: float
) -> None:
    """Print the per-stage latency breakdown for one echo."""
    processing = stt + synth            # capture-end -> playback-start
    total = capture + stt + synth + play  # wake-detect -> audio-played
    status = "OK" if processing < LATENCY_TARGET else "SLOW - over budget"

    print("  --- latency breakdown ---")
    print(f"  VAD capture        : {capture:6.2f}s  (incl. your speech + silence tail)")
    print(f"  STT transcription  : {stt:6.2f}s")
    print(f"  TTS synthesis      : {synth:6.2f}s")
    print(f"  TTS playback       : {play:6.2f}s")
    print(f"  processing latency : {processing:6.2f}s  (end-of-speech -> playback) "
          f"[target <{LATENCY_TARGET:.1f}s: {status}]")
    print(f"  total pipeline     : {total:6.2f}s  (wake-detect -> audio-played)\n")


def _init_components():
    """Initialize all four audio components, with a friendly error on failure."""
    print("Initializing models (first run downloads weights)...")
    try:
        wake = WakeWordDetector()  # needs PICOVOICE_ACCESS_KEY
        vad = VoiceActivityDetector()
        stt = SpeechToText(model_size=config.WHISPER_MODEL_SIZE)
        tts = TextToSpeech()  # Piper by default (local, no API key)
    except RuntimeError as exc:
        # Missing key / config — actionable message.
        print(f"\nSetup error: {exc}")
        return None
    except ImportError as exc:
        print(
            f"\nMissing audio dependency: {exc}\n"
            "Install them with:  pip install -r audio/requirements.txt"
        )
        return None
    return wake, vad, stt, tts


def run_echo_test() -> None:
    """Initialize the pipeline and run the echo loop until Ctrl+C."""
    # Make sure emoji/indicators render on Windows terminals.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    components = _init_components()
    if components is None:
        return
    wake, vad, stt, tts = components

    print("Echo Chamber active. Say 'Jarvis' to begin.\n")

    try:
        while True:
            # (a) Wait for the wake word (blocks; prints its own indicator).
            wake.listen()

            # (b) Listening indicator.
            print("🔵 Listening...")

            # (c) Record until silence, timing the capture.
            t_capture_start = time.monotonic()
            audio = record_until_silence(vad)
            capture_time = time.monotonic() - t_capture_start

            if audio.size == 0:
                print("  (heard nothing — say 'Jarvis' to try again)\n")
                continue

            # (d) Transcribe, timing STT.
            t_stt_start = time.monotonic()
            text = stt.transcribe(audio, sample_rate=vad.sample_rate)
            stt_time = time.monotonic() - t_stt_start

            # (e) Show the transcription.
            print(f"  You said: {text!r}")
            if not text:
                print("  (empty transcription)\n")
                continue

            # (f) Synthesize then play, timing each separately so we can isolate
            #     the processing latency from the (unavoidable) playback time.
            t_synth_start = time.monotonic()
            speech = tts._synthesize(text)
            synth_time = time.monotonic() - t_synth_start

            t_play_start = time.monotonic()
            tts._play(speech)
            play_time = time.monotonic() - t_play_start

            # (g) + (4) Latency breakdown.
            _print_breakdown(capture_time, stt_time, synth_time, play_time)

    except KeyboardInterrupt:
        print("\nShutting down echo chamber.")
    finally:
        wake.cleanup()


if __name__ == "__main__":
    run_echo_test()
