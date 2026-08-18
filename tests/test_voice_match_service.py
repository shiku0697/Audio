"""
Focused check for app/services/voice_match_service.py - the pitch estimate
that decides which preset voice a job is dubbed with, now that the UI
doesn't ask.

Signals are synthesized here rather than mocked, so the pitch tracker runs
for real: a harmonic stack at a known fundamental is what a voiced vowel
looks like to it. Any real job audio under data/outputs is checked too when
it happens to be there (that part is skipped on a clean machine).

Run with the project venv (has librosa/numpy):
    D:\\Project\\.venv\\Scripts\\python.exe tests\\test_voice_match_service.py
"""

import json
import sys
import wave
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.tts_service import VOICES
from app.services.voice_match_service import (
    estimate_speaker_pitch_hz,
    pick_voice_name,
    GENDER_SPLIT_HZ,
    MIN_VOICED_FRAMES,
)

OUT_DIR = PROJECT_ROOT / "data" / "work" / "voice_match_service_test"
SAMPLE_RATE = 16000


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
    """Mono 16-bit PCM, the format everything upstream of this hands over."""

    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767).astype("<i2")

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())

    return path


def voiced_tone(fundamental_hz: float, seconds: float, harmonics: int = 6) -> np.ndarray:
    """A harmonic stack at fundamental_hz - close enough to a sustained
    vowel for a pitch tracker, unlike a bare sine."""

    t = np.linspace(0, seconds, int(seconds * SAMPLE_RATE), endpoint=False)
    signal = sum(np.sin(2 * np.pi * fundamental_hz * n * t) / n for n in range(1, harmonics + 1))
    return 0.4 * signal / np.max(np.abs(signal))


def check_pitch_estimate(failures: list):
    male = write_wav(OUT_DIR / "male_120hz.wav", voiced_tone(120.0, 6.0))
    female = write_wav(OUT_DIR / "female_220hz.wav", voiced_tone(220.0, 6.0))
    silence = write_wav(OUT_DIR / "silence.wav", np.zeros(int(3.0 * SAMPLE_RATE)))

    male_hz = estimate_speaker_pitch_hz(male)
    female_hz = estimate_speaker_pitch_hz(female)
    silent_hz = estimate_speaker_pitch_hz(silence)

    for label, measured, expected in (("120 Hz", male_hz, 120.0), ("220 Hz", female_hz, 220.0)):
        if measured is None:
            failures.append(f"{label} tone: no pitch found at all")
        elif abs(measured - expected) > 10.0:
            failures.append(f"{label} tone: measured {measured:.1f} Hz, off by more than 10 Hz")

    if silent_hz is not None:
        failures.append(f"silence: reported a pitch of {silent_hz:.1f} Hz instead of nothing")

    print(f"Pitch estimate: 120 Hz tone -> {male_hz:.1f} Hz, 220 Hz tone -> {female_hz:.1f} Hz, silence -> {silent_hz}")


def check_speech_spans_exclude_music(failures: list):
    """The reason spans exist: on a mixed track the stretches between lines
    are music, and a bass line there drags an unrestricted estimate into the
    male range no matter who is speaking.

    Note what this does NOT fix, and what the pipeline handles instead:
    music playing *underneath* the voice still captures the tracker (a 70 Hz
    bass under a 230 Hz speaker reads as 70 Hz - measured below). Only source
    separation gets rid of that, which is why _match_voice_to_speaker
    measures the demucs vocals stem whenever a job has one.
    """

    bass = voiced_tone(70.0, 10.0)
    speech = voiced_tone(230.0, 4.0)

    # Music alone for 0-3s and 7-10s; the speaker alone from 3s to 7s.
    gaps_are_music = bass.copy()
    gaps_are_music[3 * SAMPLE_RATE: 7 * SAMPLE_RATE] = speech
    path = write_wav(OUT_DIR / "speech_between_music.wav", gaps_are_music)

    whole_track = estimate_speaker_pitch_hz(path)
    speech_only = estimate_speaker_pitch_hz(path, [(3.0, 7.0)])

    if speech_only is None:
        failures.append("speech spans: no pitch found inside the speaking window")
    elif abs(speech_only - 230.0) > 10.0:
        failures.append(
            f"speech spans: measured {speech_only:.1f} Hz inside the speaking window "
            f"of a 230 Hz speaker - the music in the gaps is leaking in"
        )

    # Music under the voice, for the record - the case separation exists for.
    under = bass.copy()
    under[3 * SAMPLE_RATE: 7 * SAMPLE_RATE] += speech
    under_path = write_wav(OUT_DIR / "speech_over_music.wav", 0.4 * under / np.max(np.abs(under)))
    under_hz = estimate_speaker_pitch_hz(under_path, [(3.0, 7.0)])

    print(f"Speech spans: music in the gaps -> whole track {whole_track and round(whole_track, 1)} Hz, "
          f"speaking window only {speech_only and round(speech_only, 1)} Hz")
    print(f"              music under the voice -> {under_hz and round(under_hz, 1)} Hz "
          f"(needs the separated vocals stem, as the pipeline uses)")


def check_voice_selection(failures: list):
    """Every language must resolve to one of its own voices, whatever the
    pitch - a voice from another language produces confident gibberish."""

    for language_code, entries in VOICES.items():
        names = [name for name, _, _ in entries]
        genders = {gender: name for name, _, gender in entries}

        for pitch in (90.0, 130.0, 200.0, 350.0, None):
            picked = pick_voice_name(language_code, pitch)
            if picked not in names:
                failures.append(f"{language_code}: picked {picked}, which isn't one of its voices")

        low = pick_voice_name(language_code, GENDER_SPLIT_HZ - 40)
        high = pick_voice_name(language_code, GENDER_SPLIT_HZ + 40)

        if "male" in genders and low != genders["male"]:
            failures.append(f"{language_code}: a low-pitched speaker got {low}, not the male voice")

        if "female" in genders and high != genders["female"]:
            failures.append(f"{language_code}: a high-pitched speaker got {high}, not the female voice")

        # No matching voice (one-voice or undocumented languages) must fall
        # back to the default rather than fail.
        if len(entries) == 1:
            for pitch in (90.0, 350.0):
                if pick_voice_name(language_code, pitch) != names[0]:
                    failures.append(f"{language_code}: single-voice language didn't fall back to its default")

    print(f"Voice selection: {len(VOICES)} languages resolve within their own voice list")


def check_real_jobs(failures: list):
    """Opportunistic: any already-separated job audio on this machine is a
    free real-world sample. Nothing to check against but plausibility - a
    human voice can't sit outside 60-400 Hz."""

    checked = 0

    for state_path in sorted((PROJECT_ROOT / "data" / "outputs").glob("*/state.json")):
        vocals = state_path.parent / "work" / "vocals.wav"

        if not vocals.exists() or checked >= 3:
            continue

        state = json.loads(state_path.read_text(encoding="utf-8"))
        spans = [(segment["start"], segment["end"]) for segment in state["segments"]]
        pitch_hz = estimate_speaker_pitch_hz(vocals, spans)
        checked += 1

        if pitch_hz is None:
            print(f"  {state_path.parent.name}: no pitch found (short or music-only vocals)")
            continue

        if not (60.0 <= pitch_hz <= 400.0):
            failures.append(f"{state_path.parent.name}: {pitch_hz:.1f} Hz is outside the tracker's own range")

        print(f"  {state_path.parent.name}: {pitch_hz:.0f} Hz -> "
              f"{pick_voice_name(state['target_language_code'], pitch_hz)}")

    print(f"Real job audio: {checked} separated vocals track(s) measured"
          f"{' (none on this machine)' if not checked else ''}")


def run():
    failures = []

    check_pitch_estimate(failures)
    check_speech_spans_exclude_music(failures)
    check_voice_selection(failures)
    check_real_jobs(failures)

    print()

    if failures:
        print(f"FAILED ({len(failures)}):")
        for failure in failures:
            print(f"  - {failure}")
        sys.exit(1)

    print(f"All voice-matching checks passed (min voiced frames = {MIN_VOICED_FRAMES}).")


if __name__ == "__main__":
    run()
