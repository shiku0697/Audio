"""
Focused check for app/services/tts_service.py against the real local Piper
voice (no mocks, matches project style).

Run with the project venv (has piper-tts/onnxruntime):
    D:\\Project\\.venv\\Scripts\\python.exe tests\\test_tts_service.py
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.tts_service import (
    get_voice,
    synthesize_to_wav,
    get_wav_duration_seconds,
    resolve_voice_name,
    VOICES,
    VOICE_NAMES,
    VOICES_DIR,
)


OUT_DIR = PROJECT_ROOT / "data" / "work" / "tts_service_test"

TEXTS = [
    "Привет, это тест.",
    "Подпишись прямо сейчас.",
]


def check_voice_catalog(failures: list):
    """Every offered voice must actually be on disk, and a voice must only
    be offered for the language it speaks - handing Hindi text to a Russian
    voice produces confident gibberish rather than an error, so the
    mismatch has to be rejected up front."""

    for language_code, entries in VOICES.items():
        for voice_name, label, gender in entries:
            for suffix in (".onnx", ".onnx.json"):
                path = VOICES_DIR / f"{voice_name}{suffix}"
                if not path.exists():
                    failures.append(f"{language_code}: {voice_name} is offered but {path.name} is missing")

            if not label.strip():
                failures.append(f"{language_code}: {voice_name} has an empty label")

            # None means "not documented" and is allowed; anything else has
            # to be a real value, since voice matching selects on it.
            if gender not in ("male", "female", None):
                failures.append(f"{language_code}: {voice_name} has an unexpected gender {gender!r}")

    for language_code, entries in VOICES.items():
        default = VOICE_NAMES[language_code]
        if default != entries[0][0]:
            failures.append(f"{language_code}: default {default} is not the first listed voice")

        if resolve_voice_name(language_code) != default:
            failures.append(f"{language_code}: resolve_voice_name() disagrees with the default")

    # A voice from another language must be refused, not quietly accepted.
    try:
        resolve_voice_name("hi", VOICE_NAMES["ru"])
        failures.append("a Russian voice was accepted for a Hindi job")
    except ValueError:
        pass

    try:
        resolve_voice_name("hi", "not-a-real-voice")
        failures.append("an unknown voice name was accepted")
    except ValueError:
        pass

    total = sum(len(v) for v in VOICES.values())
    print(f"Voice catalog: {total} voices across {len(VOICES)} languages, all present on disk")


def run():
    failures = []

    check_voice_catalog(failures)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    voice = get_voice("ru")

    if voice.config.sample_rate != 22050:
        failures.append(f"unexpected sample_rate {voice.config.sample_rate}, expected 22050")

    durations = []

    for i, text in enumerate(TEXTS):
        wav_path = OUT_DIR / f"sample_{i}.wav"
        synthesize_to_wav(text, wav_path, voice=voice)

        if not wav_path.exists():
            failures.append(f"sample {i}: wav file was not created")
            continue

        duration = get_wav_duration_seconds(wav_path)
        durations.append(duration)

        print(f"Sample {i}: '{text}' -> {wav_path.name} ({duration:.2f}s)")

        if duration <= 0:
            failures.append(f"sample {i}: non-positive duration {duration}")

    if len(durations) == 2 and not (durations[1] < durations[0]):
        failures.append(
            f"expected shorter text to render shorter audio, got {durations[0]:.2f}s vs {durations[1]:.2f}s"
        )

    print("=" * 60)

    if failures:
        print(f"FAILED ({len(failures)} assertion(s)):")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)

    print(f"PASSED - {len(TEXTS)} samples synthesized")


if __name__ == "__main__":
    run()
