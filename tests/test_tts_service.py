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

from app.services.tts_service import get_voice, synthesize_to_wav, get_wav_duration_seconds


OUT_DIR = PROJECT_ROOT / "data" / "work" / "tts_service_test"

TEXTS = [
    "Привет, это тест.",
    "Подпишись прямо сейчас.",
]


def run():
    failures = []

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
