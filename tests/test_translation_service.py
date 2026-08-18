"""
Focused check for app/services/translation_service.py against the real
local Ollama instance (no mocks, matches project style). Kept to 2 short
segments to keep runtime down.

Run with the project venv (has fastapi/faster-whisper/etc):
    D:\\Project\\.venv\\Scripts\\python.exe tests\\test_translation_service.py
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.translation_service import translate_segments


SEGMENTS = [
    {"start": 0.0, "end": 4.0, "text": "Every single time one of you subscribes, I will donate a penny to Team Water."},
    {"start": 4.0, "end": 4.5, "text": "Oh, gosh."},
]


def run():
    failures = []

    translations = translate_segments(SEGMENTS, "Russian")

    if len(translations) != len(SEGMENTS):
        failures.append(f"expected {len(SEGMENTS)} translations, got {len(translations)}")

    for i, (segment, result) in enumerate(zip(SEGMENTS, translations)):
        translated = result["translated_text"]
        back_translation = result["back_translation"]
        print(f"Segment {i}: '{segment['text']}'")
        print(f"  -> '{translated}'")
        print(f"  <- back-translation: '{back_translation}'")
        print()

        if not translated.strip():
            failures.append(f"segment {i}: empty translation")

        if translated.strip() == segment["text"].strip():
            failures.append(f"segment {i}: translation identical to source text (looks untranslated)")

        if not back_translation.strip():
            failures.append(f"segment {i}: empty back-translation")

    print("=" * 60)

    if failures:
        print(f"FAILED ({len(failures)} assertion(s)):")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)

    print(f"PASSED - {len(translations)} segments translated")


if __name__ == "__main__":
    run()
