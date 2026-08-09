"""
Runs the full TRANSCRIPTION -> TRANSLATION -> TTS -> TIMING pipeline against
the existing input/Video 1.mp4 and prints a per-segment timing report.

Run with the project venv:
    D:\\Project\\.venv\\Scripts\\python.exe scripts\\run_pipeline_on_video1.py
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.workers.dubbing_pipeline import run_dubbing_pipeline


VIDEO_PATH = PROJECT_ROOT / "input" / "Video 1.mp4"
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "video1_pipeline_test"


def run():
    if not VIDEO_PATH.exists():
        print(f"ERROR: video not found at {VIDEO_PATH}")
        raise SystemExit(1)

    result = run_dubbing_pipeline(
        video_path=str(VIDEO_PATH),
        output_dir=str(OUTPUT_DIR),
        target_language_code="ru",
    )

    print()
    print("=" * 78)
    print("TIMING REPORT")
    print("=" * 78)

    header = f"{'#':>2} {'orig':>12} {'target':>7} {'avail':>7} {'tts':>6} {'speed':>6} {'adj':>6} {'fits':>5}"
    print(header)
    print("-" * len(header))

    for seg in result["segments"]:
        print(
            f"{seg['index']:>2} "
            f"{seg['start']:>5.2f}-{seg['end']:<5.2f} "
            f"{seg['target_duration']:>7.2f} "
            f"{seg['available_duration']:>7.2f} "
            f"{seg['tts_duration']:>6.2f} "
            f"{seg['applied_speed_factor']:>6.2f} "
            f"{seg['adjusted_duration']:>6.2f} "
            f"{'OK' if seg['fits'] else 'OVER':>5}"
        )

    print()
    for seg in result["segments"]:
        print(f"[{seg['index']}] EN: {seg['original_text']}")
        print(f"    RU: {seg['translated_text']}")
    print()

    if result["warnings"]:
        print(f"WARNINGS ({len(result['warnings'])}):")
        for w in result["warnings"]:
            print(f"  - {w}")
    else:
        print("No overflow warnings - every segment fit within its available slot.")

    print()
    print(f"Output video : {result['output_video']}")
    print(f"Dubbed track : {result['dubbed_track_wav']}")
    print(f"Transcript   : {result['transcript_path']}")
    print(f"SRT          : {result['srt_path']}")


if __name__ == "__main__":
    run()
