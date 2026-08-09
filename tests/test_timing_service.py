"""
Plain-assertion test script for app/services/timing_service.py.

No pytest dependency - run directly:

    python tests/test_timing_service.py

Uses the real 6-segment timing from transcripts/Video 1.srt as fixtures,
paired with synthetic TTS durations chosen to exercise every branch of
the timing logic (exact fit, min-speed clamp, max-speed clamp, overflow
on a zero-slack segment, no-clamp fit, and an exact-boundary fit).
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.timing_service import TimingConfig, calculate_batch_timing


# ============================================================
# FIXTURES - real segments from transcripts/Video 1.srt
# ============================================================

SEGMENTS = [
    {"start": 0.00, "end": 4.00, "text": "Every single time one of you subscribes, I will donate a penny to Team Water."},
    {"start": 4.00, "end": 4.50, "text": "Oh, gosh."},
    {"start": 6.58, "end": 9.28, "text": "This is what one subscriber equals in Clean Water."},
    {"start": 11.28, "end": 14.28, "text": "And this is how much water they get if 50 of you subscribe."},
    {"start": 14.28, "end": 16.58, "text": "Hit subscribe right now to help people in need."},
    {"start": 16.58, "end": 17.78, "text": "Subscribe right now!"},
]

TTS_DURATIONS = [4.0, 0.4, 3.5, 4.2, 2.0, 1.5]

CONFIG = TimingConfig(min_speed_factor=0.85, max_speed_factor=1.25)


# ============================================================
# EXPECTATIONS
# ============================================================
# (target_duration, available_duration, applied_speed_factor, fits)

EXPECTED = [
    (4.00, 4.00, 1.00, True),   # exact fit, no clamp
    (0.50, 2.58, 0.85, True),   # min-speed clamp, plenty of slack
    (2.70, 4.70, 1.25, True),   # max-speed clamp, slack absorbs it
    (3.00, 3.00, 1.25, False),  # zero slack, overflows even at max speed
    (2.30, 2.30, None, True),   # zero slack but naturally fits, no clamp
    (1.20, 1.20, 1.25, True),   # exactly at the speed limit boundary
]


def approx(a, b, eps=0.01):
    return abs(a - b) <= eps


def run():
    results = calculate_batch_timing(SEGMENTS, TTS_DURATIONS, config=CONFIG)

    failures = []

    for i, (result, (exp_target, exp_available, exp_speed, exp_fits)) in enumerate(zip(results, EXPECTED)):

        print(f"Segment {i}: '{result.text[:40]}'")
        print(f"  target={result.target_duration:.2f}s available={result.available_duration:.2f}s "
              f"tts={result.tts_duration:.2f}s")
        print(f"  required_speed={result.required_speed_factor:.3f} "
              f"applied_speed={result.applied_speed_factor:.3f} clamped={result.clamped}")
        print(f"  adjusted_duration={result.adjusted_duration:.3f}s fits={result.fits} "
              f"overflow={result.overflow_seconds:.3f}s")

        if not approx(result.target_duration, exp_target):
            failures.append(f"segment {i}: target_duration {result.target_duration} != {exp_target}")

        if not approx(result.available_duration, exp_available):
            failures.append(f"segment {i}: available_duration {result.available_duration} != {exp_available}")

        if exp_speed is not None and not approx(result.applied_speed_factor, exp_speed):
            failures.append(f"segment {i}: applied_speed_factor {result.applied_speed_factor} != {exp_speed}")

        if result.fits != exp_fits:
            failures.append(f"segment {i}: fits {result.fits} != {exp_fits}")

        print()

    print("=" * 60)

    if failures:
        print(f"FAILED ({len(failures)} assertion(s)):")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)

    print(f"PASSED - all {len(results)} segments matched expected timing behavior")


if __name__ == "__main__":
    run()
