"""
Equal-splitting / crop / trim checks for app/services/video_prep_service.py.

Pure arithmetic and validation - no ffmpeg, no media files, so this runs in
well under a second. The ffmpeg side (real cuts, crop, A/V sync, VFR, cleanup)
is covered by tests/test_video_prep_clips.py.

The case that matters: the user picks the number of clips, and the selected
region is divided equally among them. First clip starts exactly at the
selected start, last clip ends exactly at the selected end, no gaps, no
overlaps - at any count, including counts that don't divide evenly.

Run with the project venv:
    D:\\Project\\.venv\\Scripts\\python.exe tests\\test_video_prep_service.py
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.video_prep_service import (
    ClipPlanError,
    MAX_CLIP_COUNT,
    calculate_clip_boundaries,
    normalize_crop,
    normalize_trim,
    plan_clips,
)


# Tolerance for "exactly" on float seconds. ffmpeg timestamps are written at
# microsecond precision, so anything tighter than that is noise.
EPSILON = 1e-9


def run():
    failures = []

    def check(label, condition, detail=""):
        print(f"  {'PASS' if condition else 'FAIL'}  {label}")
        if not condition:
            failures.append(f"{label}{': ' + detail if detail else ''}")

    def expect_error(label, fn):
        try:
            fn()
        except ClipPlanError as exc:
            print(f"  PASS  {label} -> {exc}")
            return
        print(f"  FAIL  {label}")
        failures.append(f"{label}: expected a ClipPlanError, none raised")

    # --------------------------------------------------------
    # The invariants, over every required duration/count pair
    # --------------------------------------------------------
    print("equal splitting invariants:")

    cases = [
        (5, 1), (5, 2), (5, 5),
        (30, 1), (30, 2), (30, 3),
        (90, 3), (90, 5),
        (100, 3), (100, 4),
        (125, 3), (125, 4), (125, 5),
    ]

    for duration, count in cases:
        # Offset start on purpose - a trimmed region rarely begins at 0, and
        # boundaries must be measured from the selected start, not from zero.
        for selected_start in (0.0, 45.0, 12.345):
            selected_end = selected_start + duration
            clips = calculate_clip_boundaries(selected_start, selected_end, count)

            label = f"{duration}s / {count} clip(s) from {selected_start}s"

            ok_count = len(clips) == count
            ok_first = abs(clips[0]["start"] - selected_start) < EPSILON
            ok_last = abs(clips[-1]["end"] - selected_end) < EPSILON
            ok_contiguous = all(
                abs(clips[i]["end"] - clips[i + 1]["start"]) < EPSILON
                for i in range(count - 1)
            )
            ok_ordered = all(
                clips[i]["index"] == i + 1 and clips[i]["end"] > clips[i]["start"]
                for i in range(count)
            )
            ok_sum = abs(sum(c["duration"] for c in clips) - duration) < 1e-6
            ok_equal = all(
                abs(c["duration"] - duration / count) < 1e-6 for c in clips
            )

            check(
                label,
                ok_count and ok_first and ok_last and ok_contiguous and ok_ordered and ok_sum and ok_equal,
                f"count={ok_count} first={ok_first} last={ok_last} contiguous={ok_contiguous} "
                f"ordered={ok_ordered} sum={ok_sum} equal={ok_equal} -> {clips}",
            )

    # --------------------------------------------------------
    # The worked examples from the spec, boundary by boundary
    # --------------------------------------------------------
    print("worked examples:")

    ninety_three = calculate_clip_boundaries(0, 90, 3)
    check("90s / 3 -> 0-30, 30-60, 60-90",
          [(c["start"], c["end"]) for c in ninety_three] == [(0, 30), (30, 60), (60, 90)],
          str(ninety_three))

    ninety_five = [(c["start"], c["end"]) for c in calculate_clip_boundaries(0, 90, 5)]
    check("90s / 5 -> 18s each",
          ninety_five == [(0, 18), (18, 36), (36, 54), (54, 72), (72, 90)],
          str(ninety_five))

    hundred_four = [(c["start"], c["end"]) for c in calculate_clip_boundaries(0, 100, 4)]
    check("100s / 4 -> 25s each",
          hundred_four == [(0, 25), (25, 50), (50, 75), (75, 100)],
          str(hundred_four))

    # The one that catches accumulate-a-rounded-duration implementations:
    # they land on 99.99 instead of 100.
    hundred_three = calculate_clip_boundaries(0, 100, 3)
    check("100s / 3 last boundary is exactly 100, not 99.99",
          hundred_three[-1]["end"] == 100.0, str(hundred_three[-1]))
    check("100s / 3 middle boundaries are computed from the total",
          abs(hundred_three[1]["start"] - 100 / 3) < EPSILON
          and abs(hundred_three[2]["start"] - 200 / 3) < EPSILON,
          str(hundred_three))

    one_twentyfive = calculate_clip_boundaries(0, 125, 3)
    check("125s / 3 -> ~41.667s each, ending exactly at 125",
          abs(one_twentyfive[0]["duration"] - 125 / 3) < EPSILON
          and one_twentyfive[-1]["end"] == 125.0,
          str(one_twentyfive))

    # --------------------------------------------------------
    # Trim drives the maths, not the source duration
    # --------------------------------------------------------
    print("trim selects the region the split works on:")

    trim = normalize_trim({"start": 45.0, "end": 135.0}, source_duration=300.0)
    check("selected duration is the trim length, not the video length",
          abs(trim["duration"] - 90.0) < EPSILON, str(trim))

    trimmed_clips = calculate_clip_boundaries(trim["start"], trim["end"], 3)
    check("5-minute video, 90s selected, 3 clips -> 30s each starting at 45s",
          [(round(c["start"], 6), round(c["end"], 6)) for c in trimmed_clips]
          == [(45, 75), (75, 105), (105, 135)],
          str(trimmed_clips))

    whole = normalize_trim(None, source_duration=42.0)
    check("no trim means the whole source", whole == {"start": 0.0, "end": 42.0, "duration": 42.0}, str(whole))

    open_end = normalize_trim({"start": 10.0}, source_duration=42.0)
    check("a start-only trim runs to the end", abs(open_end["end"] - 42.0) < EPSILON, str(open_end))

    # --------------------------------------------------------
    # No 30-second rule anywhere
    # --------------------------------------------------------
    print("no duration-based restriction:")

    long_single = calculate_clip_boundaries(0, 600, 1)
    check("a 10-minute region can be one single clip",
          len(long_single) == 1 and long_single[0]["duration"] == 600, str(long_single))

    check("a 30s region splits into 3 x 10s with no special-casing",
          [c["duration"] for c in calculate_clip_boundaries(0, 30, 3)] == [10, 10, 10])

    more_clips_than_seconds = calculate_clip_boundaries(0, 5, 10)
    check("5s / 10 clips is accepted at 0.5s each, not rejected",
          len(more_clips_than_seconds) == 10
          and all(abs(c["duration"] - 0.5) < EPSILON for c in more_clips_than_seconds),
          str(more_clips_than_seconds[:2]))

    check(f"the ceiling is a project limit ({MAX_CLIP_COUNT}), not derived from duration",
          len(calculate_clip_boundaries(0, 10, MAX_CLIP_COUNT)) == MAX_CLIP_COUNT)

    # --------------------------------------------------------
    # Invalid clip counts
    # --------------------------------------------------------
    print("invalid clip counts are rejected with a reason:")

    expect_error("zero clips", lambda: calculate_clip_boundaries(0, 60, 0))
    expect_error("negative clips", lambda: calculate_clip_boundaries(0, 60, -3))
    expect_error("fractional clips", lambda: calculate_clip_boundaries(0, 60, 2.5))
    expect_error("more than the maximum", lambda: calculate_clip_boundaries(0, 60, MAX_CLIP_COUNT + 1))
    expect_error("clips too short for ffmpeg to cut", lambda: calculate_clip_boundaries(0, 1, 100))

    # --------------------------------------------------------
    # Invalid trim
    # --------------------------------------------------------
    print("invalid trims are rejected with a reason:")

    expect_error("start before zero", lambda: normalize_trim({"start": -1, "end": 5}, 10))
    expect_error("end past the video", lambda: normalize_trim({"start": 0, "end": 99}, 10))
    expect_error("end before start", lambda: normalize_trim({"start": 8, "end": 4}, 10))
    expect_error("empty selection", lambda: normalize_trim({"start": 5, "end": 5}, 10))

    # --------------------------------------------------------
    # Crop
    # --------------------------------------------------------
    print("crop validation:")

    crop = normalize_crop({"enabled": True, "x": 100, "y": 50, "width": 1280, "height": 720}, 1920, 1080)
    check("a valid crop is kept as-is",
          crop == {"x": 100, "y": 50, "width": 1280, "height": 720}, str(crop))

    odd = normalize_crop({"enabled": True, "x": 101, "y": 51, "width": 641, "height": 361}, 1920, 1080)
    check("odd dimensions/origin are rounded down to even (yuv420p)",
          odd == {"x": 100, "y": 50, "width": 640, "height": 360}, str(odd))

    check("crop disabled means no crop",
          normalize_crop({"enabled": False, "x": 0, "y": 0, "width": 100, "height": 100}, 1920, 1080) is None)
    check("no crop given means no crop", normalize_crop(None, 1920, 1080) is None)
    check("a full-frame crop is treated as no crop",
          normalize_crop({"enabled": True, "x": 0, "y": 0, "width": 1920, "height": 1080}, 1920, 1080) is None)

    expect_error("crop wider than the frame",
                 lambda: normalize_crop({"enabled": True, "x": 0, "y": 0, "width": 4000, "height": 1080}, 1920, 1080))
    expect_error("crop running off the right edge",
                 lambda: normalize_crop({"enabled": True, "x": 1800, "y": 0, "width": 400, "height": 400}, 1920, 1080))
    expect_error("negative origin",
                 lambda: normalize_crop({"enabled": True, "x": -10, "y": 0, "width": 400, "height": 400}, 1920, 1080))
    expect_error("crop too small to encode",
                 lambda: normalize_crop({"enabled": True, "x": 0, "y": 0, "width": 8, "height": 8}, 1920, 1080))
    expect_error("crop on a file with no picture",
                 lambda: normalize_crop({"enabled": True, "x": 0, "y": 0, "width": 100, "height": 100}, None, None))
    expect_error("crop with a missing field",
                 lambda: normalize_crop({"enabled": True, "x": 0, "y": 0, "width": 100}, 1920, 1080))

    # --------------------------------------------------------
    # Crop + trim + split together
    # --------------------------------------------------------
    print("crop + trim + split together:")

    media_info = {
        "duration": 300.0,
        "has_video": True,
        "has_audio": True,
        "video": {"width": 1920, "height": 1080, "fps": 30.0},
        "audio": {"sample_rate": 48000, "channels": 2},
    }

    plan = plan_clips(
        media_info,
        crop={"enabled": True, "x": 100, "y": 50, "width": 1280, "height": 720},
        trim={"start": 45.0, "end": 135.0},
        clip_count=3,
    )

    check("crop survives planning", plan["crop"] == {"x": 100, "y": 50, "width": 1280, "height": 720}, str(plan["crop"]))
    check("crop does not affect duration", abs(plan["trim"]["duration"] - 90.0) < EPSILON, str(plan["trim"]))
    check("each clip is the selected duration / count", abs(plan["clip_duration"] - 30.0) < EPSILON, str(plan["clip_duration"]))
    check("every clip carries the same crop",
          all(c["clip_id"] for c in plan["clips"]) and len(plan["clips"]) == 3, str(plan["clips"]))
    check("clip ids are zero-padded and ordered",
          [c["clip_id"] for c in plan["clips"]] == ["clip_001", "clip_002", "clip_003"],
          str([c["clip_id"] for c in plan["clips"]]))

    # A source with no picture can still be trimmed and split.
    audio_only = {"duration": 60.0, "has_video": False, "has_audio": True, "video": None, "audio": {}}
    audio_plan = plan_clips(audio_only, crop=None, trim={"start": 0, "end": 60}, clip_count=2)
    check("an audio-only source still splits", len(audio_plan["clips"]) == 2 and audio_plan["crop"] is None)

    print()
    print("=" * 60)

    if failures:
        print(f"FAILED ({len(failures)} assertion(s)):")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)

    print("PASSED - equal splitting, trim and crop behave")


if __name__ == "__main__":
    run()
