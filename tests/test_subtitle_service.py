"""
Caption timing checks for app/services/subtitle_service.py.

Pure arithmetic on segment dicts - no TTS, no ffmpeg, no network, so this
runs in well under a second.

The case that matters: a caption must end when its dubbed audio ends, not
when the original speaker stopped. Those diverge as soon as a segment is
sped up, padded or trimmed to fit its slot, which is the normal case rather
than the exception.

Run with the project venv:
    D:\\Project\\.venv\\Scripts\\python.exe tests\\test_subtitle_service.py
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.subtitle_service import build_srt, _format_timestamp


OUT_DIR = PROJECT_ROOT / "data" / "work" / "test_subtitles"


def _cues(srt_text: str) -> list[tuple[str, str]]:
    """(timing line, text line) per cue."""
    blocks = [b.splitlines() for b in srt_text.strip().split("\n\n") if b.strip()]
    return [(b[1], b[2]) for b in blocks if len(b) >= 3]


def run():
    failures = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    def check(label, condition, detail=""):
        print(f"  {'PASS' if condition else 'FAIL'}  {label}")
        if not condition:
            failures.append(f"{label}{': ' + detail if detail else ''}")

    # --------------------------------------------------------
    # A caption follows the dubbed audio, not the transcript
    # --------------------------------------------------------
    print("caption end follows the dubbed audio:")

    segments = [
        # audio was trimmed: really ends at 1.0 + 1.5 = 2.5s, transcript said 3.0s
        {"index": 0, "start": 1.0, "end": 3.0, "translated_text": "trimmed line",
         "final_clip_duration": 1.5},
        # audio ran long: really ends at 4.0 + 2.6 = 6.6s, transcript said 6.0s
        {"index": 1, "start": 4.0, "end": 6.0, "translated_text": "overran line",
         "final_clip_duration": 2.6},
    ]

    srt = build_srt(segments, OUT_DIR / "adjusted.srt", output_duration=30.0).read_text(encoding="utf-8")
    cues = _cues(srt)

    check("shortened clip's cue ends early, with the audio",
          cues[0][0].endswith(_format_timestamp(2.5)), cues[0][0])
    check("overrunning clip's cue ends late, with the audio",
          cues[1][0].endswith(_format_timestamp(6.6)), cues[1][0])
    check("cue start still matches the original slot",
          cues[0][0].startswith(_format_timestamp(1.0)), cues[0][0])

    # --------------------------------------------------------
    # Jobs synthesized before final_clip_duration existed
    # --------------------------------------------------------
    print("older jobs without final_clip_duration:")

    legacy = [{"index": 0, "start": 1.0, "end": 3.0, "translated_text": "legacy line"}]
    legacy_srt = build_srt(legacy, OUT_DIR / "legacy.srt", output_duration=30.0).read_text(encoding="utf-8")

    check("falls back to the transcript end rather than dropping the cue",
          _cues(legacy_srt)[0][0].endswith(_format_timestamp(3.0)), _cues(legacy_srt)[0][0])

    # --------------------------------------------------------
    # Trimming the output must not leave captions behind
    # --------------------------------------------------------
    print("captions respect the output trim point:")

    trimmed = [
        {"index": 0, "start": 0.0, "end": 2.0, "translated_text": "kept", "final_clip_duration": 2.0},
        {"index": 1, "start": 4.0, "end": 6.0, "translated_text": "past the trim", "final_clip_duration": 2.0},
        # starts before the trim point but its audio would run past it
        {"index": 2, "start": 2.5, "end": 3.5, "translated_text": "clipped", "final_clip_duration": 5.0},
    ]
    trimmed_srt = build_srt(trimmed, OUT_DIR / "trimmed.srt", output_duration=3.0).read_text(encoding="utf-8")
    trimmed_cues = _cues(trimmed_srt)

    check("segment starting past the trim point is dropped",
          all("past the trim" not in text for _, text in trimmed_cues))
    check("segment overrunning the trim point is capped at it",
          any(t.endswith(_format_timestamp(3.0)) for t, _ in trimmed_cues),
          str(trimmed_cues))

    # --------------------------------------------------------
    # Cues must never overlap the next one
    # --------------------------------------------------------
    print("cues stay in order:")

    def to_seconds(stamp: str) -> float:
        hh, mm, rest = stamp.split(":")
        ss, ms = rest.split(",")
        return int(hh) * 3600 + int(mm) * 60 + int(ss) + int(ms) / 1000

    ordered = True
    for timing, _ in _cues(srt):
        start_stamp, end_stamp = timing.split(" --> ")
        if to_seconds(end_stamp) <= to_seconds(start_stamp):
            ordered = False

    check("every cue ends after it starts", ordered)

    print()
    print("=" * 60)

    if failures:
        print(f"FAILED ({len(failures)} assertion(s)):")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)

    print("PASSED - caption timing follows the dubbed audio")


if __name__ == "__main__":
    run()
