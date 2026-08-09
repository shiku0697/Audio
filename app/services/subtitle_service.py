"""
Builds an .srt caption file from a job's synthesized segments, so the
dubbed video can optionally be rendered with burned-in captions in the
target language.
"""

from pathlib import Path


def _format_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    total_ms = round(seconds * 1000)
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    secs, ms = divmod(rem_ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def build_srt(segments: list[dict], out_path: Path, output_duration: float) -> Path:
    """One caption per segment, using its original start/end time and the
    (dubbed-language) translated_text. Segments at or past output_duration
    are skipped, matching the segments the synthesis step itself drops."""

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    cue_number = 1
    for segment in segments:
        start = segment["start"]
        if start >= output_duration:
            continue

        end = min(segment["end"], output_duration)
        if end <= start:
            continue

        text = (segment.get("translated_text") or "").strip()
        if not text:
            continue

        lines.append(str(cue_number))
        lines.append(f"{_format_timestamp(start)} --> {_format_timestamp(end)}")
        lines.append(text)
        lines.append("")
        cue_number += 1

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
