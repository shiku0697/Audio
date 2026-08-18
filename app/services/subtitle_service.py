"""
Builds caption files from a job's segments, in any of the languages the job
carries a caption track for.

Two formats, because the two jobs are different: .srt is what ffmpeg burns
into the picture and what every desktop player and editing tool reads, while
.vtt is what a browser <track> element needs. Both are written from the same
cue list, so a burned-in caption and a downloaded sidecar file can never
disagree.
"""

from pathlib import Path
from typing import Optional


def _format_timestamp(seconds: float, separator: str = ",") -> str:
    seconds = max(0.0, seconds)
    total_ms = round(seconds * 1000)
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    secs, ms = divmod(rem_ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{ms:03d}"


def build_cues(
    segments: list[dict],
    output_duration: float,
    texts: Optional[list[str]] = None,
) -> list[tuple[float, float, str]]:
    """(start, end, text) per visible caption.

    A cue ends when its dubbed audio actually ends, not when the original
    speaker stopped. The two differ once a segment has been sped up, padded
    or trimmed to fit its slot, and timing the caption to the original
    transcript left it on screen after the voice had moved on (measured at
    up to 0.7s on real jobs). Each clip's true length is recorded as
    final_clip_duration during synthesis; jobs synthesized before that
    existed fall back to the original end.

    texts overrides what each cue says, by segment position - that is how a
    caption track in a language other than the dub's is drawn against the
    same timings. Without it the dubbed text is used.

    Segments at or past output_duration are skipped, matching the segments
    the synthesis step itself drops.
    """

    cues: list[tuple[float, float, str]] = []

    for position, segment in enumerate(segments):
        start = segment["start"]
        if start >= output_duration:
            continue

        clip_duration = segment.get("final_clip_duration")
        audio_end = start + clip_duration if clip_duration else segment["end"]

        end = min(audio_end, output_duration)
        if end <= start:
            continue

        if texts is not None:
            text = (texts[position] if position < len(texts) else "") or ""
        else:
            text = segment.get("translated_text") or ""

        text = text.strip()
        if not text:
            continue

        cues.append((start, end, text))

    return cues


def build_srt(
    segments: list[dict],
    out_path: Path,
    output_duration: float,
    texts: Optional[list[str]] = None,
) -> Path:
    """One .srt cue per segment. See build_cues for the timing rules."""

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []

    for number, (start, end, text) in enumerate(build_cues(segments, output_duration, texts), start=1):
        lines.append(str(number))
        lines.append(f"{_format_timestamp(start)} --> {_format_timestamp(end)}")
        lines.append(text)
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def build_vtt(
    segments: list[dict],
    out_path: Path,
    output_duration: float,
    texts: Optional[list[str]] = None,
) -> Path:
    """The same cues as WebVTT, which is the only subtitle format a browser
    <track> will load - so the editor can show captions over the preview
    player without burning them into the video first."""

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = ["WEBVTT", ""]

    for start, end, text in build_cues(segments, output_duration, texts):
        lines.append(f"{_format_timestamp(start, '.')} --> {_format_timestamp(end, '.')}")
        lines.append(text)
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
