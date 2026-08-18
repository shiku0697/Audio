"""
Video preparation: inspect an uploaded file, then cut it into clips the
dubbing pipeline can chew on one at a time.

Three separable concerns, in the order the UI walks through them:

  analyze_media()             what is this file? (ffprobe, metadata only)
  calculate_clip_boundaries() where do the cuts fall? (pure arithmetic)
  generate_clips()            actually write clip_001.mp4 ... (ffmpeg)

Only the last one is expensive, which is the whole point of the split: the
UI recalculates boundaries on every keystroke of the clip-count box and
never touches ffmpeg until the user commits.

Crop is a free-form pixel rectangle chosen on the video itself, which is a
different thing from audio_service's CROP_PRESETS (a center-crop to an
aspect ratio applied at export time). Both exist; this one runs first, on
the source, and is baked into the clip files.

The source file is only ever read. Clips land in their own directory.
"""

import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Callable, Optional

# The project's one ffmpeg abstraction lives in audio_service - reused here
# rather than reimplemented, so there's a single place that decides how
# ffmpeg is invoked (flags, error surface).
from app.services.audio_service import _run_ffmpeg


class MediaAnalysisError(Exception):
    """Raised when a file can't be read as media at all (corrupt, truncated,
    not actually a video). Carries a message meant for a human."""


class ClipPlanError(ValueError):
    """Raised for a crop/trim/clip-count combination that can't be honored.
    Message is user-facing."""


# ============================================================
# LIMITS
#
# There is deliberately NO duration-derived limit here: the user picks the
# number of clips and the selected region is divided equally among them. A
# 5-second region split into 10 clips is a legitimate request (0.5s each).
# The only floor is what ffmpeg can actually cut, and the only ceiling is a
# project-level guard against a runaway request.
# ============================================================

MIN_CLIP_COUNT = 1
MAX_CLIP_COUNT = 100

# Below roughly one frame at a normal frame rate there's nothing to encode -
# ffmpeg would emit an empty or single-frame file. Hard floor, not a policy.
MIN_CLIP_DURATION_SECONDS = 0.05

# Smallest crop rectangle worth encoding (also keeps the x264 encoder happy).
MIN_CROP_DIMENSION = 16


# ============================================================
# ANALYSIS
# ============================================================

def _ffprobe_json(media_path: Path) -> dict:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_format", "-show_streams",
            "-of", "json",
            str(media_path),
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        # Full ffprobe output stays in the server log; the caller gets a
        # sentence it can show someone.
        print(f"ffprobe failed on {media_path}: {result.stderr.strip()}")
        raise MediaAnalysisError("Unable to read this video. Please try another video.")

    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        raise MediaAnalysisError("Unable to read this video. Please try another video.")


def _parse_rate(rate: Optional[str]) -> Optional[float]:
    """ffprobe reports frame rates as fractions ("30000/1001"). "0/0" means
    the container didn't say."""

    if not rate or "/" not in rate:
        return None

    try:
        fraction = Fraction(rate)
    except (ZeroDivisionError, ValueError):
        return None

    return float(fraction) if fraction > 0 else None


def _first_float(*values) -> Optional[float]:
    for value in values:
        if value in (None, "", "N/A"):
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def analyze_media(media_path: Path) -> dict:
    """Everything the preparation UI needs to know about a source file,
    from one ffprobe call - no decoding, no loading the file into memory,
    regardless of how large it is.

    An mp3's embedded cover art is exposed by ffprobe as a video stream;
    it's skipped here for the same reason audio_service.has_video_stream()
    skips it - a still image can't be cropped or previewed as video.
    """

    media_path = Path(media_path)

    if not media_path.is_file():
        raise MediaAnalysisError("That file no longer exists on disk.")

    probe = _ffprobe_json(media_path)
    streams = probe.get("streams") or []
    fmt = probe.get("format") or {}

    video_stream = next(
        (
            s for s in streams
            if s.get("codec_type") == "video"
            and not (s.get("disposition") or {}).get("attached_pic")
        ),
        None,
    )
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = _first_float(
        fmt.get("duration"),
        (video_stream or {}).get("duration"),
        (audio_stream or {}).get("duration"),
    )

    if duration is None or duration <= 0:
        raise MediaAnalysisError("This file has no readable duration - it may be corrupt.")

    video_info = None

    if video_stream is not None:
        avg_fps = _parse_rate(video_stream.get("avg_frame_rate"))
        raw_fps = _parse_rate(video_stream.get("r_frame_rate"))
        fps = avg_fps or raw_fps

        width = int(video_stream.get("width") or 0)
        height = int(video_stream.get("height") or 0)

        if width <= 0 or height <= 0:
            raise MediaAnalysisError("Unable to read this video's dimensions - it may be corrupt.")

        video_info = {
            "width": width,
            "height": height,
            "fps": fps,
            # ffprobe's r_frame_rate is the smallest rate that can express
            # every timestamp; on a VFR file it sits well above the average.
            # Best-effort signal only, and container-dependent (matroska
            # declares a nominal rate instead of measuring one, so a VFR mkv
            # reads as constant here) - clip generation normalizes to CFR
            # either way, so nothing downstream depends on getting this right.
            "variable_frame_rate": bool(
                avg_fps and raw_fps and abs(raw_fps - avg_fps) / avg_fps > 0.05
            ),
            "codec": video_stream.get("codec_name"),
            "duration": _first_float(video_stream.get("duration")) or duration,
            # Kept for the clip encoder: passing the exact fraction through
            # to -r avoids rounding 30000/1001 to 29.97.
            "frame_rate_fraction": video_stream.get("avg_frame_rate")
            if avg_fps else video_stream.get("r_frame_rate"),
        }

    audio_info = None

    if audio_stream is not None:
        audio_info = {
            "codec": audio_stream.get("codec_name"),
            "sample_rate": int(audio_stream.get("sample_rate") or 0) or None,
            "channels": int(audio_stream.get("channels") or 0) or None,
            "duration": _first_float(audio_stream.get("duration")) or duration,
        }

    return {
        "filename": media_path.name,
        "size_bytes": media_path.stat().st_size,
        "duration": duration,
        "container": (fmt.get("format_name") or "").split(",")[0] or None,
        "has_video": video_info is not None,
        "has_audio": audio_info is not None,
        "video": video_info,
        "audio": audio_info,
    }


# ============================================================
# TRIM
# ============================================================

def normalize_trim(
    trim: Optional[dict],
    source_duration: float,
) -> dict:
    """The selected region, clamped to the source. Absent/partial trim means
    "the whole thing". Everything downstream measures against the returned
    duration - never the source duration."""

    start = 0.0
    end = source_duration

    if trim:
        if trim.get("start") is not None:
            start = float(trim["start"])
        if trim.get("end") is not None:
            end = float(trim["end"])

    if start < 0:
        raise ClipPlanError("The trim start can't be before the beginning of the video.")

    if end > source_duration + 1e-6:
        raise ClipPlanError("The trim end is past the end of the video.")

    end = min(end, source_duration)

    if end - start < MIN_CLIP_DURATION_SECONDS:
        raise ClipPlanError(
            "The selected region is too short - drag the trim handles further apart."
        )

    return {"start": start, "end": end, "duration": end - start}


# ============================================================
# CROP
# ============================================================

def normalize_crop(
    crop: Optional[dict],
    source_width: Optional[int],
    source_height: Optional[int],
) -> Optional[dict]:
    """Validate a free-form pixel crop rectangle against the source frame,
    or return None for "no crop". Dimensions are rounded down to even
    numbers because yuv420p chroma subsampling needs them - same constraint
    audio_service's aspect-preset crop works around."""

    if not crop or not crop.get("enabled", True):
        return None

    if not source_width or not source_height:
        raise ClipPlanError("This file has no picture to crop.")

    try:
        x = int(round(float(crop["x"])))
        y = int(round(float(crop["y"])))
        width = int(round(float(crop["width"])))
        height = int(round(float(crop["height"])))
    except (KeyError, TypeError, ValueError):
        raise ClipPlanError("The selected crop area is invalid. Please adjust the crop.")

    # Even dimensions, and an even origin so the chroma planes line up.
    width -= width % 2
    height -= height % 2
    x -= x % 2
    y -= y % 2

    if width < MIN_CROP_DIMENSION or height < MIN_CROP_DIMENSION:
        raise ClipPlanError(
            f"The selected crop area is too small (minimum {MIN_CROP_DIMENSION}x{MIN_CROP_DIMENSION} pixels)."
        )

    if x < 0 or y < 0 or x + width > source_width or y + height > source_height:
        raise ClipPlanError("The selected crop area is invalid. Please adjust the crop.")

    # A crop covering the whole frame is a no-op - skip it so an untouched
    # video isn't scaled or re-framed for nothing.
    if x == 0 and y == 0 and width == source_width - (source_width % 2) and height == source_height - (source_height % 2):
        return None

    return {"x": x, "y": y, "width": width, "height": height}


# ============================================================
# EQUAL SPLITTING
#
# Each boundary is computed from the selected region's exact start/duration,
# never by accumulating a rounded per-clip duration - that's what keeps a
# 100s/3 split at 33.333.../66.666.../100.0 instead of drifting to 99.99,
# and what makes the last clip land exactly on the selected end.
# ============================================================

def calculate_clip_boundaries(
    selected_start: float,
    selected_end: float,
    clip_count: int,
) -> list[dict]:
    """Divide [selected_start, selected_end] into clip_count equal parts.

    Guarantees, for any count: clip 1 starts exactly at selected_start, the
    last clip ends exactly at selected_end, clip i's end is clip i+1's start
    (no gaps, no overlaps).
    """

    if isinstance(clip_count, bool) or not isinstance(clip_count, int):
        raise ClipPlanError("The number of clips must be a whole number.")

    if clip_count < MIN_CLIP_COUNT:
        raise ClipPlanError("Choose at least one clip.")

    if clip_count > MAX_CLIP_COUNT:
        raise ClipPlanError(f"That's more clips than this app will make at once (maximum {MAX_CLIP_COUNT}).")

    selected_duration = selected_end - selected_start

    if selected_duration <= 0:
        raise ClipPlanError("The selected region is empty - drag the trim handles further apart.")

    clip_duration = selected_duration / clip_count

    if clip_duration < MIN_CLIP_DURATION_SECONDS:
        raise ClipPlanError(
            f"{clip_count} clips would be {clip_duration:.3f}s each, which is too short to cut "
            f"(minimum {MIN_CLIP_DURATION_SECONDS}s). Choose fewer clips or select a longer region."
        )

    boundaries = []

    for index in range(clip_count):
        start = selected_start + selected_duration * index / clip_count
        end = selected_start + selected_duration * (index + 1) / clip_count

        # Belt and braces: floating point can leave the computed last
        # boundary a few ulps off the selected end, and "ends exactly at the
        # selected end" is a promise this function makes.
        if index == clip_count - 1:
            end = selected_end

        boundaries.append({
            "index": index + 1,
            "clip_id": f"clip_{index + 1:03d}",
            "start": start,
            "end": end,
            "duration": end - start,
        })

    return boundaries


def plan_clips(
    media_info: dict,
    crop: Optional[dict] = None,
    trim: Optional[dict] = None,
    clip_count: int = 1,
) -> dict:
    """The whole preparation configuration resolved and validated, without
    running ffmpeg - crop -> trim -> selected region -> equal boundaries.
    This is what the UI calls while the user is still dragging things."""

    video = media_info.get("video") or {}

    resolved_crop = normalize_crop(crop, video.get("width"), video.get("height"))
    resolved_trim = normalize_trim(trim, media_info["duration"])
    boundaries = calculate_clip_boundaries(
        resolved_trim["start"], resolved_trim["end"], clip_count,
    )

    return {
        "source_duration": media_info["duration"],
        "crop": resolved_crop,
        "trim": resolved_trim,
        "clip_count": clip_count,
        "clip_duration": resolved_trim["duration"] / clip_count,
        "clips": boundaries,
    }


# ============================================================
# CLIP GENERATION
# ============================================================

def prep_id_for_source(source_path: Path) -> str:
    """A stable id per source file, so re-preparing the same upload with
    different settings reuses (and clears) one directory instead of leaving
    a trail of abandoned clip sets on disk."""

    stem = Path(source_path).stem
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_").lower() or "source"


def _encode_clip(
    source_path: Path,
    out_path: Path,
    start: float,
    duration: float,
    crop: Optional[dict],
    media_info: dict,
) -> None:
    """Cut one clip, re-encoding it.

    Stream copy is deliberately not used, even without a crop: copying can
    only cut on keyframes, so the clip would start at the nearest earlier
    keyframe and the equal-split boundaries this whole feature is about
    would not survive the trip to disk. A crop rules copying out anyway.

    -ss before -i seeks fast (container index) and, because the output is
    re-encoded, still lands on the exact requested timestamp.
    """

    video = media_info.get("video") or {}
    audio = media_info.get("audio") or {}

    if not video and not audio:
        raise ClipPlanError("This file has neither a video nor an audio track to cut.")

    args = [
        "-ss", f"{start:.6f}",
        "-i", str(source_path),
        "-t", f"{duration:.6f}",
    ]

    if video:
        if crop:
            args += ["-vf", f"crop={crop['width']}:{crop['height']}:{crop['x']}:{crop['y']}"]

        args += ["-map", "0:v:0"]
        args += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]

        # Constant frame rate at the source's average rate. On a VFR source
        # this is what keeps the clip's real duration equal to its requested
        # duration (and stops the picture drifting away from the audio over a
        # long clip); on a CFR source it's a no-op. The exact fraction is
        # passed through so 30000/1001 doesn't become 29.97.
        frame_rate = video.get("frame_rate_fraction")
        if frame_rate and frame_rate != "0/0":
            args += ["-fps_mode", "cfr", "-r", str(frame_rate)]

    if audio:
        # "?" so a source whose audio stream disappears mid-file doesn't
        # abort the whole cut.
        args += ["-map", "0:a:0?"]

    if audio:
        args += ["-c:a", "aac"]

        if audio.get("sample_rate"):
            args += ["-ar", str(audio["sample_rate"])]
        if audio.get("channels"):
            args += ["-ac", str(audio["channels"])]

        # Pad/trim the audio at the seek point so the first audio sample
        # lines up with the first video frame instead of wherever the packet
        # boundary happened to fall - the source of A/V drift when cutting
        # mid-GOP.
        args += ["-af", "aresample=async=1:first_pts=0"]

    args += ["-movflags", "+faststart", str(out_path)]

    _run_ffmpeg(args)


def generate_clips(
    source_path: Path,
    clips_dir: Path,
    media_info: dict,
    crop: Optional[dict] = None,
    trim: Optional[dict] = None,
    clip_count: int = 1,
    source_display_name: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> dict:
    """Write clip_001.mp4 ... clip_NNN.mp4 into clips_dir and return the
    metadata for the set (also persisted as clips.json next to them).

    The source file is only read. clips_dir is emptied first, so re-running
    with different crop/trim/count leaves no clips from the previous attempt
    behind.
    """

    source_path = Path(source_path)
    clips_dir = Path(clips_dir)

    plan = plan_clips(media_info, crop=crop, trim=trim, clip_count=clip_count)

    # Obsolete clips from an earlier configuration would otherwise sit next
    # to the new ones with the same names for the first N and stale files
    # beyond them.
    if clips_dir.exists():
        shutil.rmtree(clips_dir)
    clips_dir.mkdir(parents=True, exist_ok=True)

    clips = []
    total = len(plan["clips"])

    for boundary in plan["clips"]:
        filename = f"{boundary['clip_id']}.mp4"
        out_path = clips_dir / filename

        if progress_callback:
            progress_callback(boundary["index"], total)

        print(
            f"  {boundary['clip_id']}: {boundary['start']:.3f}s -> {boundary['end']:.3f}s "
            f"({boundary['duration']:.3f}s){' cropped' if plan['crop'] else ''}"
        )

        _encode_clip(
            source_path, out_path,
            start=boundary["start"],
            duration=boundary["duration"],
            crop=plan["crop"],
            media_info=media_info,
        )

        clip_info = analyze_media(out_path)

        clips.append({
            "clip_id": boundary["clip_id"],
            "index": boundary["index"],
            "start": boundary["start"],
            "end": boundary["end"],
            "duration": boundary["duration"],
            "crop": plan["crop"],
            "file": filename,
            "path": str(out_path),
            # What ffmpeg actually produced, as opposed to what was asked
            # for - the two should agree to within a frame, and the review
            # step shows this number.
            "actual_duration": clip_info["duration"],
            "width": (clip_info.get("video") or {}).get("width"),
            "height": (clip_info.get("video") or {}).get("height"),
            "has_audio": clip_info["has_audio"],
        })

    metadata = {
        "prep_id": clips_dir.name,
        "source_path": str(source_path),
        "source_display_name": source_display_name or source_path.name,
        "source_duration": plan["source_duration"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "crop": plan["crop"],
        "trim": plan["trim"],
        "clip_count": plan["clip_count"],
        "clip_duration": plan["clip_duration"],
        "clips": clips,
    }

    (clips_dir / "clips.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8",
    )

    return metadata


def load_clip_metadata(clips_dir: Path) -> dict:
    path = Path(clips_dir) / "clips.json"

    if not path.exists():
        raise FileNotFoundError(f"No clips.json in {clips_dir}")

    return json.loads(path.read_text(encoding="utf-8"))
