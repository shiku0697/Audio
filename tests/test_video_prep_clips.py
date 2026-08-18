"""
End-to-end clip generation checks for app/services/video_prep_service.py -
the ffmpeg half, complementing the pure arithmetic in
tests/test_video_prep_service.py.

Builds its own test footage with ffmpeg's lavfi source (a 10s video of five
2-second solid colours plus a tone), so the cut positions can actually be
verified rather than assumed: clip N's middle frame must be the colour that
was on screen at that moment in the source. A cut landing on the wrong
keyframe shows up immediately as the wrong colour.

Also covers: crop, crop+trim+split together, audio/video duration agreement,
a source with no audio track, a variable-frame-rate source, a corrupt file,
regeneration cleanup, and that the source file is never touched.

Takes ~30-60s (it encodes ~20 short clips).

Run with the project venv:
    D:\\Project\\.venv\\Scripts\\python.exe tests\\test_video_prep_clips.py
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.video_prep_service import (
    ClipPlanError,
    MediaAnalysisError,
    analyze_media,
    generate_clips,
    load_clip_metadata,
)


WORK_DIR = PROJECT_ROOT / "data" / "work" / "test_video_prep"

SOURCE_WIDTH, SOURCE_HEIGHT = 640, 360
SOURCE_FPS = 30

# Five 2-second bands. A clip's middle frame identifies which band it was
# cut from, which is what makes cut accuracy observable.
BANDS = [
    ("red", (255, 0, 0)),
    ("green", (0, 255, 0)),
    ("blue", (0, 0, 255)),
    ("yellow", (255, 255, 0)),
    ("magenta", (255, 0, 255)),
]
BAND_SECONDS = 2
SOURCE_DURATION = len(BANDS) * BAND_SECONDS

# yuv420p round-trips these primaries with a few units of error; the bands
# are far enough apart in RGB that nearest-match is unambiguous.
COLOUR_TOLERANCE = 60


def _ffmpeg(args: list[str]) -> None:
    result = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"test fixture ffmpeg failed: {result.stderr}")


def build_colour_source(path: Path, with_audio: bool = True) -> Path:
    """10s, 5 colour bands of 2s each, optional 440Hz tone."""

    inputs = []
    for _, (r, g, b) in BANDS:
        inputs += ["-f", "lavfi", "-i", f"color=c=0x{r:02x}{g:02x}{b:02x}:s={SOURCE_WIDTH}x{SOURCE_HEIGHT}:r={SOURCE_FPS}:d={BAND_SECONDS}"]

    concat = "".join(f"[{i}:v]" for i in range(len(BANDS))) + f"concat=n={len(BANDS)}:v=1:a=0[v]"

    args = [*inputs]

    if with_audio:
        args += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={SOURCE_DURATION}"]

    args += ["-filter_complex", concat, "-map", "[v]"]

    if with_audio:
        args += ["-map", f"{len(BANDS)}:a", "-c:a", "aac", "-ar", "48000", "-ac", "1"]

    args += ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-t", str(SOURCE_DURATION), str(path)]

    _ffmpeg(args)
    return path


def build_vfr_source(path: Path, work: Path) -> Path:
    """A genuinely variable-frame-rate file: the first half keeps one frame
    in four (7.5fps) and the second half keeps every frame (30fps), with the
    original timestamps preserved (-fps_mode vfr) rather than resampled.
    That leaves ffprobe reporting r_frame_rate=30 against a much lower
    average, which is exactly the shape of a real VFR screen recording."""

    _ffmpeg([
        "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=6",
        "-f", "lavfi", "-i", "sine=frequency=300:sample_rate=48000:duration=6",
        "-vf", "select='if(lt(t,3),not(mod(n,4)),1)'",
        "-fps_mode", "vfr",
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "48000",
        str(path),
    ])
    return path


def frame_timestamp_gaps(video_path: Path) -> list[float]:
    """Gaps between successive video frame timestamps. Constant on a CFR
    file; all over the place on a VFR one."""

    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "packet=pts_time", "-of", "csv=p=0",
            str(video_path),
        ],
        capture_output=True, text=True,
    )

    stamps = sorted(float(line) for line in result.stdout.split() if line.strip())
    return [round(b - a, 4) for a, b in zip(stamps, stamps[1:])]


def average_rgb(video_path: Path, at_seconds: float) -> tuple[int, int, int]:
    """The frame at at_seconds, scaled to a single pixel - i.e. its average
    colour - read straight off ffmpeg's stdout."""

    result = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-ss", f"{at_seconds:.6f}", "-i", str(video_path),
            "-frames:v", "1",
            "-vf", "scale=1:1",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        capture_output=True,
    )

    if result.returncode != 0 or len(result.stdout) < 3:
        raise RuntimeError(f"could not sample a frame at {at_seconds}s: {result.stderr.decode(errors='replace')}")

    return tuple(result.stdout[:3])


def nearest_band(rgb: tuple[int, int, int]) -> str:
    def distance(candidate):
        return sum((a - b) ** 2 for a, b in zip(rgb, candidate))

    name, colour = min(BANDS, key=lambda band: distance(band[1]))
    return name if distance(colour) <= COLOUR_TOLERANCE ** 2 else f"unknown{rgb}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run():
    failures = []

    def check(label, condition, detail=""):
        print(f"  {'PASS' if condition else 'FAIL'}  {label}")
        if not condition:
            failures.append(f"{label}{': ' + detail if detail else ''}")

    WORK_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Fixtures
    # --------------------------------------------------------
    print("building test footage:")

    source = build_colour_source(WORK_DIR / "source.mp4")
    silent_source = build_colour_source(WORK_DIR / "source_silent.mp4", with_audio=False)
    print(f"  built {source.name} and {silent_source.name}")

    # --------------------------------------------------------
    # Analysis
    # --------------------------------------------------------
    print("analysis:")

    info = analyze_media(source)

    check("duration is read", abs(info["duration"] - SOURCE_DURATION) < 0.2, str(info["duration"]))
    check("dimensions are read", (info["video"]["width"], info["video"]["height"]) == (SOURCE_WIDTH, SOURCE_HEIGHT), str(info["video"]))
    check("fps is read", abs((info["video"]["fps"] or 0) - SOURCE_FPS) < 0.5, str(info["video"]["fps"]))
    check("video codec is read", info["video"]["codec"] == "h264", str(info["video"]["codec"]))
    check("container is read", bool(info["container"]), str(info["container"]))
    check("audio is detected", info["has_audio"] is True)
    check("audio codec is read", info["audio"]["codec"] == "aac", str(info["audio"]))
    check("audio sample rate is read", info["audio"]["sample_rate"] == 48000, str(info["audio"]))
    check("audio channels are read", info["audio"]["channels"] == 1, str(info["audio"]))
    check("audio duration is read", abs(info["audio"]["duration"] - SOURCE_DURATION) < 0.3, str(info["audio"]))

    silent_info = analyze_media(silent_source)
    check("a video with no audio track reports has_audio false",
          silent_info["has_audio"] is False and silent_info["audio"] is None, str(silent_info["audio"]))

    print("corrupt input:")
    corrupt = WORK_DIR / "corrupt.mp4"
    corrupt.write_bytes(b"this is not a video" * 200)

    try:
        analyze_media(corrupt)
        check("a corrupt file raises a readable error", False, "no error raised")
    except MediaAnalysisError as exc:
        check("a corrupt file raises a readable error", "Unable to read this video" in str(exc), str(exc))

    try:
        analyze_media(WORK_DIR / "does_not_exist.mp4")
        check("a missing file raises a readable error", False, "no error raised")
    except MediaAnalysisError as exc:
        check("a missing file raises a readable error", True, str(exc))

    # --------------------------------------------------------
    # Split: 5 equal clips over the whole source
    # --------------------------------------------------------
    print("split (5 clips, whole source) - cuts land where they should:")

    source_hash_before = sha256(source)
    clips_dir = WORK_DIR / "clips_five"

    metadata = generate_clips(
        source, clips_dir, info, crop=None, trim=None, clip_count=5,
        source_display_name="source.mp4",
    )

    check("five clip files exist with predictable names",
          [c["file"] for c in metadata["clips"]] == [f"clip_{i:03d}.mp4" for i in range(1, 6)],
          str([c["file"] for c in metadata["clips"]]))
    check("all five files are on disk", all(Path(c["path"]).is_file() for c in metadata["clips"]))

    for clip, (expected_band, _) in zip(metadata["clips"], BANDS):
        sampled = nearest_band(average_rgb(Path(clip["path"]), clip["duration"] / 2))
        check(f"{clip['clip_id']} was cut from the {expected_band} band",
              sampled == expected_band, f"sampled {sampled}")

    for clip in metadata["clips"]:
        check(f"{clip['clip_id']} is {clip['duration']:.2f}s on disk as requested",
              abs(clip["actual_duration"] - clip["duration"]) < 0.15,
              f"asked {clip['duration']:.4f}s, got {clip['actual_duration']:.4f}s")

    print("audio and video stay in step:")
    for clip in metadata["clips"]:
        clip_info = analyze_media(Path(clip["path"]))
        drift = abs(clip_info["video"]["duration"] - clip_info["audio"]["duration"])
        check(f"{clip['clip_id']} audio/video durations agree", drift < 0.15, f"drift {drift:.4f}s")

    check("audio is preserved in every clip", all(c["has_audio"] for c in metadata["clips"]))
    check("clip metadata was written",
          (clips_dir / "clips.json").exists()
          and load_clip_metadata(clips_dir)["clip_count"] == 5)

    saved = json.loads((clips_dir / "clips.json").read_text(encoding="utf-8"))
    check("metadata records source, boundaries and crop",
          saved["source_path"] == str(source)
          and saved["crop"] is None
          and abs(saved["clips"][0]["start"] - 0.0) < 1e-9
          and abs(saved["clips"][-1]["end"] - SOURCE_DURATION) < 0.2,
          str(saved["trim"]))

    print("the original file is untouched:")
    check("source bytes are unchanged after generating clips", sha256(source) == source_hash_before)

    # --------------------------------------------------------
    # Crop only
    # --------------------------------------------------------
    print("crop:")

    crop = {"enabled": True, "x": 80, "y": 40, "width": 320, "height": 180}
    cropped = generate_clips(source, WORK_DIR / "clips_crop", info, crop=crop, trim=None, clip_count=1)
    cropped_clip = cropped["clips"][0]

    check("cropped clip has the cropped dimensions",
          (cropped_clip["width"], cropped_clip["height"]) == (320, 180),
          f"{cropped_clip['width']}x{cropped_clip['height']}")
    check("crop does not change the duration",
          abs(cropped_clip["actual_duration"] - SOURCE_DURATION) < 0.2, str(cropped_clip["actual_duration"]))
    check("crop is recorded in the clip metadata",
          cropped_clip["crop"] == {"x": 80, "y": 40, "width": 320, "height": 180}, str(cropped_clip["crop"]))
    check("cropped clip keeps its audio", cropped_clip["has_audio"] is True)

    # --------------------------------------------------------
    # Trim only
    # --------------------------------------------------------
    print("trim:")

    trimmed = generate_clips(source, WORK_DIR / "clips_trim", info, crop=None, trim={"start": 4.0, "end": 6.0}, clip_count=1)
    trimmed_clip = trimmed["clips"][0]

    check("trimmed clip is the selected length",
          abs(trimmed_clip["actual_duration"] - 2.0) < 0.15, str(trimmed_clip["actual_duration"]))
    check("trimmed clip starts at the selected point (blue band)",
          nearest_band(average_rgb(Path(trimmed_clip["path"]), 1.0)) == "blue")
    check("the trim is recorded", trimmed["trim"] == {"start": 4.0, "end": 6.0, "duration": 2.0}, str(trimmed["trim"]))

    # --------------------------------------------------------
    # Crop + trim + split together
    # --------------------------------------------------------
    print("crop + trim + split together:")

    combined = generate_clips(
        source, WORK_DIR / "clips_combined", info,
        crop={"enabled": True, "x": 0, "y": 0, "width": 320, "height": 360},
        trim={"start": 2.0, "end": 8.0},
        clip_count=3,
    )

    check("three clips of 2s each", len(combined["clips"]) == 3
          and all(abs(c["duration"] - 2.0) < 1e-9 for c in combined["clips"]),
          str([c["duration"] for c in combined["clips"]]))
    check("boundaries are contiguous and end at the trim end",
          [round(c["start"], 6) for c in combined["clips"]] == [2.0, 4.0, 6.0]
          and combined["clips"][-1]["end"] == 8.0,
          str(combined["clips"]))

    for clip, expected_band in zip(combined["clips"], ["green", "blue", "yellow"]):
        sampled = nearest_band(average_rgb(Path(clip["path"]), clip["duration"] / 2))
        check(f"{clip['clip_id']} covers the {expected_band} band", sampled == expected_band, f"sampled {sampled}")

    check("every clip carries the crop",
          all((c["width"], c["height"]) == (320, 360) for c in combined["clips"]),
          str([(c["width"], c["height"]) for c in combined["clips"]]))
    check("durations on disk match the plan",
          all(abs(c["actual_duration"] - c["duration"]) < 0.15 for c in combined["clips"]),
          str([(c["duration"], c["actual_duration"]) for c in combined["clips"]]))

    # --------------------------------------------------------
    # No audio track
    # --------------------------------------------------------
    print("source with no audio track:")

    silent_clips = generate_clips(silent_source, WORK_DIR / "clips_silent", silent_info, clip_count=2)

    check("clips are still produced", len(silent_clips["clips"]) == 2
          and all(Path(c["path"]).is_file() for c in silent_clips["clips"]))
    check("clips report no audio", all(c["has_audio"] is False for c in silent_clips["clips"]))
    check("durations are still correct",
          all(abs(c["actual_duration"] - 5.0) < 0.2 for c in silent_clips["clips"]),
          str([c["actual_duration"] for c in silent_clips["clips"]]))

    # --------------------------------------------------------
    # Variable frame rate
    # --------------------------------------------------------
    print("variable frame rate source:")

    vfr_source = build_vfr_source(WORK_DIR / "source_vfr.mp4", WORK_DIR)
    vfr_info = analyze_media(vfr_source)
    source_gaps = frame_timestamp_gaps(vfr_source)
    print(f"  detected variable_frame_rate={vfr_info['video']['variable_frame_rate']}, "
          f"avg fps={vfr_info['video']['fps']}, distinct frame gaps={sorted(set(source_gaps))[:5]}")

    # Without this the rest of the section would happily "pass" against a
    # constant-frame-rate file and prove nothing.
    check("the fixture really has irregular frame timing",
          len(set(source_gaps)) > 1, str(sorted(set(source_gaps))[:8]))
    check("analysis flags the source as variable frame rate",
          vfr_info["video"]["variable_frame_rate"] is True, str(vfr_info["video"]))

    vfr_clips = generate_clips(vfr_source, WORK_DIR / "clips_vfr", vfr_info, clip_count=2)

    check("VFR source splits into the requested clips", len(vfr_clips["clips"]) == 2)
    check("VFR clip durations are accurate",
          all(abs(c["actual_duration"] - c["duration"]) < 0.2 for c in vfr_clips["clips"]),
          str([(round(c["duration"], 3), round(c["actual_duration"], 3)) for c in vfr_clips["clips"]]))

    for clip in vfr_clips["clips"]:
        clip_info = analyze_media(Path(clip["path"]))
        drift = abs(clip_info["video"]["duration"] - clip_info["audio"]["duration"])
        check(f"VFR {clip['clip_id']} audio/video stay in step", drift < 0.2, f"drift {drift:.4f}s")

    # The clips themselves are normalized to a constant rate, which is what
    # keeps their real duration equal to their requested duration and stops
    # picture and sound drifting apart over a long clip.
    clip_gaps = frame_timestamp_gaps(Path(vfr_clips["clips"][0]["path"]))
    check("clips cut from a VFR source come out constant frame rate",
          len(set(clip_gaps)) <= 2, str(sorted(set(clip_gaps))[:8]))

    # --------------------------------------------------------
    # Repeated processing
    # --------------------------------------------------------
    print("regenerating with different settings:")

    again = generate_clips(source, clips_dir, info, crop=None, trim={"start": 0, "end": 4}, clip_count=2)

    remaining = sorted(p.name for p in clips_dir.iterdir())
    check("obsolete clips from the previous run are gone",
          remaining == ["clip_001.mp4", "clip_002.mp4", "clips.json"], str(remaining))
    check("the new configuration is what's on disk",
          len(again["clips"]) == 2 and abs(again["clips"][0]["duration"] - 2.0) < 1e-9,
          str(again["trim"]))
    check("the source survived regeneration too", sha256(source) == source_hash_before)

    # --------------------------------------------------------
    # Rejected configurations never write anything
    # --------------------------------------------------------
    print("invalid configurations are refused before any encoding:")

    reject_dir = WORK_DIR / "clips_rejected"

    for label, kwargs in [
        ("crop outside the frame", {"crop": {"enabled": True, "x": 600, "y": 0, "width": 400, "height": 200}}),
        ("trim past the end", {"trim": {"start": 0, "end": 999}}),
        ("zero clips", {"clip_count": 0}),
    ]:
        try:
            generate_clips(source, reject_dir, info, **kwargs)
            check(label, False, "no error raised")
        except ClipPlanError as exc:
            check(f"{label} -> {exc}", True)

    check("nothing was written for the rejected configurations", not reject_dir.exists())

    print()
    print("=" * 60)

    if failures:
        print(f"FAILED ({len(failures)} assertion(s)):")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)

    print("PASSED - clips are cut where asked, cropped, in sync, and the source is untouched")


if __name__ == "__main__":
    run()
