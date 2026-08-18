"""
Thin ffmpeg/ffprobe wrappers for the dubbing pipeline: changing playback
speed of a rendered TTS clip, padding a short clip with trailing silence,
assembling all per-segment clips onto one master timeline at their original
timestamps, and muxing the result onto the source video.

Relies on the system ffmpeg/ffprobe binaries already on PATH - no new
Python dependencies.
"""

import json
import subprocess
from pathlib import Path
from typing import Optional


def _run_ffmpeg(args: list[str]) -> None:
    result = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr}")


def probe_duration_seconds(media_path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json",
            str(media_path),
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")

    return float(json.loads(result.stdout)["format"]["duration"])


def has_video_stream(media_path: Path) -> bool:
    """False for audio-only sources (mp3/wav/m4a/...), which the pipeline
    accepts as input just like a video. Cover art counts as audio-only: an
    mp3's embedded artwork is exposed as a video stream, but it's a single
    attached picture, not something that can carry a dub."""

    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v",
            "-show_entries", "stream=codec_type:stream_disposition=attached_pic",
            "-of", "json",
            str(media_path),
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")

    streams = json.loads(result.stdout).get("streams") or []

    return any(
        not (stream.get("disposition") or {}).get("attached_pic")
        for stream in streams
    )


def probe_video_dimensions(video_path: Path) -> tuple[int, int]:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")

    stream = json.loads(result.stdout)["streams"][0]
    return stream["width"], stream["height"]


# Crop preset name -> (ratio_w, ratio_h). "original" means no crop.
CROP_PRESETS = {
    "original": None,
    "9:16": (9, 16),
    "1:1": (1, 1),
    "16:9": (16, 9),
    "4:5": (4, 5),
}


def _crop_filter_for_preset(source_width: int, source_height: int, preset: str) -> Optional[str]:
    """Center-crop filter string to reach the target aspect ratio, or None
    for "original" (no crop). Crops (never pads) so resolution stays as
    high as possible."""

    ratio = CROP_PRESETS.get(preset)

    if ratio is None:
        return None

    ratio_w, ratio_h = ratio
    target_ratio = ratio_w / ratio_h
    source_ratio = source_width / source_height

    if source_ratio > target_ratio:
        crop_h = source_height
        crop_w = round(source_height * target_ratio)
    else:
        crop_w = source_width
        crop_h = round(source_width / target_ratio)

    # ffmpeg needs even dimensions for most codecs (yuv420p chroma subsampling)
    crop_w -= crop_w % 2
    crop_h -= crop_h % 2

    x = (source_width - crop_w) // 2
    y = (source_height - crop_h) // 2

    return f"crop={crop_w}:{crop_h}:{x}:{y}"


def change_speed(in_wav: Path, out_wav: Path, speed_factor: float, pitch_semitones: float = 0.0) -> Path:
    """Time-stretch (pitch-preserving) in_wav by speed_factor via rubberband -
    higher-quality formant-preserving stretch than ffmpeg's native atempo,
    especially noticeable near the 0.85x-1.25x clamp range this pipeline
    uses (less warbling/robotic artifacting on sped-up speech). pitch_semitones
    is an independent pitch shift (rubberband decouples tempo and pitch, so
    both are applied in one pass with no extra artifacting from chaining two
    filters)."""

    if abs(speed_factor - 1.0) < 1e-4 and abs(pitch_semitones) < 1e-4:
        _run_ffmpeg(["-i", str(in_wav), "-c", "copy", str(out_wav)])
        return out_wav

    pitch_ratio = 2 ** (pitch_semitones / 12)

    _run_ffmpeg([
        "-i", str(in_wav),
        "-af", f"rubberband=tempo={speed_factor:.6f}:pitch={pitch_ratio:.6f}",
        str(out_wav),
    ])

    return out_wav


# Tone preset name -> ffmpeg bass/treble filter string ("neutral" = no filter).
TONE_PRESETS = {
    "neutral": None,
    "warm": "bass=g=4,treble=g=-2",
    "bright": "treble=g=4,bass=g=-1",
}


def apply_tone_eq(in_wav: Path, out_wav: Path, preset: str) -> Path:
    """Shape the assembled track's tonal balance (warmer/brighter) via
    ffmpeg's bass/treble shelving filters. "neutral" is a no-op passthrough."""

    filt = TONE_PRESETS.get(preset)

    if not filt:
        _run_ffmpeg(["-i", str(in_wav), "-c", "copy", str(out_wav)])
        return out_wav

    _run_ffmpeg(["-i", str(in_wav), "-af", filt, str(out_wav)])
    return out_wav


def normalize_loudness(in_wav: Path, out_wav: Path, target_lufs: float = -16.0) -> Path:
    """EBU R128 loudness normalization (ffmpeg loudnorm) so output level is
    consistent regardless of source video/TTS voice loudness."""

    _run_ffmpeg([
        "-i", str(in_wav),
        "-af", f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11",
        str(out_wav),
    ])

    return out_wav


# Room preset name -> ffmpeg filter string ("dry" = no-op).
ROOM_PRESETS = {
    "dry": None,
    "room": "aecho=0.8:0.85:40:0.25",
    "hall": "aecho=0.8:0.9:80:0.35,aecho=0.8:0.85:150:0.2",
    "phone_call": "highpass=f=300,lowpass=f=3400,acompressor=threshold=-18dB:ratio=4:attack=5:release=50",
}


def apply_room_effect(in_wav: Path, out_wav: Path, preset: str) -> Path:
    """Give a segment's voice clip a sense of physical space (room/hall
    reverb) or a telephone-band character. Applied per segment before the
    pad/trim step - any tail this adds is caught by the existing
    overflow-trim safety net, so it can never bleed into the next segment."""

    filt = ROOM_PRESETS.get(preset)

    if not filt:
        _run_ffmpeg(["-i", str(in_wav), "-c", "copy", str(out_wav)])
        return out_wav

    _run_ffmpeg(["-i", str(in_wav), "-af", filt, str(out_wav)])
    return out_wav


def denoise_background(in_wav: Path, out_wav: Path) -> Path:
    """Clean up residual noise/artifacts in the demucs-isolated background
    track via ffmpeg's FFT denoiser, before it's mixed under the dub."""

    _run_ffmpeg(["-i", str(in_wav), "-af", "afftdn=nf=-25", str(out_wav)])
    return out_wav


def pad_to_duration(in_wav: Path, out_wav: Path, target_duration: float) -> Path:
    """Pad in_wav with trailing silence so its output length is exactly
    target_duration. Only meaningful when in_wav is shorter than target."""

    _run_ffmpeg([
        "-i", str(in_wav),
        "-af", "apad",
        "-t", f"{target_duration:.6f}",
        str(out_wav),
    ])

    return out_wav


def trim_to_duration(in_wav: Path, out_wav: Path, max_duration: float) -> Path:
    """Hard-cut in_wav to max_duration. Used as a last resort when a
    segment's audio is still too long even at max speed - guarantees it
    can never bleed into the next segment's start (sync safety net)."""

    _run_ffmpeg([
        "-i", str(in_wav),
        "-t", f"{max_duration:.6f}",
        str(out_wav),
    ])

    return out_wav


def extract_audio(video_path: Path, out_wav: Path, sample_rate: int = 44100) -> Path:
    """Extract the full original audio track from a video as mono PCM WAV,
    for source separation (vocals/background split)."""

    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    _run_ffmpeg([
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-acodec", "pcm_s16le",
        str(out_wav),
    ])

    return out_wav


BACKGROUND_MIX_MODES = ["flat", "ducked"]


def build_dubbed_track(
    segment_clips: list[dict],
    total_duration: float,
    sample_rate: int,
    out_wav: Path,
    background_track: Path = None,
    background_volume_db: float = -8.0,
    background_mix_mode: str = "flat",
) -> Path:
    """
    Assemble a full-length mono track of total_duration seconds, placing
    each segment clip at its original absolute start timestamp on top of
    an optional background_track (e.g. the music bed isolated by source
    separation), attenuated by background_volume_db so translated speech
    stays intelligible over it. Without background_track, the bed is
    silence (original behavior).

    background_mix_mode="flat" holds the background at a constant
    background_volume_db throughout (original behavior). "ducked" additionally
    sidechain-compresses the background against the voice bus, so music dips
    further under speech and rises back up in gaps instead of sitting at one
    level the whole time - background_volume_db is the resting/ceiling level
    either way.

    segment_clips: list of {"path": Path, "start_seconds": float}
    """

    if not segment_clips and not background_track:
        _run_ffmpeg([
            "-f", "lavfi", "-i", f"anullsrc=r={sample_rate}:cl=mono",
            "-t", f"{total_duration:.6f}",
            str(out_wav),
        ])
        return out_wav

    inputs = []
    filter_parts = []
    i = 0
    bg_input_index = None

    if background_track:
        inputs += ["-i", str(background_track)]
        bg_input_index = i
        i += 1

    voice_labels = []
    for clip in segment_clips:
        inputs += ["-i", str(clip["path"])]
        delay_ms = int(round(clip["start_seconds"] * 1000))
        filter_parts.append(f"[{i}]adelay={delay_ms}|{delay_ms}[a{i}]")
        voice_labels.append(f"[a{i}]")
        i += 1

    final_label = None

    if voice_labels:
        if len(voice_labels) == 1:
            filter_parts.append(f"{voice_labels[0]}anull[voice]")
        else:
            filter_parts.append(
                "".join(voice_labels) + f"amix=inputs={len(voice_labels)}:duration=longest:normalize=0[voice]"
            )
        final_label = "[voice]"

    if background_track:
        bg_label = f"[{bg_input_index}]"
        filter_parts.append(
            f"{bg_label}aresample={sample_rate},aformat=channel_layouts=mono,volume={background_volume_db}dB[bg]"
        )

        if final_label:
            if background_mix_mode == "ducked":
                filter_parts.append("[bg][voice]sidechaincompress=threshold=0.05:ratio=6:attack=20:release=300[bg_ducked]")
                filter_parts.append("[bg_ducked][voice]amix=inputs=2:duration=longest:normalize=0[mixed]")
            else:
                filter_parts.append("[bg][voice]amix=inputs=2:duration=longest:normalize=0[mixed]")
            final_label = "[mixed]"
        else:
            final_label = "[bg]"

    filter_complex = ";".join(filter_parts)

    _run_ffmpeg([
        *inputs,
        "-filter_complex", filter_complex,
        "-map", final_label,
        "-t", f"{total_duration:.6f}",
        str(out_wav),
    ])

    return out_wav


def _escape_subtitles_path(srt_path: Path) -> str:
    """ffmpeg's subtitles filter parses its argument like a mini config
    file, so both backslashes and the drive-letter colon need escaping on
    Windows (e.g. D:\\foo -> D\\:/foo)."""

    posix = str(srt_path).replace("\\", "/")
    return posix.replace(":", "\\:")


# Simple, readable burned-in caption style: white text, thin black outline,
# no background box, sitting a bit above the bottom edge.
CAPTION_FORCE_STYLE = (
    "FontName=Arial,FontSize=20,PrimaryColour=&H00FFFFFF,"
    "OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=0,MarginV=40"
)


# Canvas the dubbed track is rendered onto when the source was audio-only,
# per crop preset. Keeping the output an mp4 (rather than a bare audio file)
# means the review player, download link and burned-in captions all work for
# audio jobs without a second code path anywhere downstream.
AUDIO_CANVAS_COLOR = "0x0b0d11"
AUDIO_CANVAS_SIZES = {
    "original": (1280, 720),
    "16:9": (1280, 720),
    "9:16": (720, 1280),
    "1:1": (720, 720),
    "4:5": (720, 900),
}


def mux_audio_into_video(
    video_path: Path,
    audio_path: Path,
    out_path: Path,
    crop_preset: str = "original",
    trim_end_seconds: Optional[float] = None,
    subtitles_path: Optional[Path] = None,
) -> Path:
    """Replace the source video's audio track with audio_path. With
    crop_preset="original", no trim_end_seconds, and no subtitles_path, the
    video stream is copied untouched (fast, no re-encode) - same as before.
    Cropping or burning in captions forces a re-encode (can't filter with
    stream copy); trimming just caps output duration and works with either
    path.

    An audio-only source (no video stream at all) gets a plain colored canvas
    generated at the crop preset's aspect ratio instead of a copied picture,
    so the rest of the pipeline still ends up with one playable mp4."""

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    source_has_video = has_video_stream(video_path)

    video_filters = []

    if source_has_video:
        if crop_preset != "original":
            width, height = probe_video_dimensions(video_path)
            crop_filter = _crop_filter_for_preset(width, height, crop_preset)
            if crop_filter:
                video_filters.append(crop_filter)

        args = ["-i", str(video_path), "-i", str(audio_path)]
    else:
        width, height = AUDIO_CANVAS_SIZES.get(crop_preset, AUDIO_CANVAS_SIZES["original"])
        args = [
            "-f", "lavfi",
            "-i", f"color=c={AUDIO_CANVAS_COLOR}:s={width}x{height}:r=25",
            "-i", str(audio_path),
        ]

    if subtitles_path is not None:
        video_filters.append(f"subtitles='{_escape_subtitles_path(Path(subtitles_path))}':force_style='{CAPTION_FORCE_STYLE}'")

    if trim_end_seconds is not None:
        args += ["-t", f"{trim_end_seconds:.6f}"]

    args += ["-map", "0:v:0", "-map", "1:a:0"]

    if video_filters or not source_has_video:
        if video_filters:
            args += ["-vf", ",".join(video_filters)]
        args += ["-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p"]
    else:
        args += ["-c:v", "copy"]

    args += ["-c:a", "aac", "-shortest", str(out_path)]

    _run_ffmpeg(args)

    return out_path
