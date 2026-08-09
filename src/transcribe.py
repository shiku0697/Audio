import os
from pathlib import Path

import nvidia.cublas
import nvidia.cudnn
import nvidia.cuda_runtime

# CUDA DLL directories
cuda_paths = [
    Path(nvidia.cuda_runtime.__path__[0]) / "bin",
    Path(nvidia.cublas.__path__[0]) / "bin",
    Path(nvidia.cudnn.__path__[0]) / "bin",
]

for path in cuda_paths:
    if path.exists():
        os.add_dll_directory(str(path))

        # Also make the DLL directory visible to programs
        # that rely on the Windows PATH.
        os.environ["PATH"] = str(path) + os.pathsep + os.environ["PATH"]

from faster_whisper import WhisperModel


# ---------------------------------------------------------
# Project directories
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "input"
TRANSCRIPT_DIR = BASE_DIR / "transcripts"

TRANSCRIPT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------
# Find input video
# ---------------------------------------------------------

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".mov",
    ".avi",
    ".webm",
    ".m4v",
}


video_files = [
    file
    for file in INPUT_DIR.iterdir()
    if file.is_file() and file.suffix.lower() in VIDEO_EXTENSIONS
]


if not video_files:
    print()
    print("ERROR: No video found.")
    print()
    print(f"Put a video inside:")
    print(INPUT_DIR)
    print()
    print("Supported formats:")
    print(", ".join(sorted(VIDEO_EXTENSIONS)))
    raise SystemExit(1)


# Use the first video found
video = video_files[0]

print()
print("=" * 60)
print("LOCAL VIDEO TRANSLATOR")
print("=" * 60)
print()
print(f"Input video : {video.name}")
print(f"Input path  : {video}")
print()


# ---------------------------------------------------------
# Load Whisper
# ---------------------------------------------------------

print("Loading Whisper model...")
print("Model      : small")
print("Device     : NVIDIA CUDA")
print("Precision  : float16")
print()

model = WhisperModel(
    "small",
    device="cuda",
    compute_type="float16",
)


# ---------------------------------------------------------
# Transcription
# ---------------------------------------------------------

print("Starting transcription...")
print()

segments, info = model.transcribe(
    str(video),
    beam_size=5,
    vad_filter=True,
)


print()
print("-" * 60)
print(f"Detected language : {info.language}")
print(f"Confidence        : {info.language_probability:.2%}")
print("-" * 60)
print()


# ---------------------------------------------------------
# Output files
# ---------------------------------------------------------

txt_file = TRANSCRIPT_DIR / f"{video.stem}.txt"
srt_file = TRANSCRIPT_DIR / f"{video.stem}.srt"


# ---------------------------------------------------------
# Helper for SRT timestamps
# ---------------------------------------------------------

def format_timestamp(seconds: float) -> str:
    milliseconds = int(round(seconds * 1000))

    hours = milliseconds // 3_600_000
    milliseconds %= 3_600_000

    minutes = milliseconds // 60_000
    milliseconds %= 60_000

    seconds = milliseconds // 1000
    milliseconds %= 1000

    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"


# ---------------------------------------------------------
# Save transcript
# ---------------------------------------------------------

segment_number = 1

with open(txt_file, "w", encoding="utf-8") as txt, \
     open(srt_file, "w", encoding="utf-8") as srt:

    for segment in segments:

        text = segment.text.strip()

        if not text:
            continue

        start = format_timestamp(segment.start)
        end = format_timestamp(segment.end)

        # Console
        print(
            f"[{start} --> {end}] {text}"
        )

        # Plain text
        txt.write(text + "\n")

        # SRT
        srt.write(f"{segment_number}\n")
        srt.write(f"{start} --> {end}\n")
        srt.write(f"{text}\n\n")

        segment_number += 1


# ---------------------------------------------------------
# Finished
# ---------------------------------------------------------

print()
print("=" * 60)
print("TRANSCRIPTION COMPLETE")
print("=" * 60)
print()
print(f"Text transcript : {txt_file}")
print(f"SRT subtitles   : {srt_file}")
print()
print(f"Detected language: {info.language}")
print(f"Segments created : {segment_number - 1}")
print()
