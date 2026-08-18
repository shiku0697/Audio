from pathlib import Path
import ctypes
import os
import sys

# ---------------------------------------------------------
# CUDA DLL paths for the NVIDIA packages inside our .venv
# ---------------------------------------------------------

site_packages = Path(sys.prefix) / "Lib" / "site-packages"

cublas_bin = site_packages / "nvidia" / "cublas" / "bin"
cudnn_bin = site_packages / "nvidia" / "cudnn" / "bin"

if cublas_bin.exists():
    os.add_dll_directory(str(cublas_bin))

if cudnn_bin.exists():
    os.add_dll_directory(str(cudnn_bin))


from faster_whisper import WhisperModel


_model = None


def get_model():
    global _model

    if _model is None:
        print("Loading Whisper model...")
        print("Model      : large-v3")
        print("Device     : NVIDIA CUDA")
        print("Precision  : int8_float16")

        # This GPU has 4GB VRAM - large-v3 in plain float16 uses ~3.2GB+
        # and leaves no headroom, causing CUDA OOM on the next request.
        # int8_float16 (int8 weights, float16 activations) uses ~1.6GB with
        # negligible accuracy loss - confirmed via direct measurement.
        _model = WhisperModel(
            "large-v3",
            device="cuda",
            compute_type="int8_float16",
        )

    return _model


def transcribe_video(video_path: str, output_dir: str):
    video = Path(video_path)
    output = Path(output_dir)

    output.mkdir(parents=True, exist_ok=True)

    model = get_model()

    print(f"Transcribing: {video}")

    segments, info = model.transcribe(
        str(video),
        beam_size=5,
        vad_filter=True,
        # Without this, Whisper can get stuck in a loop repeating the same
        # phrase verbatim across several consecutive segments - confirmed on
        # a real clip whose last four segments all came back as the exact
        # same sentence, over audio the model likely had low confidence in
        # (near-silence/background noise near the clip's end). Blocking a
        # 3-word phrase from repeating breaks the loop; every other
        # transcript tested against this (including ones with genuine
        # short repeated phrases like "Oh, God.") came back unchanged.
        no_repeat_ngram_size=3,
    )

    segments = list(segments)

    txt_path = output / f"{video.stem}.txt"
    srt_path = output / f"{video.stem}.srt"

    # -----------------------------------------------------
    # Plain transcript
    # -----------------------------------------------------

    transcript_lines = []

    for segment in segments:
        transcript_lines.append(segment.text.strip())

    txt_path.write_text(
        "\n".join(transcript_lines),
        encoding="utf-8",
    )

    # -----------------------------------------------------
    # SRT subtitles
    # -----------------------------------------------------

    def format_time(seconds):
        milliseconds = int(round(seconds * 1000))

        hours = milliseconds // 3_600_000
        milliseconds %= 3_600_000

        minutes = milliseconds // 60_000
        milliseconds %= 60_000

        seconds_value = milliseconds // 1000
        milliseconds %= 1000

        return (
            f"{hours:02d}:"
            f"{minutes:02d}:"
            f"{seconds_value:02d},"
            f"{milliseconds:03d}"
        )

    srt_blocks = []

    for index, segment in enumerate(segments, start=1):
        start = format_time(segment.start)
        end = format_time(segment.end)
        text = segment.text.strip()

        srt_blocks.append(
            f"{index}\n"
            f"{start} --> {end}\n"
            f"{text}\n"
        )

    srt_path.write_text(
        "\n".join(srt_blocks),
        encoding="utf-8",
    )

    return {
        "language": info.language,
        "language_probability": info.language_probability,
        "segments": len(segments),
        "transcript_path": str(txt_path),
        "srt_path": str(srt_path),
        "segments_data": [
            {
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip(),
            }
            for segment in segments
        ],
    }
    