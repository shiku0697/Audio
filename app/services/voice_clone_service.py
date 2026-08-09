"""
Optional voice-cloning TTS path: matches the dubbed voice to the original
speaker instead of using a fixed Piper preset, via XTTS v2 (coqui-tts).

Reuses the vocals track source_separation_service already isolates (and
otherwise discards) as the speaker reference clip - no separate upload/
extraction step needed. Reuses the torch already installed as a demucs
dependency (CPU-only build - this pipeline's GPU is fully committed to
Whisper/Piper/Ollama, so XTTS runs on CPU too, same as demucs does today).

tts_service.get_wav_duration_seconds() is reused for this engine's output
too - it just reads a wav header, so it's engine-agnostic.
"""

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

# XTTS v2's model card requires agreeing to its (non-commercial) license
# before the first load; this env var is the documented non-interactive
# opt-in, since this pipeline never has a TTY to answer a y/n prompt.
os.environ.setdefault("COQUI_TOS_AGREED", "1")

# coqui-tts defaults its ~1.8GB model cache to %LOCALAPPDATA% (C: on this
# machine, which runs low on free space) - TTS_HOME redirects it next to
# the rest of this project's data on D: instead.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
os.environ.setdefault("TTS_HOME", str(PROJECT_ROOT / "data" / "tts_cache"))

# torchcodec (a coqui-tts dependency, used for audio I/O) dynamically loads
# FFmpeg's *shared* libraries (avformat/avcodec/... DLLs) at import time, and
# only supports FFmpeg versions 4-8. The system ffmpeg on PATH (relied on
# everywhere else in this app, including the rubberband filter) is a newer
# static build with no DLLs to load, so a matching shared build is vendored
# here instead - add_dll_directory (not PATH) so it's only visible to
# ctypes/LoadLibrary lookups like torchcodec's, never to subprocess ffmpeg
# calls elsewhere in the app, which must keep resolving to the system build.
_FFMPEG_SHARED_BIN = PROJECT_ROOT / "vendor" / "ffmpeg_shared" / "bin"

if sys.platform == "win32" and _FFMPEG_SHARED_BIN.is_dir():
    os.add_dll_directory(str(_FFMPEG_SHARED_BIN))

from TTS.api import TTS


XTTS_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
XTTS_SAMPLE_RATE = 24000

# app language code -> XTTS's own language code. Only languages XTTS actually
# supports AND that already have a Piper preset voice (VOICE_NAMES in
# tts_service.py) are listed here - "bn" has a Piper voice but XTTS doesn't
# support Bengali, so clone mode simply isn't offered for it.
XTTS_LANGUAGE_CODES = {
    "en": "en",
    "hi": "hi",
    "ru": "ru",
    "es": "es",
    "fr": "fr",
    "de": "de",
}

VOICE_CLONE_SUPPORTED_LANGUAGES = list(XTTS_LANGUAGE_CODES)

_model: Optional[TTS] = None


def get_xtts_model() -> TTS:
    global _model

    if _model is None:
        print("Loading XTTS v2 voice-cloning model (first run downloads ~1.8GB)...")
        _model = TTS(XTTS_MODEL_NAME, progress_bar=False).to("cpu")

    return _model


def prepare_reference_clip(vocals_wav: Path, out_path: Path, max_duration: float = 20.0) -> Path:
    """Trim the demucs-isolated vocals track down to a representative clean
    clip for XTTS's speaker reference - XTTS only needs a few seconds, and a
    shorter clip keeps every clone-mode synth call faster."""

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    result = subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(vocals_wav),
            "-t", f"{max_duration:.6f}",
            str(out_path),
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed preparing voice reference clip: {result.stderr}")

    return out_path


def synthesize_clone_to_wav(text: str, reference_wav: Path, language_code: str, out_path: Path) -> Path:
    """Synthesize text in the original speaker's cloned voice. Returns
    out_path, matching tts_service.synthesize_to_wav's shape so
    dubbing_pipeline can call either engine behind the same interface."""

    xtts_language = XTTS_LANGUAGE_CODES.get(language_code)

    if xtts_language is None:
        raise ValueError(
            f"Voice cloning isn't supported for language '{language_code}'. "
            f"Available: {list(XTTS_LANGUAGE_CODES)}"
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = get_xtts_model()
    model.tts_to_file(
        text=text,
        speaker_wav=str(reference_wav),
        language=xtts_language,
        file_path=str(out_path),
    )

    return out_path
