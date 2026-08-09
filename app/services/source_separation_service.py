"""
Vocal/background separation via Demucs (local, runs once per job and is
cached in work_dir - it's the slowest step in the pipeline).

Used so the dubbed track can keep the original background music/ambience
intact instead of replacing the entire audio with silence + translated
voice: isolate vocals (discarded) and background (kept as a bed under the
translated voice).
"""

import subprocess
import sys
from pathlib import Path

DEFAULT_MODEL = "htdemucs"


def separate_vocals_and_background(audio_path: Path, output_dir: Path, model: str = DEFAULT_MODEL) -> dict:
    audio_path = Path(audio_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Separating vocals/background (demucs model={model})... this is the slowest step, please wait.")

    result = subprocess.run(
        [
            sys.executable, "-m", "demucs.separate",
            "--two-stems=vocals",
            "-n", model,
            "-o", str(output_dir),
            str(audio_path),
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(f"demucs separation failed: {result.stderr}")

    stem_dir = output_dir / model / audio_path.stem
    vocals = stem_dir / "vocals.wav"
    background = stem_dir / "no_vocals.wav"

    if not vocals.exists() or not background.exists():
        raise RuntimeError(f"demucs did not produce expected output in {stem_dir}")

    return {"vocals": vocals, "background": background}
