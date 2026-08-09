import json
import subprocess
from pathlib import Path


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

TRANSCRIPT_DIR = BASE_DIR / "transcripts"
TRANSLATION_DIR = BASE_DIR / "translations"

TRANSLATION_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------
# Settings
# ---------------------------------------------------------

MODEL = "qwen2.5:3b"

LANGUAGES = {
    "hi": "Hindi",
    "kn": "Kannada",
    "ru": "Russian",
    "zh": "Mandarin Chinese",
}


# ---------------------------------------------------------
# Find SRT
# ---------------------------------------------------------

srt_files = list(TRANSCRIPT_DIR.glob("*.srt"))

if not srt_files:
    print("ERROR: No SRT file found.")
    raise SystemExit(1)

srt_file = srt_files[0]

print()
print("=" * 60)
print("MULTILINGUAL TRANSLATOR")
print("=" * 60)
print()
print(f"Input SRT : {srt_file.name}")
print(f"Model     : {MODEL}")
print()


# ---------------------------------------------------------
# Parse SRT
# ---------------------------------------------------------

def parse_srt(path):
    content = path.read_text(encoding="utf-8").strip()

    blocks = content.split("\n\n")

    subtitles = []

    for block in blocks:
        lines = block.splitlines()

        if len(lines) < 3:
            continue

        number = lines[0]
        timestamp = lines[1]
        text = " ".join(lines[2:]).strip()

        subtitles.append({
            "number": number,
            "timestamp": timestamp,
            "text": text,
        })

    return subtitles


subtitles = parse_srt(srt_file)

print(f"Subtitles found: {len(subtitles)}")
print()


# ---------------------------------------------------------
# Ollama translation
# ---------------------------------------------------------

def translate_text(text, target_language):

    prompt = f"""
You are a professional subtitle translator.

Translate the following subtitle into {target_language}.

Rules:
- Preserve the exact meaning.
- Make the translation natural for native speakers.
- Keep it concise because this is a video subtitle.
- Do not add explanations.
- Do not add quotation marks.
- Return ONLY the translated subtitle.
- Do not include the original text.

Subtitle:
{text}
"""

    result = subprocess.run(
        [
            "ollama",
            "run",
            MODEL,
            prompt,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr)

    return result.stdout.strip()


# ---------------------------------------------------------
# Translate each language
# ---------------------------------------------------------

for language_code, language_name in LANGUAGES.items():

    print("=" * 60)
    print(f"TRANSLATING → {language_name}")
    print("=" * 60)
    print()

    output_file = (
        TRANSLATION_DIR
        / f"{srt_file.stem}_{language_code}.srt"
    )

    with open(output_file, "w", encoding="utf-8") as output:

        for subtitle in subtitles:

            print(
                f"[{subtitle['number']}/{len(subtitles)}] "
                f"{subtitle['text']}"
            )

            translated = translate_text(
                subtitle["text"],
                language_name,
            )

            output.write(
                f"{subtitle['number']}\n"
            )

            output.write(
                f"{subtitle['timestamp']}\n"
            )

            output.write(
                f"{translated}\n\n"
            )

            print(f" → {translated}")
            print()

    print(f"Saved: {output_file}")
    print()


print("=" * 60)
print("TRANSLATION COMPLETE")
print("=" * 60)
print()