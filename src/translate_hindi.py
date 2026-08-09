import subprocess
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "transcripts" / "Video 1.txt"
OUTPUT_FILE = BASE_DIR / "translations" / "Video 1_hindi.txt"

MODEL = "qwen2.5:3b"


text = INPUT_FILE.read_text(encoding="utf-8").strip()


prompt = f"""
You are a professional Hindi translator and dubbing script writer.

Translate the following English video script into natural, fluent,
spoken Hindi.

IMPORTANT RULES:

1. Output ONLY Hindi.
2. Do not output English.
3. Do not output Chinese, Kannada, Tamil, Russian, or any other language.
4. Do not explain your translation.
5. Do not add information.
6. Preserve the original meaning.
7. Make it sound natural when spoken by a Hindi voice actor.
8. Keep the same number of sentences.
9. Keep names such as Team Water unchanged when appropriate.
10. Translate "subscribe" naturally for a Hindi audience.

English script:

{text}

Return ONLY the Hindi translation.
"""


print("Translating English → Hindi...")
print()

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
    print("Ollama error:")
    print(result.stderr)
    raise SystemExit(1)


hindi = result.stdout.strip()

OUTPUT_FILE.parent.mkdir(exist_ok=True)

OUTPUT_FILE.write_text(
    hindi,
    encoding="utf-8"
)

print("=" * 60)
print("HINDI TRANSLATION")
print("=" * 60)
print()
print(hindi)
print()
print("=" * 60)
print(f"Saved to: {OUTPUT_FILE}")