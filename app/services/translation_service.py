"""
Segment-level translation using local Ollama, reusing the same model and
prompt approach already proven out in src/translate.py - but calling
Ollama's local REST API instead of shelling out to `ollama run`.

The CLI always renders a live cursor-animated spinner (ANSI escape codes)
even when stdout is redirected to a non-TTY, so subprocess capture picks up
literal control-sequence garbage mixed into the translated text (confirmed
by testing: e.g. "...liye[4D[K liye..."). The REST API returns plain JSON
with no such contamination. Uses stdlib urllib, so no new dependency.

Operates on segment dicts (the shape transcription_service.transcribe_video
returns) instead of SRT files, so it can be called directly from a pipeline.
"""

import json
import urllib.request
from typing import Optional


DEFAULT_MODEL = "qwen2.5:3b"
OLLAMA_API_URL = "http://localhost:11434/api/generate"

# Model name -> UI label. "qwen2.5:3b" is fast enough to keep the draft step
# near-instant; "qwen2.5:7b" makes fewer dropped/invented-content mistakes
# (see translate_text's prompt) at the cost of running partly on CPU on a
# 4GB-VRAM GPU, so it's noticeably slower per segment - acceptable for a
# batch job, offered as an opt-in rather than the default.
TRANSLATION_MODELS = {
    "qwen2.5:3b": "Fast",
    "qwen2.5:7b": "Higher quality (slower)",
}

# Rough spoken pacing used to give the model a concrete length target instead
# of the vague "keep it concise" - about 150-160 words/minute, a typical
# dubbing/narration rate.
WORDS_PER_SECOND = 2.5

LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "kn": "Kannada",
    "ru": "Russian",
    "zh": "Mandarin Chinese",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "bn": "Bengali",
}

DEFAULT_TONE = "neutral"

# Tone -> extra instruction line appended to the translation prompt. Changes
# word choice/register only - the brevity/no-invented-content/single-script
# rules below always apply regardless of tone.
TONE_INSTRUCTIONS = {
    "neutral": "",
    "formal": "- Use formal, polite language suitable for professional narration.",
    "casual": "- Use casual, conversational language, as if talking to a friend.",
    "enthusiastic": "- Use energetic, enthusiastic phrasing that conveys excitement.",
}


def translate_text(
    text: str,
    target_language: str,
    model: str = DEFAULT_MODEL,
    tone: str = DEFAULT_TONE,
    previous_context: Optional[tuple[str, str]] = None,
    target_word_budget: Optional[int] = None,
) -> str:

    tone_instruction = TONE_INSTRUCTIONS.get(tone, "")

    # A small model resolves "be exact" and "be concise" by dropping content
    # when both are vague - giving it a concrete word count (derived from
    # the segment's actual on-screen duration) instead of "concise" lets it
    # trim padding/filler without treating that as license to drop meaning.
    length_instruction = (
        f"- Aim for roughly {target_word_budget} words if you can without "
        f"dropping any meaning - but preserving every detail always comes "
        f"first, even if that means going over."
        if target_word_budget
        else "- Keep it reasonably concise for spoken dubbing, but never at the cost of dropping meaning."
    )

    context_block = ""
    if previous_context:
        previous_original, previous_translated = previous_context
        context_block = f"""
For continuity only (this is just context for pronouns/terminology - do not
translate it again): the previous line was "{previous_original}", already
translated as "{previous_translated}".
"""

    prompt = f"""
You are a professional subtitle translator.

Translate the following subtitle into {target_language}.

Rules:
- Fidelity comes first: every clause and detail in the source text must
  appear in the translation. Do not summarize, drop, or invent information.
- Use {target_language} only - do not mix in English or any other
  language/script.
- Make the translation natural for native speakers.
{length_instruction}
{tone_instruction}
- Do not add explanations.
- Do not add quotation marks.
- Return ONLY the translated subtitle.
- Do not include the original text.
{context_block}
Subtitle:
{text}
"""

    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        # Default sampling temperature (~0.8) let this small model drift into
        # mixing in English/Chinese fragments on longer sentences (confirmed
        # by repeated testing). Lower temperature made output consistently
        # clean across repeated runs of the same sentence.
        "options": {"temperature": 0.2},
    }).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach Ollama at {OLLAMA_API_URL}: {exc}") from exc

    return body["response"].strip()


def unload_model(model: str = DEFAULT_MODEL) -> None:
    """Tell Ollama to release this model's GPU memory immediately instead
    of waiting out its default ~5min keep-alive. Called once after a whole
    translate_segments() batch (not per-segment, which would force a
    reload before every single call and add latency) - this GPU only has
    4GB VRAM, and Whisper + a lingering Ollama model together came within
    36MB of OOM (confirmed via nvidia-smi), so freeing this promptly
    matters for the next transcription."""

    payload = json.dumps({"model": model, "prompt": "", "keep_alive": 0}).encode("utf-8")
    request = urllib.request.Request(
        OLLAMA_API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(request, timeout=30):
            pass
    except urllib.error.URLError:
        pass  # best-effort - not worth failing the pipeline over


def translate_segments(
    segments_data: list[dict],
    target_language: str,
    model: str = DEFAULT_MODEL,
    tone: str = DEFAULT_TONE,
) -> list[str]:
    """
    Translate each segment's "text" field, preserving order/index alignment
    with segments_data so the result can be zipped straight back with
    start/end timestamps. Each call gets the previous segment's
    original+translated text as continuity context (pronouns/terminology)
    and a word-count budget derived from that segment's own on-screen
    duration (start/end, already present on segments_data).
    """

    translations = []
    previous_context = None

    for segment in segments_data:
        duration = segment.get("end", 0) - segment.get("start", 0)
        target_word_budget = max(3, round(duration * WORDS_PER_SECOND)) if duration > 0 else None

        translated = translate_text(
            segment["text"],
            target_language,
            model=model,
            tone=tone,
            previous_context=previous_context,
            target_word_budget=target_word_budget,
        )
        translations.append(translated)
        previous_context = (segment["text"], translated)

    unload_model(model)

    return translations


def looks_mismatched(source_text: str, translated_text: str) -> bool:
    """Rough word-count heuristic flagging segments worth a human's second
    look. Languages differ enough in words-per-meaning that this can't be
    precise, so the band is deliberately wide - it's meant to catch likely
    dropped/invented content, not ordinary phrasing differences between
    languages."""

    source_words = len(source_text.split())
    translated_words = len(translated_text.split())

    if source_words == 0:
        return False

    ratio = translated_words / source_words
    return ratio < 0.4 or ratio > 2.2
