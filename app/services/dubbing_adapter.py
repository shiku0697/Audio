"""
Natural dubbing adaptation (Phase 7 of the translation quality plan):
turns an already-accepted, faithful translation into text paced for spoken
dubbing - natural word order, spoken rhythm, and a length that fits the
segment's time slot - without touching what the line actually means.

This is deliberately its own stage, not folded into translation itself:

    A. Accurate translation  (translation_service.py, phases 3-6)
        -> accepted once it passes the retry/QA ladder
    B. Dubbing adaptation    (this module)
        -> only reshapes an already-accepted line for spoken delivery

Before this existed, the LLM translation path baked a word-count target
into the *translation* prompt itself (see translate_text's length_
instruction) - asking the model to be accurate and concise in the same
breath, which is exactly the trade-off the phase this implements forbids.
The NMT path had no dubbing-length awareness at all. Both keep working
unchanged; this is an optional stage layered after either one, never a
replacement for the fidelity work already done to reach `translation`.

Faithfulness always outranks fitting the time budget - if a line can't be
shortened without dropping meaning, the longer, faithful line is kept and
timing_service's speed adjustment downstream (audio-level, already
unrelated to text length) does the rest, exactly as it does for every line
today.
"""

import json
import re
from typing import Optional

from app.services.translation_service import (
    DEFAULT_MODEL,
    DEFAULT_TONE,
    TONE_INSTRUCTIONS,
    WORDS_PER_SECOND,
    TranslationContext,
    _call_ollama,
    _has_foreign_script_word,
    _language_profile_block,
    _protected_terms_block,
)


# Digit runs, optionally punctuated (dates, decimals, thousands separators,
# times) - used only to verify a dubbing pass didn't drop or alter a
# number, not to parse or compare numeric *values*, so "4.2" and "4,2" are
# both just tokens to check for verbatim survival.
_NUMBER_RE = re.compile(r"\d[\d,.:]*\d|\d")


def _numbers_in(text: str) -> set[str]:
    return set(_NUMBER_RE.findall(text))


def _dubbing_adaptation_is_safe(
    translation: str,
    dubbed_text: str,
    target_language_code: Optional[str] = None,
    protected_terms: Optional[list[str]] = None,
    term_renderings: Optional[dict[str, str]] = None,
) -> bool:
    """Cheap, language-agnostic checks that a dubbing pass didn't cross one
    of the lines this stage is explicitly forbidden from crossing - no LLM
    call, so this runs on every line regardless of budget.

    This is a safety net on the one new transformation this stage
    performs, not a replacement for looks_mismatched/assess_translation_
    quality - those already ran against `translation` before dubbing
    adaptation ever saw it.

    Deliberately does NOT check for a dropped/added negation the way
    looks_mismatched does: that heuristic is English-cue-based (see
    translation_service._has_negation), and both texts compared here are
    already in the target language, not English. Negation is instead
    covered by an explicit instruction in the adaptation prompt itself."""

    translation_words = len(translation.split())
    dubbed_words = len(dubbed_text.split())

    if translation_words > 0:
        ratio = dubbed_words / translation_words
        # Wider tolerance than looks_mismatched's 0.4-2.2: dubbing
        # adaptation is *expected* to shorten a line for pacing, not just
        # tolerate accidental drift, so a moderate compression is the
        # normal case, not a red flag. What this catches is a pass that
        # gutted the line or padded it out, not ordinary paraphrasing.
        if ratio < 0.5 or ratio > 1.6:
            return False

    if target_language_code and _has_foreign_script_word(dubbed_text, target_language_code):
        return False

    if _numbers_in(translation) - _numbers_in(dubbed_text):
        return False

    if protected_terms:
        renderings = term_renderings or {}
        for term in protected_terms:
            # Whichever form the name actually took in the accepted
            # translation (its rendering, or the original spelling if it
            # has none) is what must survive - checking the untranslated
            # `term` alone would miss a transliterated name entirely.
            expected = renderings.get(term) or term
            if expected in translation and expected not in dubbed_text:
                return False

    return True


def _parse_dubbed_text_response(raw_response: str, translation: str) -> str:
    """Parse adapt_for_dubbing's {"dubbed_text": "..."} JSON, tolerating a
    markdown code fence or surrounding commentary the same way
    translation_service's refinement/QA parsers do.

    Falls back to the accepted translation, unmodified, when a JSON object
    was found but didn't parse - what's left in that case is JSON syntax,
    not a subtitle, and using it as the dub would leak braces and quotes
    into spoken text (the exact bug fixed in translation_service's
    refinement parser - see its docstring). When no JSON object was found
    at all, the model most likely just answered in plain text, which is
    still a plausible adapted line, so that raw text is used instead of
    discarding a real answer over a formatting slip."""

    text = raw_response.strip()

    if text.startswith("```"):
        text = text.strip("`")
        if text[:4].lower() == "json":
            text = text[4:]
        text = text.strip()

    match = re.search(r"\{.*\}", text, re.DOTALL)

    if match:
        try:
            data = json.loads(match.group(0))
        except (json.JSONDecodeError, TypeError):
            return translation

        dubbed_text = str(data.get("dubbed_text") or "").strip()
        return dubbed_text or translation

    fallback = text.strip().strip('"')
    return fallback or translation


def adapt_for_dubbing(
    source_text: str,
    translation: str,
    target_language: str,
    duration: Optional[float],
    model: str = DEFAULT_MODEL,
    target_language_code: Optional[str] = None,
    context: Optional[TranslationContext] = None,
    protected_terms: Optional[list[str]] = None,
    term_renderings: Optional[dict[str, str]] = None,
    tone: str = DEFAULT_TONE,
) -> dict:
    """Reshape an already-accepted translation for natural spoken dubbing
    within its segment's time slot.

    `translation` must already be the accepted, faithful result of the
    translation/QA/retry pipeline (translation_service.py) - this function
    never re-judges or re-translates it, only rephrases it for delivery.

    Returns:
        {"translation", "dubbed_text", "source_duration",
         "target_word_count", "estimated_duration"}

    `dubbed_text` falls back to `translation` unchanged whenever: Ollama is
    unreachable (raises RuntimeError, same best-effort contract as every
    other LLM call in this project), the response can't be parsed into
    anything usable, or the cheap safety checks in
    _dubbing_adaptation_is_safe reject the result (dropped/added a number,
    dropped a protected name, or over/under-compressed far more than
    normal pacing would explain). A faithful line that can't be safely
    shortened stays at its faithful length - "if the target duration is
    too short, prioritize semantic fidelity first", per the phase this
    implements."""

    target_word_count = (
        max(3, round(duration * WORDS_PER_SECOND)) if duration and duration > 0 else None
    )

    length_instruction = (
        f"Aim for roughly {target_word_count} words - that's what fits the "
        f"available {duration:.1f}s of screen time at a natural spoken pace."
        if target_word_count
        else "Keep it a natural length for spoken narration."
    )

    tone_instruction = TONE_INSTRUCTIONS.get(tone, "")
    language_profile_block = _language_profile_block(target_language_code)
    video_context_block = context.video_context_block() if context else ""
    context_block = context.context_block() if context else ""
    protected_block = _protected_terms_block(protected_terms, term_renderings, target_language)

    prompt = f"""
You are adapting an already-correct {target_language} subtitle translation
for spoken dubbing - you are NOT translating it again, and the meaning is
already settled.
{video_context_block}
The line below has already been accepted as an accurate translation. Your
only job is to rephrase it so it sounds natural when spoken aloud, using
natural {target_language} word order and rhythm, and to fit it to the
available time.

{length_instruction}

FIDELITY RULES - these always come first, even if the line ends up longer
than the target:
- Never remove information that changes the meaning.
- Never invent information that is not already in the translation.
- Never change a name, number, date, or factual claim.
- Never change whether the sentence is negated (do not add or drop a
  "not" or equivalent).
- If you cannot shorten the line without breaking one of the rules above,
  return it closer to its original length instead - fidelity matters more
  than fitting the time budget.
{tone_instruction}
{language_profile_block}
{protected_block}{context_block}
Source line: "{source_text}"
Accepted translation to adapt: "{translation}"

Respond with ONLY a JSON object, no other text before or after it, in
exactly this form:
{{"dubbed_text": "<the adapted line for spoken dubbing>"}}
"""

    raw_response = _call_ollama(prompt, model, temperature=0.2)
    dubbed_text = _parse_dubbed_text_response(raw_response, translation)

    if not _dubbing_adaptation_is_safe(
        translation, dubbed_text, target_language_code, protected_terms, term_renderings,
    ):
        dubbed_text = translation

    word_count = len(dubbed_text.split()) if dubbed_text else 0
    estimated_duration = round(word_count / WORDS_PER_SECOND, 2) if word_count else 0.0

    return {
        "translation": translation,
        "dubbed_text": dubbed_text,
        "source_duration": duration,
        "target_word_count": target_word_count,
        "estimated_duration": estimated_duration,
    }
