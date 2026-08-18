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
import os
import re
import urllib.request
from typing import Optional

from app.services import dialogue_service, nmt_service, translation_context
from app.services.translation_context import TranslationContext


# Local-first, multi-machine setup: Ollama's address and default model must
# be overridable per machine without editing code. OLLAMA_BASE_URL is the
# primary name; LLM_HOST is accepted as an alias since that's the name used
# elsewhere for "where the local LLM lives". Neither set falls back to the
# same localhost default this always used.
def _first_env(*names: str, default: str) -> str:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


OLLAMA_BASE_URL = _first_env("OLLAMA_BASE_URL", "LLM_HOST", default="http://localhost:11434").rstrip("/")
OLLAMA_API_URL = f"{OLLAMA_BASE_URL}/api/generate"
# Generous default - a 7B model's first response after a cold load can take
# a while on a 4GB card. Configurable because that headroom need isn't the
# same on every machine this runs on.
OLLAMA_TIMEOUT_SECONDS = int(os.environ.get("OLLAMA_TIMEOUT_SECONDS", "120"))

DEFAULT_MODEL = os.environ.get("TRANSLATION_MODEL", "qwen2.5:7b")

# The optional "stronger model" for the Phase 6 retry ladder's last-resort
# attempt, tried only when both the first translation and the refinement/
# retry that followed it still fail QA. Unset by default: this app ships
# qwen2.5:7b as its strongest configured model, so there is nothing
# "stronger" to escalate to unless the user has pulled a bigger model
# themselves and points this at it. Attempt 3 is simply skipped when this
# isn't set - "alternate translation strategy if configured", per the
# phase - so a job with only the default model keeps working exactly as it
# did before this existed.
ESCALATION_MODEL = os.environ.get("TRANSLATION_ESCALATION_MODEL") or None

# Model name -> UI label. "qwen2.5:3b" is fast enough to keep the draft step
# near-instant, but on short/low-context lines it noticeably more often
# invents words or slips in a stray character from another script. Confirmed
# in practice that "qwen2.5:7b" makes far fewer of those mistakes, so it's
# the default even though it's slower per segment (partly CPU on a 4GB-VRAM
# GPU) - correctness matters more than draft speed here. "qwen2.5:3b"
# remains available as an explicit opt-in for when speed matters more.
TRANSLATION_MODELS = {
    "qwen2.5:3b": "Fast",
    "qwen2.5:7b": "Higher quality (recommended)",
}

# Which engine actually does the translating.
#
# "nmt" is a purpose-built translation model (see nmt_service.py) and is the
# default: measured side by side against qwen2.5:7b on a real 10-line Hindi
# job, it produced the better line 8 times, the same line once, and was
# wrong alongside the LLM once. It also fixed the two worst failures - a
# whole line that had come back meaning "why are spoons smaller and
# smaller?", and words the LLM invented outright on short lines.
#
# "llm" is the original Ollama path, kept because it takes instructions the
# MT engine can't (tone presets, a word-count target for dub timing) and
# because it covers a language the MT engine doesn't.
TRANSLATION_ENGINES = {
    "nmt": "Neural MT - most accurate",
    "llm": "Local LLM - follows tone/length hints",
}
DEFAULT_ENGINE = "nmt"

# Rough spoken pacing used to give the model a concrete length target instead
# of the vague "keep it concise" - about 150-160 words/minute, a typical
# dubbing/narration rate.
WORDS_PER_SECOND = 2.5


# ============================================================
# FILLER WORDS
#
# Whisper faithfully transcribes hesitations, and they translate badly:
# there is no meaning to carry across, so a translator either invents
# something or transliterates the sound. "Oh, gosh." has come back as
# "Ох, гosh." with Latin letters fused into Cyrillic. Removing them before
# translating means less invented text, and a dub without "um" in it -
# which is usually what a dubbed video should sound like anyway.
#
# Kept deliberately narrow: only sounds that carry no meaning. Words like
# "well" or "so" are real words in most sentences, so they are not here.
# ============================================================

# Pure hesitation sounds. Every entry is a noise rather than a word, so
# removing one can't change what a sentence means. Words that merely often
# act as filler - "like", "actually", "okay", "oh", "yeah" - are
# deliberately absent: "I like it", "are you okay", and "oh no" all need
# them, and silently rewriting a real sentence is worse than leaving a
# hesitation in.
FILLER_WORDS = {
    "um", "umm", "uh", "uhh", "uhm", "er", "err", "erm",
    "hmm", "hm", "hmmm", "mmm", "mm", "mhm", "uh-huh", "mm-hmm",
}

# Discourse padding with no propositional content. Multi-word, so they're
# matched first and can't be left half-removed.
FILLER_PHRASES = [
    "you know", "i mean", "sort of", "kind of",
]

# The same, in Devanagari, for Hindi source audio. "मतलब"/"यानी" are the
# Hindi equivalents of "I mean"; the rest are hesitation sounds. Words that
# only sometimes act as filler ("अच्छा", "अरे", "हाँ") are left out for the
# same reason "like" and "okay" are left out of the English set.
FILLER_WORDS_HI = {
    "उम", "उह", "अं", "एं", "आं", "हम्म", "हम्",
}

FILLER_PHRASES_HI = [
    "मतलब", "यानी", "क्या कहते हैं",
]

# A filler plus whatever punctuation and space it was sitting behind, so
# removing "uh," from "And uh, the cherry" doesn't strand its comma.
def _filler_patterns(words: set[str], phrases: list[str]) -> tuple:
    # Longest first so a phrase isn't left half-matched by a shorter one.
    ordered_words = sorted(map(re.escape, words), key=len, reverse=True)
    ordered_phrases = sorted(map(re.escape, phrases), key=len, reverse=True)
    # \b is defined by ASCII word characters, so it doesn't fire between
    # Devanagari and a space. Spaces and line edges are matched explicitly
    # instead, which works for both scripts.
    edge = r"(?:(?<=\s)|(?<=^))"
    return (
        re.compile(rf"{edge}(?:{'|'.join(ordered_words)})(?=\s|$|[,.!?;])[,;]?\s*", re.IGNORECASE),
        re.compile(rf"{edge}(?:{'|'.join(ordered_phrases)})(?=\s|$|[,.!?;])[,;]?\s*", re.IGNORECASE),
    )


_FILLER_WORD_RE, _FILLER_PHRASE_RE = _filler_patterns(FILLER_WORDS, FILLER_PHRASES)
_FILLER_WORD_RE_HI, _FILLER_PHRASE_RE_HI = _filler_patterns(FILLER_WORDS_HI, FILLER_PHRASES_HI)


def strip_filler_words(text: str, language_code: str = "en") -> str:
    """Remove hesitations and discourse padding from a transcript line, in
    whichever language it was spoken.

    Returns the line unchanged when stripping would empty it. A segment
    still needs something to say - its time slot exists either way, and a
    line that is nothing but "Um." is better dubbed as-is than handed to
    the timing code as silence."""

    if not text or not text.strip():
        return text

    if language_code == "hi":
        word_re, phrase_re = _FILLER_WORD_RE_HI, _FILLER_PHRASE_RE_HI
    elif language_code == "en":
        word_re, phrase_re = _FILLER_WORD_RE, _FILLER_PHRASE_RE
    else:
        # No filler list for this language; leaving the line alone beats
        # applying another language's rules to it.
        return text

    # Padded so a filler at the very start still sits behind a space, which
    # is what the patterns look for.
    cleaned = phrase_re.sub("", f" {text}")
    cleaned = word_re.sub("", cleaned)

    # Tidy what the removals left behind: doubled spaces, a comma now
    # opening the line or butting against other punctuation.
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"^\s*[,;]\s*", "", cleaned)
    cleaned = re.sub(r"\s+([,.!?।])", r"\1", cleaned)
    cleaned = re.sub(r",\s*(?=[.!?।])", "", cleaned)
    cleaned = cleaned.strip().strip(",").strip()

    # Nothing but punctuation left means the line was entirely filler.
    if not _HAS_LETTER.search(cleaned):
        return text

    return cleaned[0].upper() + cleaned[1:]

# Kannada was listed here but Piper publishes no Kannada voice at all, so
# it could never be dubbed - /options filtered it out of the UI anyway,
# leaving it an unreachable entry. Removed rather than left dangling; add
# it back if a TTS engine that covers Kannada is ever wired in.
LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "ru": "Russian",
    "zh": "Mandarin Chinese",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "bn": "Bengali",
}

# Languages captions can be written in but the app cannot speak, because no
# Piper voice ships for them. A subtitle track needs no voice, and the MT
# engine handles these as well as any other - so limiting the caption
# picker to the eight dubbing languages was leaving most of the engine's
# range unused. Anything listed here must have an entry in
# nmt_service.NLLB_LANGUAGE_CODES.
CAPTION_ONLY_LANGUAGES = {
    "ar": "Arabic",
    "pt": "Portuguese",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "tr": "Turkish",
    "id": "Indonesian",
    "vi": "Vietnamese",
    "nl": "Dutch",
    "pl": "Polish",
    "uk": "Ukrainian",
    "ta": "Tamil",
    "te": "Telugu",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "ur": "Urdu",
    "ml": "Malayalam",
}

# Every language a caption track can be produced in, dubbing languages
# first so the one being spoken is the obvious first choice.
CAPTION_LANGUAGES = {**LANGUAGES, **CAPTION_ONLY_LANGUAGES}


def language_name(code: str) -> str:
    return CAPTION_LANGUAGES.get(code, code)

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

# Target language code -> extra register/style guidance appended to a
# prompt alongside the tone instruction above. Tone is a per-job choice
# ("formal" vs "casual"); this is a per-language one - not every language
# reaches for the same register, loanword habits, or written-vs-spoken
# split by default, and prompting them all identically produces textbook-
# stiff output in languages where that's not how people actually talk.
#
# Deliberately limited to the languages this project has explicit guidance
# for (paraphrased from real, specific direction, not invented from
# scratch) - a language with no entry here simply gets no extra
# instruction, the same neutral behaviour every language had before this
# existed, rather than a guessed-at generalisation. That's the point of
# keeping this a plain dict: a new language is a new entry, never a code
# change, and an entry that turns out wrong is fixed by editing a string,
# not by touching translate_text/refine_translation/assess_translation_
# quality/adapt_for_dubbing, which all just look it up the same way.
LANGUAGE_PROFILES: dict[str, str] = {
    "hi": (
        "- Use natural spoken Hindi, the way people actually talk - not "
        "textbook or overly formal Hindi.\n"
        "- Common English technical or modern terms (e.g. \"subscribe\", "
        "\"phone\", \"internet\") may stay in English/Hinglish where "
        "that's how a Hindi speaker would actually say them, rather than "
        "forcing a rare Sanskrit-derived word nobody uses in conversation.\n"
        "- Avoid heavily Sanskritized (\"shuddh\") vocabulary unless the "
        "source itself is formal or ceremonial."
    ),
    "kn": (
        "- Use natural conversational Kannada, not textbook or formal "
        "written Kannada.\n"
        "- Avoid stiff, overly formal constructions unless the source "
        "itself calls for a formal register."
    ),
    "ta": (
        "- Use natural spoken Tamil, not formal literary Tamil "
        "(\"centamil\"), unless the source itself is formal.\n"
        "- Common technical English terms may stay in English where "
        "that's how a Tamil speaker would actually say them."
    ),
    "te": (
        "- Use natural conversational Telugu, not textbook or formal "
        "written Telugu.\n"
        "- Avoid stiff, overly formal constructions unless the source "
        "itself calls for a formal register."
    ),
}


def _language_profile_block(target_language_code: Optional[str]) -> str:
    """The extra register/style instruction for this target language, or
    an empty block for any language without one - see LANGUAGE_PROFILES."""

    if not target_language_code:
        return ""

    instruction = LANGUAGE_PROFILES.get(target_language_code)
    return f"\n{instruction}\n" if instruction else ""


# A word ending a sentence, so the next word being capitalised says nothing
# about whether it's a name.
_SENTENCE_END = re.compile(r"[.!?:;]['\"]?$")

# Capitals that can't be explained by sentence position: an internal capital
# or digit (iPhone, MrBeast, GTA5) marks a name wherever it appears.
_INTERNAL_CAPS = re.compile(r"^[A-Za-z][A-Za-z0-9'’-]*[A-Z0-9]")

_NOT_A_NAME = {"I", "I'm", "I've", "I'll", "I'd"}


# A line that does not end in sentence-ending punctuation is a fragment:
# Whisper cuts on pauses, so one sentence regularly arrives as two or three
# segments. Trailing quotes/brackets are allowed after the punctuation.
_ENDS_SENTENCE = re.compile(r"[.!?…।]['\"”’\)\]]*\s*$")


def group_sentence_spans(
    texts: list[str],
    max_segments: int = 4,
    max_characters: int = 240,
) -> list[list[int]]:
    """Consecutive segment indices that together make one sentence.

    Whisper splits on pauses rather than on sentence boundaries, so a single
    sentence routinely arrives as several segments - and a translator handed
    "Every single time one of you subscribes," with no idea what follows
    produces something that isn't a sentence in the target language either
    (observed on a real job: it came back meaning roughly "each time to you
    someone in comparison to being subscribed"). Translating the whole
    sentence and dividing the result back across its segments gives the
    model the clause it needs.

    A group is closed as soon as a segment ends a sentence, and capped by
    length so a stretch of unpunctuated speech can't swallow the whole
    transcript into one unit."""

    spans: list[list[int]] = []
    current: list[int] = []
    length = 0

    for index, text in enumerate(texts):
        current.append(index)
        length += len(text)

        ends_sentence = bool(_ENDS_SENTENCE.search(text.strip()))

        if ends_sentence or len(current) >= max_segments or length >= max_characters:
            spans.append(current)
            current = []
            length = 0

    if current:
        spans.append(current)

    return spans


# Han characters (Mandarin, and the Han portion of Japanese) - the scripts
# this app supports that are written without spaces between words.
_WRITTEN_WITHOUT_SPACES = re.compile(r"[㐀-䶿一-鿿]")


def split_translation(translated: str, weights: list[float]) -> Optional[list[str]]:
    """Divide one translated sentence back across the segments it came from,
    in proportion to how much of the source each of them held.

    Returns None when the translation is too short to divide - a segment
    with no words at all would be worse than an awkward per-fragment
    translation, and the caller falls back to those.

    Word boundaries are used where the target language has them; scripts
    written without spaces (Chinese) fall back to characters, which is the
    same unit a reader parses there anyway."""

    units = translated.split()
    separator = " "

    # Only a script that genuinely doesn't separate words falls back to
    # characters. Doing it whenever the word count is short would carve
    # "one" into "on" and "e".
    if len(units) < len(weights) and _WRITTEN_WITHOUT_SPACES.search(translated):
        units = [c for c in translated.strip() if not c.isspace()]
        separator = ""

    if not weights or len(units) < len(weights):
        return None

    total_weight = sum(weights) or len(weights)
    pieces: list[str] = []
    consumed = 0

    for position, weight in enumerate(weights):
        remaining_slots = len(weights) - position - 1

        if remaining_slots == 0:
            take = len(units) - consumed
        else:
            share = round(len(units) * weight / total_weight)
            # Every segment keeps at least one unit, and leaves at least one
            # for each segment still to come.
            take = max(1, min(share, len(units) - consumed - remaining_slots))

        pieces.append(separator.join(units[consumed:consumed + take]).strip())
        consumed += take

    return pieces if all(pieces) else None


def parse_glossary(raw: str) -> dict[str, str]:
    """A user's term list, as typed: one term per line, optionally with the
    exact rendering it should get in the target language.

        Feastables = फेस्टेबल्स
        Gen Z
        MrBeast = मिस्टरबीस्ट

    A term with no "=" is protected but left in its original spelling.
    Blank lines and duplicates are dropped. This is the escape hatch for
    the cases automatic detection gets wrong in either direction - a brand
    it translated into an ordinary word, or an ordinary word it froze in
    English."""

    glossary: dict[str, str] = {}

    for line in (raw or "").splitlines():
        line = line.strip()

        if not line or line.startswith("#"):
            continue

        term, _, replacement = line.partition("=")
        term = term.strip()

        if term:
            glossary[term] = replacement.strip()

    return glossary


def classify_names(
    candidates: list[str],
    example_lines: dict[str, str],
    model: str = DEFAULT_MODEL,
) -> set[str]:
    """Which of the capitalised words gathered from a transcript are really
    names, and which are ordinary words that happen to be capitalised.

    collect_proper_nouns can only see position and shape, and that cuts both
    ways on real transcripts. It misses a brand that never appears
    mid-sentence, and it over-protects ordinary capitalised words: on a real
    job "Korean" in "this is a Korean heart" was protected as a name and
    came out as the meaningless "Kooriyan" instead of the Hindi word for
    Korean. Telling the two apart is a judgement about what a word *is*,
    which is what the chat model is for.

    Best-effort, like every other LLM side-call here: anything that fails or
    comes back unparseable keeps the heuristic's own answer, so an
    unavailable Ollama can only leave protection as it was, never remove
    it."""

    candidates = [term for term in candidates if term.strip()]

    if not candidates:
        return set()

    listed = "\n".join(
        f"{term}   (used in: \"{example_lines.get(term, term)}\")" for term in candidates
    )

    prompt = f"""
Below are capitalised words taken from a video transcript, each with a line
it appears in.

For each one, decide which it is:
  NAME - a brand, product, person, place, organisation or title. It must be
         kept as a name and never replaced by an ordinary word.
  WORD - an ordinary word that merely happens to be capitalised (the start
         of a sentence, a nationality or language like "Korean" or
         "English", a weekday, a common noun). It should be translated
         normally.

If you are not sure, answer NAME.

Return one line per entry, in the form:
word = NAME
word = WORD

Return nothing else.

Words:
{listed}
"""

    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1},
    }).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT_SECONDS) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach Ollama at {OLLAMA_API_URL}: {exc}") from exc

    known = {term.lower(): term for term in candidates}
    # Unmentioned words keep their protection - the fallback is always the
    # heuristic's answer, never "unprotected by omission".
    names = set(candidates)

    for line in body["response"].splitlines():
        if "=" not in line:
            continue

        left, _, right = line.partition("=")
        term = known.get(left.strip().lower())
        verdict = right.strip().upper()

        if term and verdict.startswith("WORD"):
            names.discard(term)

    return names


def resolve_protected_terms(
    texts: list[str],
    model: str = DEFAULT_MODEL,
    glossary: Optional[dict[str, str]] = None,
) -> set[str]:
    """The names this transcript should keep verbatim: what the heuristic
    finds, filtered by the model's judgement, plus whatever the user listed
    in the glossary (which is never second-guessed)."""

    glossary = glossary or {}
    candidates = collect_proper_nouns(texts)

    if candidates:
        example_lines = {
            term: next((text for text in texts if term in text), term)
            for term in candidates
        }
        try:
            kept = classify_names(sorted(candidates), example_lines, model=model)
            dropped = candidates - kept
            if dropped:
                print(f"Not names after all (translated normally): {sorted(dropped)}")
            candidates = kept
        except RuntimeError as exc:
            print(f"  name classification unavailable ({exc}) - keeping every candidate")

    # The user's list wins over both the heuristic and the model.
    return candidates | {term for term in glossary if term.strip()}


def collect_proper_nouns(texts: list[str]) -> set[str]:
    """Names to keep verbatim, gathered across the whole transcript rather
    than per line.

    Evidence for "this is a name" is a capital that sentence position can't
    explain - so a word is only collected if it appears capitalised
    *mid-sentence* somewhere, or carries an internal capital/digit. Reading
    the full transcript is what makes short lines work: "Feastables." alone
    on a line is sentence-initial and proves nothing by itself, but the same
    word mid-sentence in another segment establishes it as a name and
    protects every occurrence. Words that only ever appear sentence-initial
    stay unprotected, so ordinary openers ("Fluffy.", "Now...") aren't
    frozen into English."""

    found: set[str] = set()

    for text in texts:
        sentence_start = True

        for raw in text.split():
            word = raw.strip(".,!?:;\"'()[]-—’")

            if word and word not in _NOT_A_NAME:
                if _INTERNAL_CAPS.match(word) or (not sentence_start and word[0].isupper()):
                    found.add(word)

            sentence_start = bool(_SENTENCE_END.search(raw))

    return found


def _protected_terms_block(
    protected_terms: Optional[list[str]],
    term_renderings: Optional[dict[str, str]],
    target_language: str,
) -> str:
    """The 'these are names, not words to translate' instruction block,
    shared by translate_text and refine_translation - both need the same
    protected-term rules stated the same way.

    Brand and proper names carry no meaning to translate - rendering
    "Feastables" as the word for "festival" is always wrong. Naming them
    explicitly is far more reliable than hoping the model infers it."""

    if not protected_terms:
        return ""

    renderings = term_renderings or {}
    names = ", ".join(sorted(protected_terms))
    block = f"""
- These are names, not words to translate: {names}. Keep each one exactly
  as written in the original (you may transliterate into {target_language}
  script if that is how a native speaker would write the name, but never
  replace it with an ordinary word that merely sounds similar).
"""

    # A name the user (or an earlier pass) has already settled on is spelled
    # out, so the same brand can't come out three different ways across one
    # video.
    required = [
        f'  "{term}" must be written exactly as "{renderings[term]}"'
        for term in sorted(protected_terms)
        if renderings.get(term)
    ]

    if required:
        joined_required = "\n".join(required)
        block += f"- Use exactly these spellings:\n{joined_required}\n"

    return block


def _call_ollama(prompt: str, model: str, temperature: float = 0.2) -> str:
    """Shared low-level call: POST a prompt to Ollama's /api/generate and
    return the raw response text.

    translate_text keeps its own inline call rather than switching to this
    (its already-proven behaviour stays untouched); this exists for
    refine_translation, which needed the same request shape without
    duplicating it a third time."""

    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature},
    }).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT_SECONDS) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach Ollama at {OLLAMA_API_URL}: {exc}") from exc

    return body["response"].strip()


def translate_text(
    text: str,
    target_language: str,
    model: str = DEFAULT_MODEL,
    tone: str = DEFAULT_TONE,
    previous_context: Optional[tuple[str, str]] = None,
    target_word_budget: Optional[int] = None,
    protected_terms: Optional[list[str]] = None,
    failed_attempt: Optional[tuple[str, str]] = None,
    video_context: Optional[str] = None,
    next_line: Optional[str] = None,
    term_renderings: Optional[dict[str, str]] = None,
    context: Optional[TranslationContext] = None,
    target_language_code: Optional[str] = None,
) -> str:

    tone_instruction = TONE_INSTRUCTIONS.get(tone, "")
    language_profile_block = _language_profile_block(target_language_code)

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

    # A structured TranslationContext (built by translation_context.py)
    # supersedes the individual video_context/previous_context/next_line
    # params below - those stay only as a fallback for a caller that has no
    # context object to hand (back_translate_to_source's diagnostic round
    # trip, which needs neither).
    if context is not None:
        video_context_block = context.video_context_block()
        context_block = context.context_block()
    else:
        # What the video is about, so an isolated fragment can be read in
        # the right sense rather than guessed at.
        video_context_block = ""
        if video_context:
            video_context_block = f"""
This subtitle comes from a video described as: {video_context}
Use that only to choose the right sense of ambiguous words.
"""

        context_block = ""
        if previous_context or next_line:
            parts = []
            if previous_context:
                previous_original, previous_translated = previous_context
                parts.append(
                    f'the previous line was "{previous_original}", already '
                    f'translated as "{previous_translated}"'
                )
            # Whisper splits on pauses, not sentence boundaries, so a line
            # regularly stops mid-clause and only the next one reveals where
            # it was going. Without the lookahead the model has to guess,
            # and a guessed continuation is where invented words come from.
            if next_line:
                parts.append(f'the line after this one is "{next_line}"')

            joined_parts = "; ".join(parts)
            context_block = f"""
For continuity only (context for pronouns/terminology/sentence flow - do
not translate these, and do not merge them into your answer):
{joined_parts}.
"""

    protected_block = _protected_terms_block(protected_terms, term_renderings, target_language)

    # A second pass at a line the checks rejected. Showing the model its own
    # failed attempt *and* what that attempt means when read back is what
    # makes the retry useful - told only "try again", a low-temperature
    # model tends to reproduce nearly the same output.
    retry_block = ""
    if failed_attempt:
        bad_translation, bad_back_translation = failed_attempt
        retry_block = f"""
IMPORTANT - your previous attempt at this line was rejected. You produced:
  "{bad_translation}"
Translated back into English, that reads as:
  "{bad_back_translation}"
which does not match the meaning of the original line. Do not repeat that
attempt. Translate the original line again, making sure every element of
its meaning is present and correct.
"""

    prompt = f"""
You are a professional subtitle translator.
{video_context_block}
Translate the following subtitle into {target_language}.

Rules:
- Fidelity comes first: every clause and detail in the source text must
  appear in the translation. Do not summarize, drop, or invent information.
- Use {target_language} only - do not randomly mix in English or another
  script. The only exception is a specific loanword allowance noted below
  for this language, if any - that is a deliberate exception, not licence
  to mix languages generally.
- Make the translation natural for native speakers.
- Translate idioms and fixed expressions by what they mean, not word by
  word ("the cherry on top" means a final touch that makes something
  better, not a literal cherry). If a food, brand or cultural item has no
  equivalent, transliterate the name rather than substituting a different
  thing.
- Never invent a word. If you are unsure of a term, use the ordinary
  {target_language} phrase that describes it.
{length_instruction}
{tone_instruction}
{language_profile_block}
- Do not add explanations.
- Do not add quotation marks.
- Return ONLY the translated subtitle.
- Do not include the original text.
{protected_block}{context_block}{retry_block}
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
        with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT_SECONDS) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach Ollama at {OLLAMA_API_URL}: {exc}") from exc

    return body["response"].strip()


def refine_translation(
    source_text: str,
    target_language: str,
    draft_translation: str,
    model: str = DEFAULT_MODEL,
    context: Optional[TranslationContext] = None,
    protected_terms: Optional[list[str]] = None,
    term_renderings: Optional[dict[str, str]] = None,
    tone: str = DEFAULT_TONE,
    target_language_code: Optional[str] = None,
) -> dict:
    """Second-stage LLM refinement: the LLM inspects an existing draft
    translation - normally the NMT engine's output - and corrects it, rather
    than translating the source from scratch the way translate_text does.

    This is the fix for a real gap: before this existed, the only response
    to a draft the quality checks rejected was to throw it away and
    translate the line over from nothing, discarding whatever the draft got
    right along with whatever it got wrong. Handing the LLM the draft to
    inspect keeps everything that was already correct and asks it to fix
    only what's wrong - which is also a smaller, more constrained task than
    a from-scratch translation, so it's less prone to inventing its own
    mistakes.

    Returns {"translation", "changes_made", "issues_found"}. Structured JSON
    is requested from the model; see _parse_refinement_response for the
    fallback when a small local model doesn't follow that schema exactly."""

    tone_instruction = TONE_INSTRUCTIONS.get(tone, "")
    language_profile_block = _language_profile_block(target_language_code)
    video_context_block = context.video_context_block() if context else ""
    context_block = context.context_block() if context else ""
    protected_block = _protected_terms_block(protected_terms, term_renderings, target_language)

    prompt = f"""
You are a translation quality editor reviewing a draft subtitle translation
into {target_language}, produced by a machine translation engine.
{video_context_block}
Your job is NOT to translate from scratch. Inspect the draft below, decide
whether it is already correct, and change only what actually needs fixing.

Principles, in order of priority:
1. Fidelity to the source is mandatory. Every clause and detail in the
   source text must be present in your output. Never invent information
   that is not in the source. Do not remove factual details merely to
   shorten the sentence.
2. Preserve names, numbers, dates and technical terms exactly.
3. Preserve the emotional intent of the original line.
4. Only once 1-3 are satisfied: make the wording natural for a native
   {target_language} speaker, as it would actually be spoken aloud - fix
   anything stiff, mistranslated, or grammatically wrong in the draft.
{tone_instruction}
{language_profile_block}
{protected_block}{context_block}
Source line: "{source_text}"
Draft translation to review: "{draft_translation}"

Respond with ONLY a JSON object, no other text before or after it, in
exactly this form:
{{"translation": "<the corrected translation, or the draft unchanged if it was already correct>", "changes_made": <true or false>, "issues_found": ["<short description of each problem you fixed - empty list if none>"]}}
"""

    # Lower than translate_text's 0.2: this is a corrective/editing task,
    # where consistency matters more than the variety a slightly higher
    # temperature buys a from-scratch translation.
    raw_response = _call_ollama(prompt, model, temperature=0.1)

    return _parse_refinement_response(raw_response, draft_translation)


def _parse_refinement_response(raw_response: str, draft_translation: str) -> dict:
    """Parse the {"translation", "changes_made", "issues_found"} JSON the
    refinement prompt asks for.

    Small local models don't reliably stick to a schema - a markdown code
    fence around the JSON, a preamble sentence, a missing field - so this is
    deliberately forgiving: it extracts the first {...} object it can find
    rather than requiring the whole response to parse as JSON. If even that
    fails, the raw response text is used as the translation outright - the
    safe text fallback the phase this belongs to calls for, since a
    model that answered but missed the schema still gave a real answer,
    which is better than discarding it."""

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
            # A JSON-shaped blob was found but didn't actually parse -
            # observed in practice: the model quoted a target-language word
            # inside a JSON string value without escaping the inner quotes
            # ('"issues_found": ["“कि” was added..."]'),
            # breaking the whole object. What's left in `text` is JSON
            # syntax, not a subtitle - falling through to the raw-text
            # fallback below would leak braces and quote marks into the
            # dub, which is worse than just keeping the draft, so this
            # returns directly instead of falling through.
            return {"translation": draft_translation, "changes_made": False, "issues_found": []}

        translation = str(data.get("translation") or "").strip()

        if translation:
            return {
                "translation": translation,
                "changes_made": bool(data.get("changes_made", translation != draft_translation)),
                "issues_found": [
                    str(issue) for issue in (data.get("issues_found") or []) if str(issue).strip()
                ],
            }

        # The model followed the schema but left "translation" empty -
        # there's nothing usable in it, and falling through to the raw
        # text below would surface JSON syntax as a subtitle rather than
        # a real answer, so the draft is kept instead.
        return {"translation": draft_translation, "changes_made": False, "issues_found": []}

    # No JSON object found at all - the model most likely answered in plain
    # text instead of the schema asked for. Its raw text is the best
    # available translation - better than discarding a real answer over a
    # formatting slip - the safe text fallback this function exists for.
    fallback = text.strip().strip('"')
    return {
        "translation": fallback or draft_translation,
        # An empty fallback means the model gave nothing usable, not that it
        # "changed" the draft to nothing - that's not a real edit, so it
        # must not be reported as one.
        "changes_made": bool(fallback) and fallback != draft_translation,
        "issues_found": [],
    }


# assess_translation_quality's list-shaped fields - each cleaned the same
# way (coerced to string, blanks dropped) when parsing its response.
_QUALITY_LIST_FIELDS = (
    "missing_information", "added_information", "wrong_names", "wrong_numbers", "wrong_terms",
)


def _clean_score(value, default: int) -> int:
    """A 0-100 int from whatever the model actually returned - a bare
    number most of the time, but small local models occasionally quote it
    ("85") or omit it. Falls back to default rather than raising, since a
    malformed score is not a reason to discard an otherwise-usable QA
    result."""

    try:
        return max(0, min(100, int(float(value))))
    except (TypeError, ValueError):
        return default


def assess_translation_quality(
    source_text: str,
    translated_text: str,
    target_language: str,
    model: str = DEFAULT_MODEL,
    context: Optional[TranslationContext] = None,
    protected_terms: Optional[list[str]] = None,
    back_translation: Optional[str] = None,
    target_language_code: Optional[str] = None,
) -> dict:
    """Structured translation QA (Phase 5 of the translation quality plan):
    judges MEANING against the source across the dimensions looks_mismatched
    - a handful of cheap, fast, always-on heuristics - structurally can't
    see: missing/added information, wrong negation, wrong names/numbers/
    terms, and naturalness, alongside an overall fidelity score.

    This is an LLM call, so it is deliberately NOT run on every line - see
    translate_segments, which reserves it for a line the cheap heuristics
    already flagged. The back-translation this project already computes for
    every line is folded in as one more signal handed to the judge, per
    that phase's requirement that it "remain as one signal rather than the
    only signal" - looks_mismatched's own checks are not replaced by this,
    they decide whether it's worth calling at all.

    Returns the structured result:
        {"passed", "score", "meaning_preserved", "missing_information",
         "added_information", "wrong_names", "wrong_numbers", "wrong_terms",
         "wrong_negation", "naturalness_score", "reason"}

    Raises RuntimeError if Ollama is unreachable, or if its response
    contains no JSON object that can be parsed into this shape at all -
    unlike refine_translation, there's no sensible plain-text fallback for
    a structured pass/fail judgement, so callers handle RuntimeError the
    same way they already do for every other best-effort call in this
    module: fall back to whatever signal was available before calling this."""

    video_context_block = context.video_context_block() if context else ""
    context_block = context.context_block() if context else ""
    protected_block = _protected_terms_block(protected_terms, None, target_language)
    language_profile_block = _language_profile_block(target_language_code)

    back_translation_line = (
        f'This translation, translated back into English for reference: "{back_translation}"\n'
        if back_translation else ""
    )

    prompt = f"""
You are a translation quality reviewer. Judge the MEANING of this
translation against its source line, not the wording - a translation that
uses different words but preserves the same meaning is correct, and must
not be flagged just because it differs from a literal, word-for-word
rendering of the source.
{video_context_block}
Source line: "{source_text}"
Translation into {target_language}: "{translated_text}"
{back_translation_line}{protected_block}{context_block}
Check specifically for:
- missing information: anything stated in the source that is absent from
  the translation
- added information: anything in the translation that is not in the source
- wrong negation: the translation ends up meaning the opposite of the
  source (most often a dropped or added "not"/"never"/"no")
- wrong numbers, dates or quantities
- wrong names (a protected name changed, dropped, or replaced by an
  ordinary word)
- wrong or inconsistent terminology
- unnatural phrasing a native speaker of {target_language} would not
  actually use
{language_profile_block}
Note: if register/loanword guidance for {target_language} is given above,
that guidance describes what NORMAL, correct {target_language} sounds like
here - do not flag a translation as "wrong_terms" or unnatural phrasing
merely for following it.

Respond with ONLY a JSON object, no other text before or after it, in
exactly this form:
{{"passed": <true or false>, "score": <0-100, overall fidelity>, "meaning_preserved": <true or false>, "missing_information": ["..."], "added_information": ["..."], "wrong_names": ["..."], "wrong_numbers": ["..."], "wrong_terms": ["..."], "wrong_negation": <true or false>, "naturalness_score": <0-100>, "reason": "<one sentence, empty if passed with no issues>"}}
"""

    # Same low temperature as refine_translation: this is a judgement task,
    # not a creative one.
    raw_response = _call_ollama(prompt, model, temperature=0.1)

    return _parse_quality_response(raw_response)


def _parse_quality_response(raw_response: str) -> dict:
    """Parse assess_translation_quality's JSON, tolerating a markdown code
    fence or surrounding commentary the same way _parse_refinement_response
    does. Unlike that function, there is no sensible plain-text fallback for
    a structured pass/fail judgement - if no JSON object can be found and
    parsed at all, this raises RuntimeError so the caller falls back to
    whatever signal it had before calling this."""

    text = raw_response.strip()

    if text.startswith("```"):
        text = text.strip("`")
        if text[:4].lower() == "json":
            text = text[4:]
        text = text.strip()

    match = re.search(r"\{.*\}", text, re.DOTALL)

    if not match:
        raise RuntimeError("quality assessment response contained no JSON object")

    try:
        data = json.loads(match.group(0))
    except (json.JSONDecodeError, TypeError) as exc:
        raise RuntimeError(f"quality assessment response was not valid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise RuntimeError("quality assessment response was not a JSON object")

    passed = bool(data.get("passed", True))

    result = {
        "passed": passed,
        "score": _clean_score(data.get("score"), default=100 if passed else 0),
        "meaning_preserved": bool(data.get("meaning_preserved", passed)),
        "wrong_negation": bool(data.get("wrong_negation", False)),
        "naturalness_score": _clean_score(data.get("naturalness_score"), default=100),
        "reason": str(data.get("reason") or "").strip(),
    }

    for field in _QUALITY_LIST_FIELDS:
        result[field] = [str(item) for item in (data.get(field) or []) if str(item).strip()]

    return result


def summarize_transcript(texts: list[str], model: str = DEFAULT_MODEL) -> str:
    """One or two sentences describing what the video is about, translated
    once per job and then handed to every segment.

    Subtitles arrive as isolated fragments, and the shortest ones carry
    almost no signal on their own - "Fluffy." has produced a non-word in
    Hindi because nothing in the prompt said whether it describes food, a
    cat, or a texture. A sentence of context is enough for the model to
    pick the right sense, and it costs a single extra call for the whole
    job rather than one per line."""

    joined = " ".join(text.strip() for text in texts if text.strip())

    if not joined:
        return ""

    # Long transcripts get truncated: the opening is enough to establish
    # subject and register, and keeping the prompt small keeps this to one
    # quick call.
    if len(joined) > 2000:
        joined = joined[:2000]

    prompt = f"""
Read this video transcript and describe, in one or two short sentences,
what the video is about - the subject, the setting, and who is speaking.
This will be used to help translate individual subtitle lines correctly.

Return ONLY the description. Do not add a preamble or quotation marks.

Transcript:
{joined}
"""

    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.2},
    }).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT_SECONDS) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach Ollama at {OLLAMA_API_URL}: {exc}") from exc

    return body["response"].strip()


def transliterate_terms(
    terms: list[str],
    target_language: str,
    target_language_code: Optional[str] = None,
    model: str = DEFAULT_MODEL,
) -> dict[str, str]:
    """Write each name in the target language's script, e.g. Feastables ->
    फेस्टेबल्स, so a reader of that script can pronounce it.

    Done with the LLM even when a dedicated MT engine is doing the actual
    translating: writing a foreign name in another script is a judgement
    call about how it sounds, which is what a language model is good at,
    while an MT engine will try to find a *meaning* for it - which is how
    "Feastables" became the word for "festival".

    One call for the whole job. Anything the model returns that doesn't map
    cleanly, or fails the checks below, is dropped rather than guessed at,
    leaving that name in its original spelling - and because this rendering
    is then applied to every occurrence of the name across the whole video
    (see restore_terms), a bad one here is far worse than one bad line."""

    terms = [term for term in terms if term.strip()]

    if not terms:
        return {}

    listed = "\n".join(terms)

    prompt = f"""
These are names (brands, people, places) from a video subtitle.

Write each one in the script used for {target_language}, spelled the way it
sounds, so a {target_language} reader would pronounce it like the original.
Do NOT translate their meaning - these are names, not words.

Return one line per name, in the form:
original = transliteration

Return nothing else.

Names:
{listed}
"""

    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1},
    }).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT_SECONDS) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach Ollama at {OLLAMA_API_URL}: {exc}") from exc

    mapping: dict[str, str] = {}
    known = {term.lower(): term for term in terms}

    for line in body["response"].splitlines():
        if "=" not in line:
            continue

        left, _, right = line.partition("=")
        original = known.get(left.strip().lower())
        transliterated = right.strip().strip('"')

        # Only keep a name we actually asked about, and only when the model
        # returned something other than the name unchanged.
        if not original or not transliterated or transliterated == original:
            continue

        if not _is_valid_transliteration(original, transliterated, target_language_code):
            print(f"  rejected transliteration '{original}' -> '{transliterated}'")
            continue

        mapping[original] = transliterated

    return mapping


def _is_valid_transliteration(
    original: str, transliterated: str, target_language_code: Optional[str] = None,
) -> bool:
    """Whether a proposed name rendering is safe to force onto every
    occurrence of that name across the whole video (see restore_terms),
    rather than the invented content or script leak observed in practice.

    A transliteration is a respelling, not new information: it must not
    gain words the original didn't have. Observed on a real job: "Sarah"
    (one word) came back as "सारा हेनrik" - an invented surname that
    appears nowhere in the source.

    Nor may it fuse the target script with a stray character from a third
    one within a single word. Same job, same name: "हेनrik" fuses
    Devanagari with Latin; a separate case fused a stray Han character onto
    an otherwise-Latin rendering. A rendering that is *entirely* Latin is
    still allowed even for a non-Latin target - see _has_foreign_script_word
    - since brand/technical names legitimately stay in Latin script in real
    translations."""

    if len(transliterated.split()) > len(original.split()):
        return False

    if target_language_code and _has_foreign_script_word(transliterated, target_language_code):
        return False

    return True


def back_translate_to_source(translated_text: str, model: str = DEFAULT_MODEL) -> str:
    """Translates a translated line back into English using the same local
    model, so its meaning can be compared against the original source line
    (see looks_mismatched). Assumes the pipeline's source transcripts are
    English, true for every job so far - this is a diagnostic round-trip
    for catching semantic hallucinations (e.g. "small s'mores" coming back
    as "spoons"), not a user-facing translation, so tone is left default."""
    return translate_text(translated_text, "English", model=model)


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


def resolve_name_renderings(
    proper_nouns: set[str],
    target_language: str,
    target_language_code: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    glossary: Optional[dict[str, str]] = None,
) -> dict[str, str]:
    """How each protected name should be written in the target language.

    The user's glossary is taken as given; anything else is transliterated
    by the LLM, best-effort. A name with no rendering keeps its original
    spelling, which is wrong-looking but never wrong.

    target_language_code enables transliterate_terms's script-mixing check;
    without it (no caller currently omits it) renderings are only checked
    for invented extra words, not script leaks."""

    glossary = glossary or {}
    forced = {term: value for term, value in glossary.items() if value}
    automatic = sorted(term for term in proper_nouns if term not in forced)

    renderings: dict[str, str] = {}

    if automatic:
        # Best-effort, like every other LLM side-call here: without it the
        # names simply stay in their original spelling.
        try:
            renderings = transliterate_terms(
                automatic, target_language, target_language_code=target_language_code, model=model,
            )
        except RuntimeError as exc:
            print(f"  name transliteration unavailable ({exc})")

    renderings.update(forced)

    if renderings:
        print(f"Names kept as names: {renderings}")

    return renderings


def _nmt_translate_all(
    source_texts: list[str],
    target_language_code: str,
    proper_nouns: set[str],
    renderings: dict[str, str],
    source_language_code: str = "en",
) -> list[dict]:
    """Translate lines through the dedicated MT engine, with names masked
    out and restored in the target script afterwards.

    Returns {"text", "back_translation"} per line - the round trip comes
    back from the reranking step, so it costs nothing extra here."""

    masked_texts = []
    mappings = []

    for text in source_texts:
        terms = [term for term in proper_nouns if term in text]
        masked, mapping = nmt_service.mask_terms(text, terms)
        masked_texts.append(masked)
        mappings.append(mapping)

    translated = nmt_service.translate_batch(
        masked_texts, target_language_code, source_language_code=source_language_code
    )

    return [
        {
            "text": nmt_service.restore_terms(result["text"], mapping, renderings),
            # Placeholders are left in the round trip on purpose: it is only
            # ever compared against the masked source, so both sides carry
            # the same tokens and the names cancel out.
            "back_translation": result["back_translation"],
        }
        for result, mapping in zip(translated, mappings)
    ]


def _nmt_translate_by_sentence(
    source_texts: list[str],
    individual: list[dict],
    target_language_code: str,
    proper_nouns: set[str],
    renderings: dict[str, str],
    source_language_code: str,
    segments_data: Optional[list[dict]] = None,
) -> list[dict]:
    """Re-translate whole sentences that Whisper split across segments, and
    divide each result back across the segments it came from.

    Both readings are produced and the better one wins, per sentence: the
    grouped translation is only kept when its round trip lands closer to the
    original than the per-fragment translations' round trips do. That makes
    this safe to leave on - a sentence whose division goes badly scores
    worse and is simply discarded, so the worst case is the behaviour this
    already had.

    Each segment of a kept group carries the whole sentence's source, text
    and round trip in `group_*`, because that is the unit the quality checks
    have to judge: a third of a sentence never reads back as a third of the
    original.

    segments_data, when given, is one {"id", "start", "end", "text"} dict per
    line in source_texts (ids and positions matching 1:1), which lets
    grouping consider pauses and speaker changes as well as punctuation -
    see dialogue_service.build_dialogue_groups. Without it (the caption
    path, which has no timestamps to offer), grouping falls back to the
    punctuation-only group_sentence_spans, unchanged from before."""

    if segments_data is not None:
        groups = [
            group for group in dialogue_service.build_dialogue_groups(segments_data)
            if len(group.source_segment_ids) > 1
        ]
        spans = [group.source_segment_ids for group in groups]
    else:
        spans = [span for span in group_sentence_spans(source_texts) if len(span) > 1]

    if not spans:
        return individual

    joined_sources = [" ".join(source_texts[i] for i in span) for span in spans]
    grouped = _nmt_translate_all(
        joined_sources, target_language_code, proper_nouns, renderings,
        source_language_code=source_language_code,
    )

    results = list(individual)
    kept = 0

    for span, joined_source, result in zip(spans, joined_sources, grouped):
        pieces = split_translation(result["text"], [len(source_texts[i]) for i in span])
        fragment_backs = [individual[i]["back_translation"] for i in span]

        # Without both round trips there is nothing to choose on, and an
        # unverified re-division is not worth taking on trust.
        if pieces is None or not result["back_translation"] or not all(fragment_backs):
            continue

        grouped_score = _semantic_overlap_ratio(joined_source, result["back_translation"])
        fragment_score = _semantic_overlap_ratio(joined_source, " ".join(fragment_backs))

        if grouped_score <= fragment_score:
            continue

        kept += 1

        for index, piece in zip(span, pieces):
            results[index] = {
                "text": piece,
                "back_translation": result["back_translation"],
                "group_source": joined_source,
                "group_text": result["text"],
                "sentence_span": [span[0], span[-1]],
            }

    if kept:
        print(f"Translated {kept} sentence(s) whole rather than fragment by fragment.")

    return results


def translate_lines(
    texts: list[str],
    target_language_code: str,
    source_language_code: str = "en",
    protected_terms: Optional[set[str]] = None,
    renderings: Optional[dict[str, str]] = None,
    sentence_mode: bool = True,
) -> list[str]:
    """Translate a list of subtitle lines and return just the text.

    This is the caption path: no tone, no word budget, no back-translation
    judging and no LLM retry - a caption track is a second reading of the
    same transcript, not a second dub, and running the full judged pipeline
    for each extra language would multiply a job's cost by the number of
    languages picked. It still gets the two things that actually change
    accuracy: protected names, and whole-sentence translation for the
    fragments Whisper split.

    Raises ValueError if the MT engine can't reach this language pair, and
    RuntimeError if no MT model is installed - captions have no LLM
    fallback, because the LLM covers fewer languages than the engine does,
    not more."""

    if not nmt_service.is_available():
        raise RuntimeError(
            "Caption translation needs the neural MT model, which isn't installed. "
            "See app/services/nmt_service.py for the conversion command."
        )

    for code in (target_language_code, source_language_code):
        if code not in nmt_service.NLLB_LANGUAGE_CODES:
            raise ValueError(f"No caption support for language '{code}'")

    protected_terms = protected_terms or set()
    renderings = renderings or {}

    translated = _nmt_translate_all(
        texts, target_language_code, protected_terms, renderings,
        source_language_code=source_language_code,
    )

    if sentence_mode:
        translated = _nmt_translate_by_sentence(
            texts, translated, target_language_code,
            protected_terms, renderings, source_language_code,
        )

    return [result["text"] for result in translated]


def translate_segments(
    segments_data: list[dict],
    target_language: str,
    model: str = DEFAULT_MODEL,
    tone: str = DEFAULT_TONE,
    target_language_code: Optional[str] = None,
    engine: str = DEFAULT_ENGINE,
    remove_filler_words: bool = False,
    source_language_code: str = "en",
    glossary: Optional[dict[str, str]] = None,
    sentence_mode: bool = True,
    protected_terms: Optional[set[str]] = None,
    dubbing_adaptation: bool = False,
) -> list[dict]:
    """
    Translate each segment's "text" field, preserving order/index alignment
    with segments_data so the result can be zipped straight back with
    start/end timestamps.

    dubbing_adaptation (Phase 7, off by default) runs one further, optional
    stage after a line's translation is accepted: reshaping it for natural
    spoken delivery within its time slot (see app/services/dubbing_adapter.py).
    Off by default because it is a genuine extra LLM call per line, on top
    of whatever the translation itself already cost - not something every
    job should pay for automatically. translated_text is always the
    accepted, faithful translation either way; dubbed_text is only ever a
    reshaping of it, and falls back to translated_text unchanged whenever
    adaptation is off, unavailable, or fails its own safety checks.

    Two engines (see TRANSLATION_ENGINES). "nmt" runs the whole job through
    a dedicated translation model and is markedly more accurate; "llm"
    prompts the local chat model, which is the only path that can act on the
    tone preset and per-segment word budget. The LLM path additionally gets
    the previous line, the next line, and a one-line description of the
    video as context.

    Either way every line is round-tripped back to English and checked. A
    line that fails is attempted a second time - the LLM re-prompted with
    its own rejected attempt, the MT engine handed over to the LLM, since
    re-running a deterministic model would only return the same words - and
    the better of the two is kept. target_language_code enables the script
    half of that check.

    With sentence_mode on (the default, MT engine only), a sentence Whisper
    split across several segments is also translated whole and divided back
    across them, and that reading is kept when it round-trips closer to the
    original than the per-fragment one does.

    glossary maps a term to the exact spelling it must get in the target
    language ("" means keep the original spelling); those terms are always
    protected, whatever the automatic name detection concluded.

    Returns {"translated_text", "back_translation", "retried",
    "translation_flag", "sentence_span"} dicts rather than plain strings -
    back_translation feeds looks_mismatched()'s semantic-overlap check and
    is also shown to reviewers so they can judge meaning without knowing
    the target language themselves.
    """

    results = []
    glossary = glossary or {}
    source_texts = [s["text"] for s in segments_data]

    if remove_filler_words:
        stripped = [strip_filler_words(text, source_language_code) for text in source_texts]
        changed = sum(1 for before, after in zip(source_texts, stripped) if before != after)
        print(f"Filler words removed from {changed}/{len(stripped)} lines before translating.")
        source_texts = stripped

    # Resolving names costs an LLM call, so a caller that has already done it
    # (the pipeline, which stores the answer on the job so caption tracks can
    # reuse it) passes it in rather than paying twice.
    proper_nouns = (
        set(protected_terms)
        if protected_terms is not None
        else resolve_protected_terms(source_texts, model=model, glossary=glossary)
    )

    use_nmt = (
        engine == "nmt"
        and nmt_service.is_available()
        and target_language_code in nmt_service.NLLB_LANGUAGE_CODES
        and source_language_code in nmt_service.NLLB_LANGUAGE_CODES
    )

    if engine == "nmt" and not use_nmt:
        reason = "model not downloaded" if not nmt_service.is_available() else f"no MT support for '{target_language_code}'"
        print(f"Falling back to the LLM translator ({reason}).")

    nmt_translations: list[dict] = []
    # The LLM is told to keep a name as a name and can transliterate it
    # itself; only the spellings the user pinned are forced on it. The MT
    # engine takes no instructions at all, so there every name needs a
    # rendering resolved up front.
    renderings = {term: value for term, value in glossary.items() if value}

    if use_nmt:
        print(f"Translating {len(source_texts)} segments with the MT engine ({source_language_code} -> {target_language_code})...")
        renderings = resolve_name_renderings(
            proper_nouns, target_language, target_language_code=target_language_code, model=model, glossary=glossary,
        )
        nmt_translations = _nmt_translate_all(
            source_texts, target_language_code, proper_nouns, renderings,
            source_language_code=source_language_code,
        )

        if sentence_mode:
            dialogue_segments = [
                {"id": position, "start": segment.get("start", 0.0), "end": segment.get("end", 0.0), "text": text}
                for position, (segment, text) in enumerate(zip(segments_data, source_texts))
            ]
            nmt_translations = _nmt_translate_by_sentence(
                source_texts, nmt_translations, target_language_code,
                proper_nouns, renderings, source_language_code,
                segments_data=dialogue_segments,
            )

    # A one-sentence description of the video, computed at most once per
    # job and only the first time a line actually reaches the LLM - every
    # line for the "llm" engine, but only a flagged line's retry for "nmt"
    # (most nmt jobs never call this at all, so most nmt jobs pay nothing
    # here - see weakness noted in the Phase 0 audit: this used to be
    # skipped for the whole job whenever engine="nmt", including its own
    # LLM-backed retries).
    _video_summary_cache: dict = {}

    def get_video_summary() -> str:
        if "value" not in _video_summary_cache:
            try:
                value = summarize_transcript(source_texts, model=model)
                print(f"Video context: {value}")
            except RuntimeError as exc:
                print(f"  video context unavailable ({exc})")
                value = ""
            _video_summary_cache["value"] = value
        return _video_summary_cache["value"]

    # Imported here rather than at module level: dubbing_adapter imports
    # several helpers from this module, so importing it back at the top of
    # this file would be circular. Only loaded when actually needed.
    if dubbing_adaptation:
        from app.services import dubbing_adapter

    # Running history of already-translated lines, oldest first - trimmed to
    # a bounded window by translation_context.build_context, not here, so
    # the full history stays available for later phases that may want more.
    previous_units: list = []
    # Whether any segment actually reached the attempt-3 escalation model -
    # tracked so it's only unloaded (see the end of this function) when it
    # was actually loaded in the first place.
    escalation_used = False

    for position, segment in enumerate(segments_data):
        # The (possibly filler-stripped) text, so what gets translated and
        # what the checks judge against are the same string.
        source_text = source_texts[position]
        next_texts = source_texts[position + 1:position + 1 + translation_context.DEFAULT_MAX_NEXT]
        duration = segment.get("end", 0) - segment.get("start", 0)
        target_word_budget = max(3, round(duration * WORDS_PER_SECOND)) if duration > 0 else None

        # Only the names that actually occur in this line, so the prompt
        # doesn't carry the whole transcript's cast on every segment.
        segment_terms = sorted(term for term in proper_nouns if term in source_text)

        def check(translated: str):
            """Round-trip a candidate so it can be judged. The round-trip is
            a quality check, not the deliverable - losing a whole run
            (minutes of work) because one diagnostic call blipped isn't a
            trade worth making. Without it the line is simply checked on
            word count and script."""
            try:
                return back_translate_to_source(translated, model=model)
            except RuntimeError as exc:
                print(f"  back-translation check unavailable ({exc})")
                return None

        def build_line_context() -> translation_context.TranslationContext:
            return translation_context.build_context(
                source_language=source_language_code,
                target_language=target_language,
                current_text=source_text,
                previous_units=previous_units,
                next_texts=next_texts,
                video_summary=get_video_summary(),
                glossary=glossary,
                protected_terms=segment_terms,
                speaker=segment.get("speaker"),
                tone=tone,
                duration=duration if duration > 0 else None,
            )

        def attempt(failed_attempt=None):
            translated = translate_text(
                source_text,
                target_language,
                model=model,
                tone=tone,
                target_word_budget=target_word_budget,
                protected_terms=segment_terms,
                failed_attempt=failed_attempt,
                term_renderings=renderings,
                context=build_line_context(),
                target_language_code=target_language_code,
            )
            return translated, check(translated)

        def refine(draft_translation: str):
            """The NMT engine is deterministic, so asking it again returns
            the same words - and a from-scratch LLM retranslation (what
            attempt() does) would throw away everything the draft got right
            along with what it got wrong. refine_translation instead asks
            the LLM to inspect and fix the existing draft (see Phase 4 of
            the translation quality plan), a smaller, more constrained task
            that keeps whatever was already correct."""
            try:
                result = refine_translation(
                    source_text,
                    target_language,
                    draft_translation,
                    model=model,
                    context=build_line_context(),
                    protected_terms=segment_terms,
                    term_renderings=renderings,
                    tone=tone,
                    target_language_code=target_language_code,
                )
            except RuntimeError as exc:
                print(f"  refinement unavailable ({exc}) - keeping the draft")
                return draft_translation, check(draft_translation)

            if result["issues_found"]:
                print(f"  refinement fixed: {result['issues_found']}")

            return result["translation"], check(result["translation"])

        def flagged(candidate: str, candidate_back: str) -> bool:
            return looks_mismatched(
                source_text, candidate, target_language_code, candidate_back, segment_terms
            )

        entry = nmt_translations[position] if use_nmt else {}
        # Set only on a segment that was translated as part of a longer
        # sentence: the whole sentence's source, its whole translation, and
        # the span it covers.
        group_source = entry.get("group_source")
        group_text = entry.get("group_text")
        sentence_span = entry.get("sentence_span")

        if use_nmt:
            # The round trip already came back from the reranking step, so
            # there is no reason to pay for an LLM one as well - that was
            # a network call per line, and it dominated draft time.
            translated = entry["text"]
            back_translation = entry["back_translation"]
        else:
            translated, back_translation = attempt()

        # Phase 6 retry-ladder telemetry - updated only when a later
        # attempt is actually accepted (see below), so these always
        # describe whichever candidate ends up in translated/back_translation,
        # never an attempt that was tried and discarded.
        attempt_count = 1
        engine_used = "nmt" if use_nmt else "llm"
        quality_score = None
        failure_reasons = []

        def judge(candidate_text: str, candidate_back: str):
            """(passed, score, reason) for one retry candidate - the
            structured QA judge (Phase 5) when it's available, since it can
            see things the cheap heuristics structurally can't (added
            information, wrong names/numbers, unnatural phrasing); falling
            back to exactly the heuristic-only decision this had before QA
            existed when it isn't (Ollama unreachable, or an unparseable
            response)."""
            try:
                quality = assess_translation_quality(
                    source_text, candidate_text, target_language, model=model,
                    context=build_line_context(), protected_terms=segment_terms,
                    back_translation=candidate_back,
                    target_language_code=target_language_code,
                )
                return quality["passed"], quality["score"], quality["reason"] or None
            except RuntimeError as exc:
                print(f"  quality assessment unavailable ({exc}) - using the heuristic checks instead")
                passed = not flagged(candidate_text, candidate_back)
                return passed, None, (None if passed else "failed the word-count/script/semantic heuristics")

        if group_source:
            # A third of a sentence never reads back as a third of the
            # original, so the sentence is what gets judged - and its verdict
            # applies to every segment cut out of it.
            group_terms = sorted(term for term in proper_nouns if term in group_source)
            is_flagged = looks_mismatched(
                group_source, group_text, target_language_code, back_translation, group_terms
            )
        else:
            is_flagged = flagged(translated, back_translation)

        if is_flagged:
            failure_reasons.append("initial translation flagged by the heuristic checks")

            # Attempt 2: refine the NMT draft, or show the LLM its own
            # rejected attempt - see refine()'s own docstring for why these
            # differ by engine. Never blindly repeats the same deterministic
            # NMT call - the second opinion always comes from the LLM.
            if use_nmt:
                retry_translated, retry_back = refine(translated)
            else:
                retry_translated, retry_back = attempt(failed_attempt=(translated, back_translation))

            passed, score, reason = judge(retry_translated, retry_back)
            if reason:
                failure_reasons.append(reason)

            # Kept even short of a clean pass if it reads back closer to the
            # original than what it's replacing - the existing
            # semantic-overlap signal, which must "remain as one signal
            # rather than the only signal" regardless of whether QA ran.
            # Only comparable when both round trips describe the same span -
            # a sentence's round trip and a fragment's cannot be scored
            # against each other, so a grouped line is replaced only when the
            # retry passes on its own merits.
            reads_closer = (
                not group_source
                and bool(retry_back and back_translation)
                and (
                    _semantic_overlap_ratio(source_text, retry_back, segment_terms)
                    > _semantic_overlap_ratio(source_text, back_translation, segment_terms)
                )
            )

            if passed or reads_closer:
                translated, back_translation = retry_translated, retry_back
                # Retranslated on its own, so it is no longer part of a
                # sentence-level result.
                group_source = group_text = sentence_span = None
                is_flagged = not passed
                attempt_count = 2
                engine_used = "llm_refine" if use_nmt else "llm_retry"
                quality_score = score

            # Attempt 3: a stronger/alternate model, tried only when attempt
            # 2 still didn't pass and an escalation model is actually
            # configured. Skipped entirely otherwise - never repeats a call
            # a third time for nothing, and never blocks a job that has no
            # stronger model installed ("alternate translation strategy if
            # configured", per the phase this implements).
            if is_flagged and ESCALATION_MODEL:
                escalation_translated = translate_text(
                    source_text,
                    target_language,
                    model=ESCALATION_MODEL,
                    tone=tone,
                    target_word_budget=target_word_budget,
                    protected_terms=segment_terms,
                    failed_attempt=(translated, back_translation),
                    term_renderings=renderings,
                    context=build_line_context(),
                    target_language_code=target_language_code,
                )
                # The back-translation/judging step deliberately stays on
                # the default model regardless of which model drafted the
                # candidate - keeping the *evaluator* constant across
                # attempts is what makes their scores comparable; only the
                # *drafting* step escalates.
                escalation_back = check(escalation_translated)
                escalation_used = True

                passed3, score3, reason3 = judge(escalation_translated, escalation_back)
                if reason3:
                    failure_reasons.append(reason3)

                reads_closer3 = bool(escalation_back and back_translation) and (
                    _semantic_overlap_ratio(source_text, escalation_back, segment_terms)
                    > _semantic_overlap_ratio(source_text, back_translation, segment_terms)
                )

                if passed3 or reads_closer3:
                    translated, back_translation = escalation_translated, escalation_back
                    group_source = group_text = sentence_span = None
                    is_flagged = not passed3
                    engine_used = "llm_escalation"
                    quality_score = score3

                attempt_count = 3

        # Phase 7: an optional further stage on top of the now-accepted
        # `translated` text - never re-judges or replaces it, only reshapes
        # it for spoken delivery. dubbed_text always equals translated_text
        # unless adaptation is both enabled and actually improves on it, so
        # downstream code (TTS) can read dubbed_text unconditionally
        # without checking whether this ran.
        dubbed_text = translated
        source_duration = duration if duration > 0 else None
        target_word_count = None
        estimated_duration = None

        if dubbing_adaptation:
            try:
                adaptation = dubbing_adapter.adapt_for_dubbing(
                    source_text,
                    translated,
                    target_language,
                    source_duration,
                    model=model,
                    target_language_code=target_language_code,
                    context=build_line_context(),
                    protected_terms=segment_terms,
                    term_renderings=renderings,
                    tone=tone,
                )
                dubbed_text = adaptation["dubbed_text"]
                target_word_count = adaptation["target_word_count"]
                estimated_duration = adaptation["estimated_duration"]
            except RuntimeError as exc:
                print(f"  dubbing adaptation unavailable ({exc}) - using the translation as-is")

        results.append({
            "translated_text": translated,
            "back_translation": back_translation,
            "retried": attempt_count > 1,
            # Computed here, where the line's protected names (and whether it
            # was translated as part of a longer sentence) are known, so
            # callers don't have to reconstruct them to get the same answer.
            "translation_flag": is_flagged,
            # [first, last] when this line was translated as part of one
            # sentence spanning several segments; None otherwise.
            "sentence_span": sentence_span,
            # Phase 6 retry-ladder telemetry: how many attempts this line
            # took (1-3), which one won ("nmt"/"llm" for the first attempt,
            # "llm_refine"/"llm_retry" for attempt 2, "llm_escalation" for
            # attempt 3), the QA score behind that choice (None when only
            # the heuristic checks were available), and why each rejected
            # attempt along the way failed.
            "attempt_count": attempt_count,
            "engine_used": engine_used,
            "quality_score": quality_score,
            "failure_reasons": failure_reasons,
            # Phase 7: dubbed_text is what TTS should actually speak - see
            # dubbing_adapter.adapt_for_dubbing's docstring for the exact
            # fallback contract.
            "dubbed_text": dubbed_text,
            "source_duration": source_duration,
            "target_word_count": target_word_count,
            "estimated_duration": estimated_duration,
        })
        previous_units.append(translation_context.DialogueUnit(
            text=source_text, translated_text=translated, speaker=segment.get("speaker"),
        ))

    unload_model(model)

    if escalation_used:
        unload_model(ESCALATION_MODEL)

    if use_nmt:
        # Freed for the same reason the Ollama model is: Whisper and this
        # both want the same 4GB of VRAM.
        nmt_service.unload()

    return results


# Target language -> Unicode codepoint ranges its script normally falls in.
# Used to catch stray characters from another script slipping into a
# translation (e.g. a Cyrillic or Han fragment in Hindi output) - a mistake
# the word-count ratio alone can't see, since the word count often still
# matches even when a chunk of the text is in the wrong script entirely.
_SCRIPT_RANGES: dict[str, list[tuple[int, int]]] = {
    "en": [(0x0041, 0x024F)],
    "es": [(0x0041, 0x024F)],
    "fr": [(0x0041, 0x024F)],
    "de": [(0x0041, 0x024F)],
    "hi": [(0x0900, 0x097F)],
    "kn": [(0x0C80, 0x0CFF)],
    "ru": [(0x0400, 0x04FF)],
    "zh": [(0x4E00, 0x9FFF), (0x3400, 0x4DBF)],
    "bn": [(0x0980, 0x09FF)],
}

_LATIN_RANGE = (0x0041, 0x024F)


def _classify_letter(c: str, target_ranges: list[tuple[int, int]]) -> str:
    code = ord(c)
    if any(lo <= code <= hi for lo, hi in target_ranges):
        return "target"
    if _LATIN_RANGE[0] <= code <= _LATIN_RANGE[1]:
        return "latin"
    return "other"


def _has_foreign_script_word(text: str, target_language: str) -> bool:
    """True if any word in text shows real script contamination. Two
    patterns count: a word entirely in some third, unrelated script (e.g. a
    Han fragment in Russian output), or a word that fuses the target
    script with Latin letters within itself (e.g. Ollama once returned
    "гosh" for "gosh" - a stray Cyrillic letter glued onto Latin ones). A
    word that's *entirely* Latin is allowed even for non-Latin targets -
    brand names, spelled-out numbers, and technical terms routinely stay in
    Latin script in real translations, so flagging those would drown out
    actual mistakes."""

    ranges = _SCRIPT_RANGES.get(target_language)
    if not ranges:
        return False

    target_is_latin = _LATIN_RANGE in ranges

    for word in text.split():
        kinds = {_classify_letter(c, ranges) for c in word if c.isalpha()}
        if not kinds:
            continue
        if "other" in kinds:
            return True
        if not target_is_latin and "target" in kinds and "latin" in kinds:
            return True

    return False


# Function/question words filtered out before comparing source text against
# a back-translation - keeping these would let two sentences score a high
# overlap just for sharing "the", "is", "why", etc., drowning out the
# content-word divergence that's actually the sign of a hallucination.
_ENGLISH_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "with", "by", "and", "or", "but",
    "if", "so", "as", "it", "its", "this", "that", "these", "those", "i",
    "you", "he", "she", "we", "they", "my", "your", "his", "her", "our",
    "their", "do", "does", "did", "have", "has", "had", "will", "would",
    "can", "could", "shall", "should", "may", "might", "not", "no",
    "why", "what", "when", "where", "who", "whom", "whose", "how",
}

# The same idea in Devanagari, needed once Hindi can be the *source*
# language: comparing a Hindi line against a Hindi back-translation scores
# nothing but noise if "है", "और" and "के" count as shared meaning.
_HINDI_STOPWORDS = {
    "है", "हैं", "था", "थी", "थे", "हो", "होता", "होती", "होते", "हूँ",
    "का", "की", "के", "को", "में", "से", "पर", "और", "या", "भी", "तो",
    "यह", "वह", "ये", "वे", "इस", "उस", "एक", "ना", "नहीं", "मैं", "हम",
    "तुम", "आप", "मेरा", "मेरी", "तेरा", "अपना", "कि", "जो", "क्या",
    "कैसे", "कब", "कहाँ", "क्यों", "कौन", "लिए", "साथ", "रहा", "रही",
    "रहे", "गया", "गयी", "गए", "कर", "करना", "किया",
}

_STOPWORDS = _ENGLISH_STOPWORDS | _HINDI_STOPWORDS

# Punctuation trimmed from the edges of a word, including the Devanagari
# danda that ends a Hindi sentence.
_EDGE_PUNCTUATION = "।॥.,!?;:'\"()[]{}<>—–-…​"

# Any character that carries sound, in any script. Devanagari vowel signs
# are combining marks, which Unicode does not class as letters - so
# `\w`-style patterns cut "छोटे" into "छ" and "ट" and threw the vowels away.
# Words are therefore split on whitespace and trimmed, never carved up
# internally.
_HAS_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)

# Below this overlap, the source line and its back-translation no longer
# look like they're describing the same thing - the signal a semantic
# hallucination leaves behind (e.g. "small s'mores" round-tripping to
# "spoons") even though word count and script both look completely normal.
SEMANTIC_OVERLAP_THRESHOLD = 0.34


def _content_words(text: str) -> set[str]:
    """Meaning-bearing words, in whichever script the text is written in.

    Single characters are dropped as noise in alphabetic scripts, but not in
    Devanagari and the like, where one character is a full syllable and can
    be a whole word."""

    words = set()

    for raw in text.lower().split():
        word = raw.strip(_EDGE_PUNCTUATION)

        if not word or word in _STOPWORDS or not _HAS_LETTER.search(word):
            continue

        if len(word) > 1 or not word.isascii():
            words.add(word)

    return words


def _semantic_overlap_ratio(
    source_text: str,
    back_translation: str,
    protected_terms: Optional[list[str]] = None,
) -> float:
    """Overlap coefficient (intersection / smaller set), not Jaccard -
    back-translations routinely paraphrase to a different length than the
    source, and Jaccard would punish that length difference even when
    meaning is intact. Overlap coefficient only cares whether the shorter
    side's content words are (mostly) present in the other.

    Protected names are dropped from both sides first. A name that was
    correctly transliterated cannot round-trip to its English spelling -
    "Feastables" comes back as "Festivals" - so leaving names in scores a
    correct translation as a total mismatch. Once a line's only content is
    names there is nothing left to compare, and it reports no signal rather
    than a false alarm."""

    source_content = _content_words(source_text)
    back_content = _content_words(back_translation)

    if protected_terms:
        protected = {term.lower() for term in protected_terms}
        source_content -= protected
        back_content -= protected

    if not source_content or not back_content:
        return 1.0  # nothing comparable (all stopwords, or all names) - don't flag

    return len(source_content & back_content) / min(len(source_content), len(back_content))


# A negation cue in English text - not full negation-scope analysis (out of
# reach for a regex), just enough to catch this project's single most
# safety-critical failure mode: a translation whose back-translation
# quietly drops or adds a "not", flipping the sentence's meaning while
# barely changing its content words. "I didn't say he was going to leave"
# and "He is going to leave" share almost every content word ("he",
# "going", "leave") - _semantic_overlap_ratio scores that a near-perfect
# match, because "not"/"n't"/"no" are deliberately excluded from that
# comparison as stopwords (see _ENGLISH_STOPWORDS) to stop ordinary
# function-word noise from drowning out real hallucinations. That same
# exclusion is exactly why a negation flip slips through it undetected -
# confirmed by testing (see tests/test_translation_checks.py). Checked here
# as its own signal instead.
#
# English only, matching the same assumption back_translate_to_source
# already documents (source transcripts are English, true for every job so
# far) - the back-translation this is compared against is always English
# regardless of source language, by construction.
#
# "n\s?'t" rather than a plain "n't": NLLB's back-translation decode has
# been observed to insert a stray space before the contraction - "I didn't
# say..." comes back as "I didn 't say..." - confirmed by testing (see
# tests/test_translation_checks.py). A strict "n't" match would treat that
# as having no negation at all and flag a perfectly correct translation.
_NEGATION_RE = re.compile(r"\b(?:not|never|none|nothing|without|neither|nor|no)\b|n\s?'t\b", re.IGNORECASE)


def _has_negation(text: str) -> bool:
    return bool(_NEGATION_RE.search(text))


def looks_mismatched(
    source_text: str,
    translated_text: str,
    target_language: Optional[str] = None,
    back_translation: Optional[str] = None,
    protected_terms: Optional[list[str]] = None,
) -> bool:
    """Flags segments worth a human's second look, via up to four
    independent checks: a word-count ratio (catches likely dropped/invented
    content - languages differ enough in words-per-meaning that this band
    is deliberately wide), a script check when target_language is known
    (catches stray words in another script mixed into the translation,
    which a matching word count would otherwise hide), a semantic overlap
    check when back_translation is provided (catches fluent,
    correctly-scripted output that just means something else entirely -
    the class of error the other two checks can't see), and a negation
    check on that same back-translation (catches the one class of meaning
    flip the overlap check is structurally blind to - see _has_negation).

    protected_terms are the names appearing in this line (see
    collect_proper_nouns); they're excluded from the semantic comparison,
    which would otherwise read a correctly transliterated name as a total
    meaning mismatch."""

    source_words = len(source_text.split())
    translated_words = len(translated_text.split())

    if source_words > 0:
        ratio = translated_words / source_words
        if ratio < 0.4 or ratio > 2.2:
            return True

    if target_language and _has_foreign_script_word(translated_text, target_language):
        return True

    if back_translation:
        if _semantic_overlap_ratio(source_text, back_translation, protected_terms) < SEMANTIC_OVERLAP_THRESHOLD:
            return True

        if _has_negation(source_text) != _has_negation(back_translation):
            return True

    return False
