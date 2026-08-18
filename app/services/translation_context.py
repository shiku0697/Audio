"""
Structured context for a single translation call.

translate_text (translation_service.py) used to take a growing pile of
loosely-related keyword arguments to describe what surrounds the line being
translated - previous_context (exactly one prior line), next_line (exactly
one line of lookahead), video_context (a one-sentence summary). This module
replaces that with one reusable object built once per line and handed
straight to the prompt.

The only real change in behaviour is the window size: previous_context/
next_line carried a single neighbour each, which is thin enough that a
pronoun two lines back was already invisible to the model. TranslationContext
carries a bounded window instead (default 3 previous, 2 next - within the
2-5/1-3 range) - enough to resolve pronouns and mid-sentence cutoffs without
sending the whole transcript on every line, which would blow past a small
local model's usable context for no benefit past the first few lines either
side.

Only the LLM path (translate_text) consumes this. The NMT engine takes no
textual instructions at all - names are masked out and restored rather than
described in a prompt - so a context object has nothing to attach to there;
NMT-path context awareness is deferred to the LLM refinement stage.
"""

from dataclasses import dataclass, field
from typing import Optional


DEFAULT_MAX_PREVIOUS = 3
DEFAULT_MAX_NEXT = 2


@dataclass
class DialogueUnit:
    """One line of dialogue as context sees it. A previous unit carries the
    translation already produced for it; the current line and any
    look-ahead lines don't have one yet."""

    text: str
    translated_text: Optional[str] = None
    speaker: Optional[str] = None


@dataclass
class TranslationContext:
    source_language: str
    target_language: str
    current_unit: DialogueUnit
    previous_units: list = field(default_factory=list)  # list[DialogueUnit], oldest first
    next_units: list = field(default_factory=list)       # list[DialogueUnit], nearest first
    video_summary: str = ""
    glossary: dict = field(default_factory=dict)
    protected_terms: list = field(default_factory=list)
    speaker: Optional[str] = None
    tone: str = "neutral"
    duration: Optional[float] = None

    def video_context_block(self) -> str:
        """What the video is about, so an isolated fragment can be read in
        the right sense rather than guessed at. Empty when no summary was
        available (e.g. Ollama was unreachable when it was computed)."""

        if not self.video_summary:
            return ""

        return f"""
This subtitle comes from a video described as: {self.video_summary}
Use that only to choose the right sense of ambiguous words.
"""

    def context_block(self) -> str:
        """The bounded neighbour window, rendered the same way regardless
        of how many previous/next units it holds - one previous line reads
        the same as five."""

        neighbours = []

        for unit in self.previous_units:
            if unit.translated_text:
                neighbours.append(
                    f'a previous line was "{unit.text}", already '
                    f'translated as "{unit.translated_text}"'
                )
            else:
                neighbours.append(f'a previous line was "{unit.text}"')

        # Whisper splits on pauses, not sentence boundaries, so a line
        # regularly stops mid-clause and only a later one reveals where it
        # was going. Without the lookahead the model has to guess, and a
        # guessed continuation is where invented words come from.
        for unit in self.next_units:
            neighbours.append(f'a line after this one is "{unit.text}"')

        if not neighbours:
            return ""

        joined = "; ".join(neighbours)
        return f"""
For continuity only (context for pronouns/terminology/sentence flow - do
not translate these, and do not merge them into your answer):
{joined}.
"""


def build_context(
    source_language: str,
    target_language: str,
    current_text: str,
    previous_units: Optional[list] = None,
    next_texts: Optional[list] = None,
    video_summary: str = "",
    glossary: Optional[dict] = None,
    protected_terms: Optional[list] = None,
    speaker: Optional[str] = None,
    tone: str = "neutral",
    duration: Optional[float] = None,
    max_previous: int = DEFAULT_MAX_PREVIOUS,
    max_next: int = DEFAULT_MAX_NEXT,
) -> TranslationContext:
    """Assemble a bounded TranslationContext for one line.

    previous_units is the caller's running history of already-translated
    DialogueUnits (oldest first, of any length) - only the most recent
    max_previous are kept. next_texts is plain look-ahead source text (not
    translated yet) - only the first max_next are kept."""

    bounded_previous = list(previous_units or [])[-max_previous:] if max_previous else []
    bounded_next = [
        DialogueUnit(text=t) for t in list(next_texts or [])[:max_next]
    ] if max_next else []

    return TranslationContext(
        source_language=source_language,
        target_language=target_language,
        current_unit=DialogueUnit(text=current_text, speaker=speaker),
        previous_units=bounded_previous,
        next_units=bounded_next,
        video_summary=video_summary or "",
        glossary=dict(glossary or {}),
        protected_terms=list(protected_terms or []),
        speaker=speaker,
        tone=tone,
        duration=duration,
    )
