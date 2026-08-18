"""
Groups Whisper segments into dialogue units before translation.

translation_service.group_sentence_spans already does this from punctuation
alone (see its docstring), and stays exactly as it is - it has no timestamps
to work with, and its output is a tested contract
(tests/test_translation_checks.py). This module is the richer version used
wherever timestamps are available: it starts from the same "does this
segment end a sentence" rule and adds two signals punctuation alone can't
see - a pause too long to be one breath, and a change of speaker - either of
which closes a group even mid-sentence.

Whisper gives no segment id and no speaker yet, so both are optional per
segment: a missing id falls back to that segment's position in the list, and
a missing/all-None speaker means the speaker signal never fires, leaving
grouping decided by punctuation, gap and length exactly as it would be
without this module.
"""

import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class DialogueGroup:
    group_id: int
    source_segment_ids: list
    source_text: str
    start: float
    end: float
    speaker: Optional[str]
    # Why the group closed where it did: "sentence_end", "gap",
    # "speaker_change", "max_length", or "incomplete" (ran out of segments
    # before any of the above fired - the trailing remainder of a transcript
    # with no closing punctuation).
    confidence: str


# A line that does not end in sentence-ending punctuation is a fragment -
# same rule and same set of terminators as
# translation_service._ENDS_SENTENCE, duplicated here rather than imported
# so this module has no dependency on translation_service (which will
# depend on this one).
_ENDS_SENTENCE = re.compile(r"[.!?…।]['\"”’\)\]]*\s*$")

DEFAULT_MAX_SEGMENTS = 4
DEFAULT_MAX_CHARACTERS = 240
# A pause this long or longer is treated as the speaker starting a new
# thought rather than continuing the same sentence, even without closing
# punctuation - a beat of silence mid-sentence is normal, but a full second
# of dead air rarely is in spoken narration/dialogue.
DEFAULT_MAX_GAP_SECONDS = 1.0


def build_dialogue_groups(
    segments: list,
    max_segments: int = DEFAULT_MAX_SEGMENTS,
    max_characters: int = DEFAULT_MAX_CHARACTERS,
    max_gap_seconds: float = DEFAULT_MAX_GAP_SECONDS,
) -> list:
    """Group consecutive segments into dialogue units.

    Each segment is a dict with at least "text"; "start"/"end" (seconds,
    default 0.0 if absent) and "speaker" (default None) are used for the
    two extra breaking signals, and "id" (default: position in the list) is
    carried through untouched into source_segment_ids, so the caller's own
    segment identity survives grouping.

    A group closes - and a new one starts - when any of these is true:
      - the segment just added ends a sentence (punctuation)
      - the gap before the *next* segment exceeds max_gap_seconds
      - the next segment has a different (non-None) speaker
      - the group has reached max_segments or max_characters

    Original timestamps and segment ids are preserved on each group
    (start/end span the group's first/last segment); nothing about the
    source segments themselves is modified or dropped.
    """

    groups: list = []
    current_ids: list = []
    current_texts: list = []
    length = 0
    group_speaker = None
    prev_end = None
    prev_speaker = None

    def close(reason: str):
        nonlocal current_ids, current_texts, length, group_speaker
        if not current_ids:
            return

        groups.append(DialogueGroup(
            group_id=len(groups),
            source_segment_ids=current_ids,
            source_text=" ".join(current_texts),
            start=starts[current_ids[0]],
            end=ends[current_ids[-1]],
            speaker=group_speaker,
            confidence=reason,
        ))
        current_ids = []
        current_texts = []
        length = 0
        group_speaker = None

    starts = {}
    ends = {}

    for position, segment in enumerate(segments):
        seg_id = segment.get("id", position)
        start = segment.get("start", 0.0)
        end = segment.get("end", 0.0)
        speaker = segment.get("speaker")
        text = segment["text"]

        starts[seg_id] = start
        ends[seg_id] = end

        # A pause or a speaker change before this segment breaks the group
        # that's open so far, even though this segment's own text hasn't
        # been added yet - the break belongs *between* the two segments.
        if current_ids:
            gap = start - prev_end
            if gap > max_gap_seconds:
                close("gap")
            elif speaker is not None and prev_speaker is not None and speaker != prev_speaker:
                close("speaker_change")

        current_ids.append(seg_id)
        current_texts.append(text)
        length += len(text)
        if group_speaker is None:
            group_speaker = speaker

        if _ENDS_SENTENCE.search(text.strip()):
            close("sentence_end")
        elif len(current_ids) >= max_segments or length >= max_characters:
            close("max_length")

        prev_end = end
        prev_speaker = speaker

    close("incomplete")

    return groups
