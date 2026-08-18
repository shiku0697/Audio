"""
Offline checks for app/services/dialogue_service.py - grouping segments into
dialogue units ahead of translation.

Pure string/arithmetic logic, no Ollama or GPU model involved, so this runs
instantly and should be run on every change.

Run with the project venv:
    D:\\Project\\.venv\\Scripts\\python.exe tests\\test_dialogue_service.py
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.dialogue_service import build_dialogue_groups


def seg(id, start, end, text, speaker=None):
    return {"id": id, "start": start, "end": end, "text": text, "speaker": speaker}


def run():
    failures = []

    def check(label, actual, expected):
        ok = actual == expected
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
        if not ok:
            failures.append(f"{label}: got {actual!r}, expected {expected!r}")

    # --------------------------------------------------------
    # Short sentence: one segment, already complete
    # --------------------------------------------------------
    print("short sentence:")
    groups = build_dialogue_groups([seg(0, 0.0, 1.0, "Hi.")])
    check("one group", len(groups), 1)
    check("group has the one segment id", groups[0].source_segment_ids, [0])
    check("source text preserved", groups[0].source_text, "Hi.")
    check("timestamps preserved", (groups[0].start, groups[0].end), (0.0, 1.0))
    check("closes on sentence end", groups[0].confidence, "sentence_end")

    # --------------------------------------------------------
    # Sentence split into 2 segments
    # --------------------------------------------------------
    print("sentence split into 2 segments:")
    segments = [
        seg(0, 0.0, 1.0, "I thought"),
        seg(1, 1.0, 2.0, "you knew about this."),
    ]
    groups = build_dialogue_groups(segments)
    check("one group", len(groups), 1)
    check("both segment ids kept, in order", groups[0].source_segment_ids, [0, 1])
    check("joined source text", groups[0].source_text, "I thought you knew about this.")
    check("start is the first segment's start", groups[0].start, 0.0)
    check("end is the last segment's end", groups[0].end, 2.0)

    # --------------------------------------------------------
    # Sentence split into 3+ segments
    # --------------------------------------------------------
    print("sentence split into 3+ segments:")
    segments = [
        seg(0, 0.0, 0.5, "Every single time"),
        seg(1, 0.5, 1.0, "one of you"),
        seg(2, 1.0, 1.8, "subscribes."),
    ]
    groups = build_dialogue_groups(segments)
    check("one group of 3", len(groups), 1)
    check("all three ids kept", groups[0].source_segment_ids, [0, 1, 2])

    # --------------------------------------------------------
    # Two consecutive sentences
    # --------------------------------------------------------
    print("two consecutive sentences:")
    segments = [
        seg(0, 0.0, 1.0, "I thought you knew."),
        seg(1, 1.1, 2.0, "Now how do I take a bite?"),
    ]
    groups = build_dialogue_groups(segments)
    check("two separate groups", len(groups), 2)
    check("first group is segment 0", groups[0].source_segment_ids, [0])
    check("second group is segment 1", groups[1].source_segment_ids, [1])

    # --------------------------------------------------------
    # Speaker change breaks a group even without punctuation
    # --------------------------------------------------------
    print("speaker change:")
    segments = [
        seg(0, 0.0, 1.0, "I thought", speaker="A"),
        seg(1, 1.0, 2.0, "you knew about this", speaker="B"),
    ]
    groups = build_dialogue_groups(segments)
    check("speaker change forces a break", len(groups), 2)
    check("break reason recorded on the closed group", groups[0].confidence, "speaker_change")
    check("first group keeps its speaker", groups[0].speaker, "A")
    check("second group keeps its speaker", groups[1].speaker, "B")

    # Same text, same speaker throughout - must NOT break just because a
    # speaker label happens to be present.
    segments_same_speaker = [
        seg(0, 0.0, 1.0, "I thought", speaker="A"),
        seg(1, 1.0, 2.0, "you knew about this.", speaker="A"),
    ]
    groups_same = build_dialogue_groups(segments_same_speaker)
    check("same speaker throughout stays one group", len(groups_same), 1)

    # --------------------------------------------------------
    # Long pause breaks a group even without punctuation
    # --------------------------------------------------------
    print("long pause:")
    segments = [
        seg(0, 0.0, 1.0, "I thought"),
        seg(1, 3.5, 4.5, "you knew about this"),  # 2.5s gap
    ]
    groups = build_dialogue_groups(segments, max_gap_seconds=1.0)
    check("long pause forces a break", len(groups), 2)
    check("break reason recorded", groups[0].confidence, "gap")

    # A short pause must not break an unfinished sentence.
    segments_short_gap = [
        seg(0, 0.0, 1.0, "I thought"),
        seg(1, 1.3, 2.3, "you knew about this."),  # 0.3s gap
    ]
    groups_short = build_dialogue_groups(segments_short_gap, max_gap_seconds=1.0)
    check("short pause does not break", len(groups_short), 1)

    # --------------------------------------------------------
    # Punctuation variants, including Devanagari danda
    # --------------------------------------------------------
    print("punctuation variants:")
    for punct in [".", "!", "?", "।"]:
        groups = build_dialogue_groups([seg(0, 0.0, 1.0, f"Ready{punct}")])
        check(f"'{punct}' closes the group", len(groups), 1)
        check(f"'{punct}' recorded as sentence_end", groups[0].confidence, "sentence_end")

    # --------------------------------------------------------
    # Very short dialogue
    # --------------------------------------------------------
    print("very short dialogue:")
    groups = build_dialogue_groups([seg(0, 0.0, 0.3, "No.")])
    check("single short line makes its own group", len(groups), 1)
    check("text preserved exactly", groups[0].source_text, "No.")

    # --------------------------------------------------------
    # An unpunctuated run is still capped by length
    # --------------------------------------------------------
    print("unpunctuated run capped by max_segments:")
    segments = [seg(i, float(i), float(i) + 0.5, "and then") for i in range(5)]
    groups = build_dialogue_groups(segments, max_segments=2)
    check("5 fragments capped into 3 groups of <=2", len(groups), 3)
    check("every group respects the cap", all(len(g.source_segment_ids) <= 2 for g in groups), True)
    check("trailing group marked incomplete", groups[-1].confidence, "incomplete")

    print("unpunctuated run capped by max_characters:")
    segments = [seg(i, float(i), float(i) + 0.5, "word") for i in range(10)]
    groups = build_dialogue_groups(segments, max_segments=100, max_characters=10)
    check("length cap keeps groups small", all(len(g.source_text) <= 14 for g in groups), True)

    # --------------------------------------------------------
    # No speaker/timing info at all behaves like the punctuation-only path
    # --------------------------------------------------------
    print("no speaker or timing info (defaults):")
    groups = build_dialogue_groups([
        {"id": 0, "text": "I thought"},
        {"id": 1, "text": "you knew about this."},
    ])
    check("groups fine with missing start/end/speaker", len(groups), 1)
    check("ids still preserved", groups[0].source_segment_ids, [0, 1])

    # --------------------------------------------------------
    # Custom segment ids (not list positions) survive grouping
    # --------------------------------------------------------
    print("custom segment ids:")
    segments = [
        seg("seg-a", 0.0, 1.0, "I thought"),
        seg("seg-b", 1.0, 2.0, "you knew about this."),
    ]
    groups = build_dialogue_groups(segments)
    check("original ids kept, not re-numbered", groups[0].source_segment_ids, ["seg-a", "seg-b"])
    check("group_id is a separate sequential index", groups[0].group_id, 0)

    print()
    print("=" * 60)

    if failures:
        print(f"FAILED ({len(failures)} assertion(s)):")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)

    print("PASSED - dialogue grouping (punctuation, gap, speaker, caps, ids/timestamps) behaves")


if __name__ == "__main__":
    run()
