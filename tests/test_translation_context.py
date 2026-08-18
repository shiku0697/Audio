"""
Offline checks for app/services/translation_context.py - the bounded
context window handed to the LLM translation prompt.

Pure string/dataclass logic, no Ollama or GPU model involved, so this runs
instantly and should be run on every change.

Run with the project venv:
    D:\\Project\\.venv\\Scripts\\python.exe tests\\test_translation_context.py
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.translation_context import DialogueUnit, build_context


def run():
    failures = []

    def check(label, actual, expected):
        ok = actual == expected
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
        if not ok:
            failures.append(f"{label}: got {actual!r}, expected {expected!r}")

    # --------------------------------------------------------
    # Window bounding: more history/lookahead than the cap
    # --------------------------------------------------------
    print("bounded window:")

    history = [
        DialogueUnit(text=f"line {i}", translated_text=f"translated {i}")
        for i in range(6)
    ]
    context = build_context(
        source_language="en", target_language="Hindi", current_text="current line",
        previous_units=history, next_texts=[f"next {i}" for i in range(5)],
        max_previous=3, max_next=2,
    )
    check("keeps only the most recent max_previous", len(context.previous_units), 3)
    check("keeps the nearest previous units, not the oldest", [u.text for u in context.previous_units], ["line 3", "line 4", "line 5"])
    check("keeps only the first max_next", len(context.next_units), 2)
    check("keeps the nearest next units", [u.text for u in context.next_units], ["next 0", "next 1"])

    check("zero max_previous keeps no history", len(build_context(
        "en", "Hindi", "x", previous_units=history, max_previous=0,
    ).previous_units), 0)
    check("zero max_next keeps no lookahead", len(build_context(
        "en", "Hindi", "x", next_texts=["a", "b"], max_next=0,
    ).next_units), 0)

    # --------------------------------------------------------
    # Empty context renders no blocks at all
    # --------------------------------------------------------
    print("empty context:")

    empty = build_context("en", "Hindi", "current line")
    check("no video summary -> empty video block", empty.video_context_block(), "")
    check("no neighbours -> empty context block", empty.context_block(), "")

    # --------------------------------------------------------
    # Video summary block
    # --------------------------------------------------------
    print("video summary block:")

    with_summary = build_context("en", "Hindi", "current line", video_summary="A cooking video.")
    check("summary text appears in the block", "A cooking video." in with_summary.video_context_block(), True)
    check("empty string summary stays empty (falsy)", build_context("en", "Hindi", "x", video_summary="").video_context_block(), "")

    # --------------------------------------------------------
    # Neighbour rendering: previous with/without a translation, and next
    # --------------------------------------------------------
    print("neighbour rendering:")

    context = build_context(
        "en", "Hindi", "current line",
        previous_units=[DialogueUnit(text="I thought", translated_text="मैंने सोचा")],
        next_texts=["about this."],
    )
    block = context.context_block()
    check("previous line's source text appears", "I thought" in block, True)
    check("previous line's translation appears", "मैंने सोचा" in block, True)
    check("next line's source text appears", "about this." in block, True)
    check("instructs not to translate the context lines themselves", "not translate these" in block, True)

    # A previous unit with no translation yet (shouldn't normally happen in
    # practice, but must not crash or fabricate one).
    untranslated_prev = build_context(
        "en", "Hindi", "current line",
        previous_units=[DialogueUnit(text="I thought")],
    )
    block2 = untranslated_prev.context_block()
    check("previous line without a translation still renders its source", "I thought" in block2, True)

    # --------------------------------------------------------
    # Everything else round-trips onto the object as given
    # --------------------------------------------------------
    print("structured fields:")

    full = build_context(
        source_language="en", target_language="Hindi", current_text="line",
        glossary={"Feastables": "फेस्टेबल्स"}, protected_terms=["Feastables"],
        speaker="A", tone="casual", duration=3.5,
    )
    check("source_language stored", full.source_language, "en")
    check("target_language stored", full.target_language, "Hindi")
    check("current_unit text stored", full.current_unit.text, "line")
    check("current_unit carries the speaker", full.current_unit.speaker, "A")
    check("glossary stored", full.glossary, {"Feastables": "फेस्टेबल्स"})
    check("protected_terms stored", full.protected_terms, ["Feastables"])
    check("speaker stored on the context itself too", full.speaker, "A")
    check("tone stored", full.tone, "casual")
    check("duration stored", full.duration, 3.5)

    # Mutating the caller's dict/list after the call must not affect the
    # built context - build_context should copy, not alias.
    glossary_in = {"A": "a"}
    protected_in = ["A"]
    copied = build_context("en", "Hindi", "x", glossary=glossary_in, protected_terms=protected_in)
    glossary_in["A"] = "changed"
    protected_in.append("B")
    check("glossary is copied, not aliased", copied.glossary, {"A": "a"})
    check("protected_terms is copied, not aliased", copied.protected_terms, ["A"])

    print()
    print("=" * 60)

    if failures:
        print(f"FAILED ({len(failures)} assertion(s)):")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)

    print("PASSED - context window bounding, rendering, and field round-tripping behave")


if __name__ == "__main__":
    run()
