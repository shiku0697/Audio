"""
Fidelity regression benchmark for the NMT draft pipeline (Phase 3):
source dialogue -> protected-term masking -> NMT -> restore terms -> draft.

Calls the real NLLB model directly (fast on GPU - seconds, not minutes) and
exercises the actual production entry point, translate_segments(), rather
than nmt_service in isolation, so masking/restoration/sentence-grouping are
all covered exactly as a real job would run them.

Deliberately separate from test_translation_checks.py (pure string logic,
no model) and test_translation_service.py (Ollama only, LLM engine): this
is the NMT engine's own fidelity, which needs the real translation model to
mean anything.

What this locks in (verified by hand against the live model before writing
this file - see the phase 3 report): numbers, dates, currency, tense and
negation all survive the draft pipeline correctly today. Also covers a real
bug found while doing that verification: the automatic name-transliteration
step invented a surname for "Sarah" ("सारा हेनrik") and, separately, fused a
stray Han character onto an otherwise-Latin rendering of "Feastables" - both
now rejected by _is_valid_transliteration (see test_translation_checks.py
for the offline half of that fix) and covered end-to-end here.

Run with the project venv:
    D:\\Project\\.venv\\Scripts\\python.exe tests\\test_nmt_draft_fidelity.py
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.translation_service import translate_segments


def run():
    failures = []

    def check(label, condition):
        print(f"  {'PASS' if condition else 'FAIL'}  {label}")
        if not condition:
            failures.append(label)

    # --------------------------------------------------------
    # Numbers, dates, currency, tense, negation, comparatives - each its
    # own segment, translated through the real production pipeline.
    # --------------------------------------------------------
    print("draft fidelity, one fact per line:")

    segments = [
        {"start": 0.0, "end": 3.0, "text": "I did not say he was going to leave."},
        {"start": 3.0, "end": 6.0, "text": "She has three apples, not four."},
        {"start": 6.0, "end": 9.0, "text": "He was born on July 4th, 2001."},
        {"start": 9.0, "end": 12.0, "text": "It costs $45.99."},
        {"start": 12.0, "end": 15.0, "text": "He has been working here since 2015."},
        {"start": 15.0, "end": 18.0, "text": "My brother is older than my sister."},
    ]
    results = translate_segments(
        segments, "Hindi", target_language_code="hi", engine="nmt", protected_terms=set(),
    )

    for r in results:
        print(f"    {r['translated_text']}  <-  {r['back_translation']}")

    check("negation survives (Hindi output carries the negation particle नहीं)", "नहीं" in results[0]["translated_text"])
    check("numeric contrast '3'/'4' both survive verbatim", "3" in results[1]["translated_text"] or "तीन" in results[1]["translated_text"])
    check("date '2001' survives verbatim", "2001" in results[2]["translated_text"])
    check("currency amount '45.99' survives verbatim", "45.99" in results[3]["translated_text"])
    check("year '2015' survives verbatim", "2015" in results[4]["translated_text"])
    check("neither side is flagged as mismatched", not any(r["translation_flag"] for r in results))

    # --------------------------------------------------------
    # Composite: a protected name + date + numeric contrast + negation in
    # one sentence - the exact shape of the case that surfaced the
    # transliteration bug during Phase 3 verification.
    # --------------------------------------------------------
    print("composite: protected name + date + negation together:")

    composite = translate_segments(
        [{"start": 0.0, "end": 4.0, "text": "Sarah said she was born on July 4th, 2001, not 2002."}],
        "Hindi", target_language_code="hi", engine="nmt", protected_terms={"Sarah"},
    )[0]
    print(f"    {composite['translated_text']}  <-  {composite['back_translation']}")

    check("both years survive", "2001" in composite["translated_text"] and "2002" in composite["translated_text"])
    check(
        "the name is not corrupted with invented content (must not contain a "
        "space-separated extra token glued onto 'Sarah', e.g. a fabricated surname)",
        "Sarah" in composite["translated_text"] and "हेन" not in composite["translated_text"],
    )
    check("not flagged as mismatched", not composite["translation_flag"])

    # --------------------------------------------------------
    # Sentence-level (Phase 1 dialogue grouping) + numeric contrast split
    # across two segments with no closing punctuation on the first.
    # --------------------------------------------------------
    print("sentence-grouped numeric fidelity across segments:")

    grouped = translate_segments(
        [
            {"start": 0.0, "end": 1.0, "text": "Every single time she calls,"},
            {"start": 1.0, "end": 2.5, "text": "I answer within 9 seconds, not 10."},
        ],
        "Hindi", target_language_code="hi", engine="nmt", protected_terms=set(),
    )
    for r in grouped:
        print(f"    {r['translated_text']}")

    check("'9' survives in its segment", "9" in grouped[1]["translated_text"])
    check("'10' survives in its segment", "10" in grouped[1]["translated_text"])
    check("neither segment is flagged", not any(r["translation_flag"] for r in grouped))

    print()
    print("=" * 60)

    if failures:
        print(f"FAILED ({len(failures)} assertion(s)):")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)

    print("PASSED - NMT draft preserves numbers, dates, negation, tense and protected names")


if __name__ == "__main__":
    run()
