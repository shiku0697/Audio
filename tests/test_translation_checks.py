"""
Offline checks for the translation quality machinery in
app/services/translation_service.py - proper-noun collection and the three
signals behind looks_mismatched().

Deliberately separate from test_translation_service.py, which calls the real
Ollama and takes minutes. Everything here is pure string logic and runs
instantly, so it can be run on every change.

The examples are real failures observed on actual Hindi jobs, kept as
regression cases:
  - "s'mores" translated as "spoons"          (semantic hallucination)
  - "penny" rendered with Latin letters fused
    into Devanagari                            (script leak)
  - "Feastables" translated as "festival"      (brand name treated as a word)
  - a correctly transliterated "Feastables"
    scored as a total mismatch                 (false alarm this must not raise)
  - "Sarah" transliterated as "सारा हेनrik",
    inventing a surname not in the source       (invented content + script leak)
  - "I did not say he was going to leave" ->
    back-translated as "He is going to leave",
    scoring a near-perfect semantic overlap     (negation dropped, invisible
                                                  to the overlap check alone)
  - a refinement response with an unescaped
    quote inside a JSON string value, breaking
    the whole object - the leftover JSON syntax
    must not be used as the "translation"        (malformed structured output)

Run with the project venv:
    D:\\Project\\.venv\\Scripts\\python.exe tests\\test_translation_checks.py
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.translation_service import (
    _has_negation,
    _is_valid_transliteration,
    _language_profile_block,
    _parse_quality_response,
    _parse_refinement_response,
    collect_proper_nouns,
    group_sentence_spans,
    looks_mismatched,
    parse_glossary,
    split_translation,
)


TRANSCRIPT = [
    "Every single time one of you subscribes, I will donate a penny to Team Water.",
    "Let's make a giant s'more.",
    "Feastables.",
    "Fluffy.",
    "I love my new Feastables bar.",
    "Now how do I take a bite?",
]


def run():
    failures = []

    def check(label, actual, expected):
        ok = actual == expected
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
        if not ok:
            failures.append(f"{label}: got {actual!r}, expected {expected!r}")

    # --------------------------------------------------------
    # Proper nouns, gathered across the whole transcript
    # --------------------------------------------------------
    print("proper-noun collection:")
    names = collect_proper_nouns(TRANSCRIPT)

    # "Feastables." is sentence-initial on its own line and proves nothing
    # there; the mid-sentence use in another segment is what protects it.
    check("brand name seen mid-sentence elsewhere is protected", "Feastables" in names, True)
    check("multi-word name is protected", {"Team", "Water"} <= names, True)
    check("ordinary sentence opener is not protected", "Fluffy" in names, False)
    check("ordinary mid-sentence word is not protected", "bite" in names, False)
    check("bare 'I' is not treated as a name", "I" in names, False)

    # --------------------------------------------------------
    # The four mismatch signals
    # --------------------------------------------------------
    print("mismatch detection:")

    # Semantic: fluent, right script, right length - but wrong meaning.
    check(
        "semantic hallucination is caught",
        looks_mismatched(
            "Why do we eat small s'mores?",
            "चम्मच क्यों छोटे से छोटे होते हैं?",
            "hi",
            "Why are spoons smaller and smaller?",
        ),
        True,
    )

    # Script: Latin letters fused into a Devanagari word.
    check(
        "foreign script leak is caught",
        looks_mismatched("I will donate a penny.", "मैं एक पेनी दonoगा।", "hi", "I will donate a penny."),
        True,
    )

    # Word count: content dropped wholesale.
    check(
        "collapsed translation is caught",
        looks_mismatched(
            "Every single time one of you subscribes, I will donate a penny to Team Water.",
            "हाँ।",
            "hi",
        ),
        True,
    )

    # A good translation must stay quiet, or the flag becomes noise.
    check(
        "faithful translation is not flagged",
        looks_mismatched(
            "Every single time one of you subscribes, I will donate a penny.",
            "हर बार जब आप में से कोई सब्सक्राइब करता है, मैं एक पैसा दान करूँगा।",
            "hi",
            "Every time one of you subscribes, I will donate a penny.",
        ),
        False,
    )

    # Negation: the class of error the semantic-overlap check is
    # structurally blind to, since "not"/"n't" are excluded from it as
    # stopwords - a dropped negation shares almost every content word with
    # the source, so overlap alone scores it a near-perfect match (proven
    # against the live pipeline before this check was added - see the
    # phase 5 report).
    check(
        "a negation dropped in translation is caught (word count and script both look fine)",
        looks_mismatched(
            "I did not say he was going to leave.",
            "मैंने कहा कि वह निश्चित रूप से जाने वाला है अभी",
            None,
            "He is going to leave.",
        ),
        True,
    )
    check(
        "a negation correctly preserved is not flagged for this reason",
        looks_mismatched(
            "I did not say he was going to leave.",
            "मैंने कहा कि वह निश्चित रूप से जाने वाला है अभी",
            None,
            "I did not say he was going to leave.",
        ),
        False,
    )
    check(
        # Real bug caught by this exact test while building the fidelity
        # benchmark: NLLB's back-translation decode inserts a stray space
        # before a contraction ("I didn 't say..."), which a strict "n't"
        # match would read as having no negation at all, false-flagging a
        # correct translation.
        "a tokenizer artifact splitting \"n't\" into \"n 't\" is not a false negation mismatch",
        looks_mismatched(
            "I did not say he was going to leave.",
            "मैंने यह नहीं कहा कि वह जाने वाला है।",
            None,
            "I didn 't say he was going to leave.",
        ),
        False,
    )
    check(
        "a negation invented that wasn't in the source is also caught",
        looks_mismatched(
            "He is going to leave.",
            "किसी तरह का अनुवाद यहाँ पर मौजूद है",
            None,
            "He is not going to leave.",
        ),
        True,
    )

    # --------------------------------------------------------
    # Transliterated names must not read as a meaning mismatch
    # --------------------------------------------------------
    print("protected names excluded from the meaning check:")

    # A correctly transliterated name cannot round-trip to its English
    # spelling, so without the exclusion this scores zero overlap and the
    # correct translation gets flagged.
    check(
        "name-only line is not a false alarm",
        looks_mismatched("Feastables.", "फेस्टेबल्स।", "hi", "Festivals.", ["Feastables"]),
        False,
    )
    check(
        "same line without protection would have been flagged",
        looks_mismatched("Feastables.", "फेस्टेबल्स।", "hi", "Festivals."),
        True,
    )
    check(
        "a real mismatch is still caught around a protected name",
        looks_mismatched(
            "I love my new Feastables bar.",
            "मुझे ट्रेन से यात्रा करना पसंद है।",
            "hi",
            "I enjoy travelling by train.",
            ["Feastables"],
        ),
        True,
    )

    # --------------------------------------------------------
    # Degrading without a back-translation
    # --------------------------------------------------------
    print("without a back-translation (Ollama unavailable):")

    check(
        "still catches a script leak",
        looks_mismatched("I will donate a penny.", "मैं एक पेनी दonoगा।", "hi", None),
        True,
    )
    check(
        "does not invent a meaning failure it cannot see",
        looks_mismatched("Why do we eat small s'mores?", "चम्मच क्यों छोटे होते हैं?", "hi", None),
        False,
    )

    # --------------------------------------------------------
    # Sentences Whisper split across segments
    # --------------------------------------------------------
    print("sentence grouping:")

    # Taken verbatim from a real job, where translating the first fragment
    # alone produced something that meant roughly "each time to you someone
    # in comparison to being subscribed".
    split_transcript = [
        "Every single time one of you subscribes,",
        "I will donate a penny to Team Water.",
        "Oh, God.",
        "And this is how much water they get",
        "if 50 of you subscribe.",
    ]

    check(
        "fragments are grouped with the line that finishes them",
        group_sentence_spans(split_transcript),
        [[0, 1], [2], [3, 4]],
    )
    check(
        "a run with no full stop in it is still capped",
        len(group_sentence_spans(["and then", "and then", "and then", "and then", "and then"], max_segments=2)),
        3,
    )

    print("dividing one translation back across its segments:")

    check(
        "split lands on word boundaries, in proportion to the source",
        split_translation("a b c d e f", [10, 10, 10]),
        ["a b", "c d", "e f"],
    )
    check(
        "a translation too short to divide is refused rather than emptied",
        split_translation("one", [3, 3]),
        None,
    )
    check(
        "a space-less script is divided by character instead",
        split_translation("短句测试内容这里", [4, 4]),
        ["短句测试", "内容这里"],
    )

    print("name transliteration validation:")

    check(
        "a plain respelling is accepted",
        _is_valid_transliteration("John", "जॉन", "hi"),
        True,
    )
    check(
        "an invented extra word is rejected (the observed 'Sarah' -> surname case)",
        _is_valid_transliteration("Sarah", "सारा हेनrik", "hi"),
        False,
    )
    check(
        "a multi-word name may still get a multi-word rendering",
        _is_valid_transliteration("Team Water", "टीम वाटर", "hi"),
        True,
    )
    check(
        "a multi-word name gaining yet another word is still rejected",
        _is_valid_transliteration("Team Water", "टीम वाटर एक्स्ट्रा", "hi"),
        False,
    )
    check(
        "a script fused within one word is rejected (the observed 'हेनrik' case)",
        _is_valid_transliteration("Sarah", "हेनrik", "hi"),
        False,
    )
    check(
        "a stray third script fused onto a Latin rendering is rejected",
        _is_valid_transliteration("Feastables", "Feestable斯", "hi"),
        False,
    )
    check(
        "an entirely-Latin rendering is allowed for a non-Latin target",
        _is_valid_transliteration("Fluffy", "Fluffee", "hi"),
        True,
    )
    check(
        "with no target language code, only the word-count check applies",
        _is_valid_transliteration("Sarah", "हेनrik", None),
        True,
    )

    print("refinement response parsing:")

    check(
        "clean JSON parses as-is",
        _parse_refinement_response(
            '{"translation": "फिक्स्ड", "changes_made": true, "issues_found": ["wrong tense"]}',
            "draft",
        ),
        {"translation": "फिक्स्ड", "changes_made": True, "issues_found": ["wrong tense"]},
    )
    check(
        "JSON wrapped in a markdown code fence is unwrapped",
        _parse_refinement_response(
            '```json\n{"translation": "फिक्स्ड", "changes_made": false, "issues_found": []}\n```',
            "draft",
        ),
        {"translation": "फिक्स्ड", "changes_made": False, "issues_found": []},
    )
    check(
        "JSON with a preamble/trailing text is still extracted",
        _parse_refinement_response(
            'Sure, here is the result:\n{"translation": "फिक्स्ड", "changes_made": true, "issues_found": []}\nHope that helps!',
            "draft",
        ),
        {"translation": "फिक्स्ड", "changes_made": True, "issues_found": []},
    )
    check(
        "missing changes_made is inferred from whether the text actually changed",
        _parse_refinement_response('{"translation": "फिक्स्ड"}', "draft"),
        {"translation": "फिक्स्ड", "changes_made": True, "issues_found": []},
    )
    check(
        "missing changes_made, translation equals the draft -> False",
        _parse_refinement_response('{"translation": "draft"}', "draft"),
        {"translation": "draft", "changes_made": False, "issues_found": []},
    )
    check(
        "missing issues_found defaults to an empty list",
        _parse_refinement_response('{"translation": "फिक्स्ड", "changes_made": true}', "draft"),
        {"translation": "फिक्स्ड", "changes_made": True, "issues_found": []},
    )
    check(
        "non-string issues are coerced to strings",
        _parse_refinement_response('{"translation": "x", "issues_found": [1, "two"]}', "draft").get("issues_found"),
        ["1", "two"],
    )
    check(
        "non-JSON response falls back to the raw text as the translation",
        _parse_refinement_response("बस यही सही अनुवाद है", "draft"),
        {"translation": "बस यही सही अनुवाद है", "changes_made": True, "issues_found": []},
    )
    check(
        "an empty response falls back to keeping the draft",
        _parse_refinement_response("   ", "draft"),
        {"translation": "draft", "changes_made": False, "issues_found": []},
    )
    check(
        "JSON with an empty translation field falls back to keeping the draft",
        _parse_refinement_response('{"translation": ""}', "draft"),
        {"translation": "draft", "changes_made": False, "issues_found": []},
    )
    check(
        "malformed JSON (an unescaped quote inside a string value) keeps the "
        "draft rather than leaking JSON syntax as the translation - the "
        "real bug observed: an issues_found entry quoted a Hindi word "
        "in-line without escaping the inner quotes",
        _parse_refinement_response(
            '{"translation": "फिक्स्ड अनुवाद", "changes_made": true, '
            '"issues_found": [""कि" was added to make the sentence flow more naturally."]}',
            "draft",
        ),
        {"translation": "draft", "changes_made": False, "issues_found": []},
    )

    print("structured QA response parsing:")

    check(
        "a clean, complete result parses as-is",
        _parse_quality_response(
            '{"passed": true, "score": 95, "meaning_preserved": true, '
            '"missing_information": [], "added_information": [], "wrong_names": [], '
            '"wrong_numbers": [], "wrong_terms": [], "wrong_negation": false, '
            '"naturalness_score": 90, "reason": ""}'
        ),
        {
            "passed": True, "score": 95, "meaning_preserved": True,
            "missing_information": [], "added_information": [], "wrong_names": [],
            "wrong_numbers": [], "wrong_terms": [], "wrong_negation": False,
            "naturalness_score": 90, "reason": "",
        },
    )
    check(
        "a failing result with populated issue lists parses correctly",
        _parse_quality_response(
            '{"passed": false, "score": 20, "wrong_negation": true, '
            '"missing_information": ["the reason for the delay"], '
            '"reason": "negation dropped"}'
        )["missing_information"],
        ["the reason for the delay"],
    )
    check(
        "a JSON object wrapped in a markdown code fence is unwrapped",
        _parse_quality_response('```json\n{"passed": true, "score": 100}\n```')["passed"],
        True,
    )
    check(
        "a JSON object with surrounding commentary is still extracted",
        _parse_quality_response('Here is my assessment:\n{"passed": true, "score": 88}\nDone.')["score"],
        88,
    )
    check(
        "missing fields fall back to safe defaults rather than raising",
        _parse_quality_response('{"passed": true}'),
        {
            "passed": True, "score": 100, "meaning_preserved": True,
            "missing_information": [], "added_information": [], "wrong_names": [],
            "wrong_numbers": [], "wrong_terms": [], "wrong_negation": False,
            "naturalness_score": 100, "reason": "",
        },
    )
    check(
        "a failed result with no score defaults score to 0, not 100",
        _parse_quality_response('{"passed": false}')["score"],
        0,
    )
    check(
        "a quoted numeric score string is still parsed as a number",
        _parse_quality_response('{"passed": true, "score": "72"}')["score"],
        72,
    )
    check(
        "an out-of-range score is clamped into 0-100",
        _parse_quality_response('{"passed": true, "score": 150}')["score"],
        100,
    )
    check(
        "non-string entries in an issue list are coerced to strings",
        _parse_quality_response('{"passed": false, "wrong_numbers": [42, "50 vs 45"]}')["wrong_numbers"],
        ["42", "50 vs 45"],
    )

    for bad_response, label in [
        ("not json at all, just prose", "no JSON object present"),
        ("{not valid json}", "a JSON-shaped but unparseable object"),
        ("[1, 2, 3]", "valid JSON that isn't an object"),
    ]:
        raised = False
        try:
            _parse_quality_response(bad_response)
        except RuntimeError:
            raised = True
        check(f"raises RuntimeError rather than fabricating a result: {label}", raised, True)

    print("language profiles (phase 8):")

    check(
        "a language with a profile gets a non-empty instruction block",
        len(_language_profile_block("hi").strip()) > 0,
        True,
    )
    check(
        "the Hindi profile mentions the loanword allowance, not just 'be natural'",
        "English" in _language_profile_block("hi"),
        True,
    )
    for code in ("kn", "ta", "te"):
        check(f"'{code}' has a profile too", len(_language_profile_block(code).strip()) > 0, True)
    check(
        "a supported dub language with no authored profile (e.g. Russian) "
        "gets no extra instruction, not a guessed-at one",
        _language_profile_block("ru"),
        "",
    )
    check("an unknown/unsupported code degrades to no instruction", _language_profile_block("xx"), "")
    check("None degrades to no instruction rather than raising", _language_profile_block(None), "")

    print("glossary parsing:")
    check(
        "a term with a spelling, and one without",
        parse_glossary("Feastables = फेस्टेबल्स\nGen Z\n\n# a comment"),
        {"Feastables": "फेस्टेबल्स", "Gen Z": ""},
    )

    print()
    print("=" * 60)

    if failures:
        print(f"FAILED ({len(failures)} assertion(s)):")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)

    print(f"PASSED - proper nouns, all three mismatch signals, sentence grouping and the glossary behave")


if __name__ == "__main__":
    run()
