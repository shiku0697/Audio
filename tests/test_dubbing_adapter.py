"""
Offline checks for app/services/dubbing_adapter.py - the Phase 7 "natural
dubbing adaptation" stage that reshapes an already-accepted translation for
spoken delivery, and the safety net that keeps it from crossing the lines
that phase explicitly forbids (dropped/changed names, numbers, or wild
over/under-compression).

Pure string logic, no Ollama or GPU model involved, so this runs instantly
and should be run on every change.

Run with the project venv:
    D:\\Project\\.venv\\Scripts\\python.exe tests\\test_dubbing_adapter.py
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.dubbing_adapter import (
    _dubbing_adaptation_is_safe,
    _numbers_in,
    _parse_dubbed_text_response,
)


def run():
    failures = []

    def check(label, actual, expected):
        ok = actual == expected
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
        if not ok:
            failures.append(f"{label}: got {actual!r}, expected {expected!r}")

    # --------------------------------------------------------
    # Number extraction
    # --------------------------------------------------------
    print("number extraction:")

    check("plain integers", _numbers_in("I have 3 apples and 10 oranges"), {"3", "10"})
    check("a decimal survives as one token", _numbers_in("It costs $45.99"), {"45.99"})
    check("a date survives as one token", _numbers_in("4 जुलाई 2001"), {"4", "2001"})
    check("no numbers -> empty set", _numbers_in("no digits here"), set())

    # --------------------------------------------------------
    # Safety checks: what a dubbing pass is allowed to do
    # --------------------------------------------------------
    print("safety checks - allowed changes:")

    check(
        "ordinary paraphrasing/shortening within tolerance passes",
        _dubbing_adaptation_is_safe(
            "उसके पास तीन सेब हैं, चार नहीं।",
            "उसके पास तीन सेब हैं।",
        ),
        True,
    )
    check(
        "an identical line always passes",
        _dubbing_adaptation_is_safe("same text", "same text"),
        True,
    )

    print("safety checks - forbidden changes are rejected:")

    check(
        "wild over-compression (gutting the line) is rejected",
        _dubbing_adaptation_is_safe(
            "हर बार जब आप में से कोई सब्सक्राइब करता है मैं एक पैसा दान करूँगा",
            "हाँ",
        ),
        False,
    )
    check(
        "wild expansion (padding the line out) is rejected",
        _dubbing_adaptation_is_safe(
            "हाँ",
            "हाँ यह सच में बहुत ही दिलचस्प और महत्वपूर्ण बात है जो मैं आपको बताना चाहता हूँ",
        ),
        False,
    )
    check(
        "a dropped number is rejected",
        _dubbing_adaptation_is_safe("उसके पास 3 सेब हैं।", "उसके पास सेब हैं।"),
        False,
    )
    check(
        "a changed number is rejected",
        _dubbing_adaptation_is_safe("उसके पास 3 सेब हैं।", "उसके पास 5 सेब हैं।"),
        False,
    )
    check(
        "a foreign script leak is rejected",
        _dubbing_adaptation_is_safe("यह एक वाक्य है।", "यह एक дonoगा है।", target_language_code="hi"),
        False,
    )
    check(
        "no target_language_code means the script check is skipped, not crashed on",
        _dubbing_adaptation_is_safe("यह एक वाक्य है।", "यह एक дonoगा है।", target_language_code=None),
        True,
    )

    print("safety checks - protected names:")

    check(
        "a dropped protected name (original spelling) is rejected",
        _dubbing_adaptation_is_safe(
            "Sarah ने कहा कि वह आएगी।", "उसने कहा कि वह आएगी।",
            protected_terms=["Sarah"],
        ),
        False,
    )
    check(
        "a dropped protected name (transliterated rendering) is rejected",
        _dubbing_adaptation_is_safe(
            "फेस्टेबल्स बहुत अच्छा है।", "यह बहुत अच्छा है।",
            protected_terms=["Feastables"], term_renderings={"Feastables": "फेस्टेबल्स"},
        ),
        False,
    )
    check(
        "a kept protected name passes",
        _dubbing_adaptation_is_safe(
            "फेस्टेबल्स बहुत अच्छा है।", "फेस्टेबल्स अच्छा है।",
            protected_terms=["Feastables"], term_renderings={"Feastables": "फेस्टेबल्स"},
        ),
        True,
    )
    check(
        "a protected name never in the translation to begin with doesn't block anything",
        _dubbing_adaptation_is_safe(
            "यह एक वाक्य है।", "यह वाक्य है।",
            protected_terms=["Sarah"],
        ),
        True,
    )

    # --------------------------------------------------------
    # Response parsing
    # --------------------------------------------------------
    print("dubbed-text response parsing:")

    check(
        "clean JSON parses as-is",
        _parse_dubbed_text_response('{"dubbed_text": "एक सब्सक्राइबर का मूल्य!"}', "draft"),
        "एक सब्सक्राइबर का मूल्य!",
    )
    check(
        "JSON wrapped in a markdown code fence is unwrapped",
        _parse_dubbed_text_response('```json\n{"dubbed_text": "फिक्स्ड"}\n```', "draft"),
        "फिक्स्ड",
    )
    check(
        "JSON with surrounding commentary is still extracted",
        _parse_dubbed_text_response('Here you go:\n{"dubbed_text": "फिक्स्ड"}\nEnjoy!', "draft"),
        "फिक्स्ड",
    )
    check(
        "an empty dubbed_text field falls back to the accepted translation",
        _parse_dubbed_text_response('{"dubbed_text": ""}', "draft"),
        "draft",
    )
    check(
        "malformed JSON (unescaped inner quote) falls back to the translation, "
        "not the leftover JSON syntax - the same bug class fixed in "
        "translation_service._parse_refinement_response",
        _parse_dubbed_text_response('{"dubbed_text": "a "quoted" word breaks this"}', "draft"),
        "draft",
    )
    check(
        "plain text with no JSON at all is used as a plausible answer",
        _parse_dubbed_text_response("यही सही जवाब है", "draft"),
        "यही सही जवाब है",
    )
    check(
        "an empty response falls back to the translation",
        _parse_dubbed_text_response("   ", "draft"),
        "draft",
    )

    print()
    print("=" * 60)

    if failures:
        print(f"FAILED ({len(failures)} assertion(s)):")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)

    print("PASSED - number extraction, dubbing safety checks, and response parsing behave")


if __name__ == "__main__":
    run()
