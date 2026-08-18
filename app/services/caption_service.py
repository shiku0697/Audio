"""
Caption tracks: what a job's subtitles say, in every language it was asked
for, independent of the language it is dubbed in.

A dub can only be in a language the app has a voice for. A caption doesn't
need a voice at all, so the caption languages are a separate, much longer
list (see translation_service.CAPTION_LANGUAGES) and a separate choice: dub
in Hindi and caption in Japanese, caption in the original English alongside
the dub, or ship one video with sidecar subtitles in eight languages.

Two of the tracks are never stored, because they already exist elsewhere in
the job and storing them would let them drift:

  the dub's own language  -> each segment's translated_text, so a caption
                             follows a hand-edited line the moment it's saved
  the original language   -> each segment's original_text

Everything else is translated from the original transcript (not from the
dub - translating a translation compounds its mistakes) and cached in
state["caption_tracks"].
"""

from pathlib import Path
from typing import Optional

from app.services import translation_service
from app.services.subtitle_service import build_srt, build_vtt


def available_languages(state: dict) -> list[str]:
    """Every language this job can caption in: whatever the MT engine
    covers, plus the two that need no translating."""

    codes = set(translation_service.CAPTION_LANGUAGES)
    codes.add(state.get("target_language_code"))
    codes.add(state.get("source_language_code") or "en")

    return [code for code in translation_service.CAPTION_LANGUAGES if code in codes]


def is_derived(state: dict, language_code: str) -> bool:
    """True for the two tracks that are read straight off the segments."""

    return language_code in (
        state.get("target_language_code"),
        state.get("source_language_code") or "en",
    )


def caption_texts(state: dict, language_code: str) -> Optional[list[str]]:
    """This track's line-by-line text, or None if the job doesn't have it."""

    segments = state["segments"]

    if language_code == state.get("target_language_code"):
        return [segment.get("translated_text") or "" for segment in segments]

    if language_code == (state.get("source_language_code") or "en"):
        return [segment.get("original_text") or "" for segment in segments]

    track = (state.get("caption_tracks") or {}).get(language_code)

    if track is None:
        return None

    # Stored tracks are aligned with the segment list they were made from;
    # a job whose segments changed length would otherwise silently
    # mis-caption, so a stale track is treated as missing.
    return track if len(track) == len(segments) else None


def selected_languages(state: dict) -> list[str]:
    """The caption languages this job is set to produce. Jobs from before
    caption languages existed fall back to the dub's own language when they
    had captions turned on at all."""

    languages = state.get("caption_languages")

    if languages is None:
        return [state["target_language_code"]] if state.get("burn_captions") else []

    return [code for code in languages if code]


def burn_language(state: dict) -> Optional[str]:
    """Which track gets burned into the picture, if any. Only one can be -
    there is one picture."""

    code = state.get("burn_caption_language")

    if code is None and state.get("burn_captions"):
        # Older jobs only ever burned in the dub's own language.
        code = state.get("target_language_code")

    return code if code and code in selected_languages(state) else None


def ensure_tracks(state: dict, languages: list[str]) -> list[str]:
    """Translate whichever of these languages the job doesn't have yet, and
    forget the ones no longer asked for.

    Returns a list of human-readable warnings - a language the engine can't
    reach is dropped from the selection and reported, rather than failing
    the whole request and losing the languages that did work."""

    warnings: list[str] = []
    tracks = state.setdefault("caption_tracks", {})
    originals = [segment.get("original_text") or "" for segment in state["segments"]]
    source_language = state.get("source_language_code") or "en"

    # Names were resolved once when the job was drafted (an LLM call); every
    # caption language reuses that answer rather than paying for it again.
    protected_terms = set(state.get("protected_terms") or [])
    kept: list[str] = []

    for code in languages:
        if code in kept:
            continue

        if is_derived(state, code) or caption_texts(state, code) is not None:
            kept.append(code)
            continue

        name = translation_service.language_name(code)
        print(f"Captions: translating {len(originals)} lines into {name}...")

        try:
            tracks[code] = translation_service.translate_lines(
                originals, code,
                source_language_code=source_language,
                protected_terms=protected_terms,
            )
            kept.append(code)
        except (ValueError, RuntimeError) as exc:
            print(f"  caption track for {name} failed: {exc}")
            warnings.append(f"Captions in {name} could not be generated: {exc}")

    # Anything deselected stops being carried around in the job file.
    for code in list(tracks):
        if code not in kept:
            tracks.pop(code, None)

    state["caption_languages"] = kept

    if state.get("burn_caption_language") not in kept:
        state["burn_caption_language"] = None

    state["burn_captions"] = state.get("burn_caption_language") is not None

    return warnings


def write_caption_files(state: dict, out_dir: Path, output_duration: float) -> dict[str, dict[str, str]]:
    """Write .srt and .vtt for every selected language into out_dir.

    Both formats every time: the .srt is what ffmpeg burns in and what
    editing tools import, the .vtt is what the review player can show over
    the video without re-encoding anything."""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, dict[str, str]] = {}

    for code in selected_languages(state):
        texts = caption_texts(state, code)

        if texts is None:
            continue

        srt = build_srt(state["segments"], out_dir / f"captions_{code}.srt", output_duration, texts)
        vtt = build_vtt(state["segments"], out_dir / f"captions_{code}.vtt", output_duration, texts)

        written[code] = {"srt": str(srt), "vtt": str(vtt)}

    return written
