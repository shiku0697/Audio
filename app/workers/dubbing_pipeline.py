"""
End-to-end dubbing pipeline: TRANSCRIPTION -> TRANSLATION -> [edit] -> TTS -> TIMING -> MUX.

Reuses transcription_service.transcribe_video() unmodified. Split into two
phases so a human can edit translated text before TTS/timing/mux run:

  run_draft_pipeline()    transcribe + translate, save state.json (status=draft)
  run_synthesis_pipeline() TTS + timing + mux against state.json's current
                            translated_text per segment (status=synthesized)

Editing a segment's translated_text and re-running run_synthesis_pipeline()
only re-synthesizes/re-times/re-speeds segments whose text actually changed
(tracked via each segment's synthesized_text field) or whose global
modulation/speed setting changed - unedited segments reuse their cached wav
files from work_dir, so iterating on one line's translation stays fast.

run_dubbing_pipeline() is a thin convenience wrapper (draft then synthesize
in one call) kept for the standalone test script.
"""

import json
from pathlib import Path
from typing import Optional

from app.utils.cuda import setup_cuda_dlls

# Load NVIDIA CUDA/cuDNN DLLs before importing transcription services
setup_cuda_dlls()

from app.services.transcription_service import transcribe_video
from app.services.translation_service import (
    translate_segments,
    looks_mismatched,
    back_translate_to_source,
    collect_proper_nouns,
    parse_glossary,
    resolve_protected_terms,
    LANGUAGES,
    DEFAULT_TONE,
    DEFAULT_MODEL as DEFAULT_TRANSLATION_MODEL,
    DEFAULT_ENGINE as DEFAULT_TRANSLATION_ENGINE,
)
from app.services import caption_service
from app.services.tts_service import (
    get_voice,
    VOICE_NAMES,
    synthesize_to_wav,
    get_wav_duration_seconds,
    resolve_modulation,
    DEFAULT_MODULATION_PRESET,
)
from app.services.timing_service import (
    build_segments,
    calculate_available_duration,
    TimingConfig,
)
from app.services.audio_service import (
    change_speed,
    pad_to_duration,
    trim_to_duration,
    extract_audio,
    build_dubbed_track,
    mux_audio_into_video,
    probe_duration_seconds,
    apply_tone_eq,
    normalize_loudness,
    apply_room_effect,
    denoise_background,
    CROP_PRESETS,
    TONE_PRESETS,
    ROOM_PRESETS,
    BACKGROUND_MIX_MODES,
)
from app.services.source_separation_service import separate_vocals_and_background
from app.services.subtitle_service import build_srt, build_vtt
from app.services.voice_clone_service import (
    prepare_reference_clip,
    synthesize_clone_to_wav,
    VOICE_CLONE_SUPPORTED_LANGUAGES,
    XTTS_SAMPLE_RATE,
)
from app.services.voice_match_service import (
    estimate_speaker_pitch_hz,
    pick_voice_name,
    describe_pitch,
)

VOICE_MODES = ["preset", "clone"]


# ============================================================
# STATE FILE
# ============================================================

def _state_path(output_dir: Path) -> Path:
    return Path(output_dir) / "state.json"


def _save_state(output_dir: Path, state: dict) -> dict:
    _state_path(output_dir).write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return state


def load_state(output_dir: Path) -> dict:
    path = _state_path(output_dir)

    if not path.exists():
        raise FileNotFoundError(f"No state.json in {output_dir}")

    return json.loads(path.read_text(encoding="utf-8"))


def update_segment_translation(output_dir: Path, index: int, translated_text: str) -> dict:
    """Edit one segment's translated_text in an existing job's state.json.
    Leaves synthesized_text untouched, so run_synthesis_pipeline can detect
    the mismatch and know to re-synthesize just this segment. Recomputes
    translation_flag against the (possibly hand-fixed) new text."""

    state = load_state(output_dir)
    model = state.get("translation_model") or DEFAULT_TRANSLATION_MODEL

    # Names are gathered from the whole transcript, exactly as during
    # translation, so a hand-edited line is judged against the same
    # protected names the automatic pass used.
    proper_nouns = collect_proper_nouns([s["original_text"] for s in state["segments"]])

    for segment in state["segments"]:
        if segment["index"] == index:
            segment["translated_text"] = translated_text
            # A hand-edited line is exactly what the reviewer wants spoken -
            # any AI-adapted dubbing pacing from before this edit is now
            # stale and must not silently override it (see run_synthesis_
            # pipeline's speech_text, which prefers dubbed_text over
            # translated_text whenever the two differ).
            segment["dubbed_text"] = translated_text
            segment_terms = sorted(t for t in proper_nouns if t in segment["original_text"])

            # Best-effort: the back-translation is only there to inform the
            # flag, while the text is something a human typed by hand. If
            # Ollama is down, the edit still has to be saved - losing
            # someone's correction to an unavailable side-service would be
            # far worse than showing an unchecked line.
            try:
                back_translation = back_translate_to_source(translated_text, model=model)
            except RuntimeError as exc:
                print(f"  segment {index}: skipping back-translation check ({exc})")
                back_translation = None

            segment["back_translation"] = back_translation
            segment["translation_flag"] = looks_mismatched(
                segment["original_text"], translated_text, state.get("target_language_code"),
                back_translation, segment_terms,
            )
            # "auto-retried" describes the automatic pass; once a human has
            # rewritten the line it no longer applies.
            segment["translation_retried"] = False
            _save_state(output_dir, state)
            return segment

    raise IndexError(f"No segment with index {index}")


def update_segment_overrides(
    output_dir: Path,
    index: int,
    pitch_override: Optional[float] = None,
    speed_override: Optional[float] = None,
    room_override: Optional[str] = None,
) -> dict:
    """Per-clip audio tweaks layered on top of the job-level pitch/speed/room
    settings for just this one segment - None means "use the job-level
    setting". Separate from update_segment_translation so editing a clip's
    text never clobbers its overrides (or vice versa)."""

    state = load_state(output_dir)

    for segment in state["segments"]:
        if segment["index"] == index:
            segment["pitch_override"] = pitch_override
            segment["speed_override"] = speed_override
            segment["room_override"] = room_override
            _save_state(output_dir, state)
            return segment

    raise IndexError(f"No segment with index {index}")


def run_retranslate_pipeline(
    output_dir: str,
    target_language_code: str,
    tone: Optional[str] = None,
    translation_model: Optional[str] = None,
    translation_engine: Optional[str] = None,
    remove_filler_words: Optional[bool] = None,
    glossary_text: Optional[str] = None,
    sentence_mode: Optional[bool] = None,
    dubbing_adaptation: Optional[bool] = None,
) -> dict:
    """Re-translate an existing job's already-transcribed segments into a
    different target language (and/or tone), without re-running
    transcription. Resets status to "draft" - the previously synthesized
    video/audio (in a different language) is left on disk but no longer
    reflected as current; the editor will show the source video again
    until /synthesize is called with the new language's voice."""

    output_dir = Path(output_dir)
    state = load_state(output_dir)

    tone = tone or state["tone"]
    translation_model = translation_model or state.get("translation_model") or DEFAULT_TRANSLATION_MODEL
    translation_engine = translation_engine or state.get("translation_engine") or DEFAULT_TRANSLATION_ENGINE
    if remove_filler_words is None:
        remove_filler_words = state.get("remove_filler_words", False)
    if sentence_mode is None:
        sentence_mode = state.get("sentence_mode", True)
    if dubbing_adaptation is None:
        dubbing_adaptation = state.get("dubbing_adaptation", False)
    if glossary_text is None:
        glossary_text = state.get("glossary_text") or ""
    target_language_name = LANGUAGES.get(target_language_code, target_language_code)

    segments_data = [{"start": s["start"], "end": s["end"], "text": s["original_text"]} for s in state["segments"]]

    glossary = parse_glossary(glossary_text)
    glossary_changed = glossary != (state.get("glossary") or {})

    # The glossary decides which words are protected, so a changed one
    # invalidates the stored answer and every caption track built from it.
    if glossary_changed or not state.get("protected_terms"):
        protected_terms = resolve_protected_terms(
            [s["text"] for s in segments_data], model=translation_model, glossary=glossary,
        )
    else:
        protected_terms = set(state["protected_terms"])

    print(f"Re-translating {len(segments_data)} segments -> {target_language_name} (tone={tone}, model={translation_model})...")
    translations = translate_segments(
        segments_data, target_language_name, tone=tone, model=translation_model,
        target_language_code=target_language_code, engine=translation_engine,
        remove_filler_words=remove_filler_words,
        source_language_code=state.get("source_language_code") or "en",
        glossary=glossary,
        sentence_mode=sentence_mode,
        protected_terms=protected_terms,
        dubbing_adaptation=dubbing_adaptation,
    )

    for segment, translation in zip(state["segments"], translations):
        translated_text = translation["translated_text"]
        back_translation = translation["back_translation"]
        segment["translated_text"] = translated_text
        segment["back_translation"] = back_translation
        segment["translation_retried"] = translation["retried"]
        segment["translation_flag"] = translation["translation_flag"]
        segment["attempt_count"] = translation.get("attempt_count")
        segment["engine_used"] = translation.get("engine_used")
        segment["quality_score"] = translation.get("quality_score")
        segment["failure_reasons"] = translation.get("failure_reasons")
        segment["dubbed_text"] = translation.get("dubbed_text") or translated_text
        segment["source_duration"] = translation.get("source_duration")
        segment["target_word_count"] = translation.get("target_word_count")
        segment["estimated_duration"] = translation.get("estimated_duration")
        segment["synthesized_text"] = None
        segment["tts_duration"] = None
        segment["required_speed_factor"] = None
        segment["applied_speed_factor"] = None
        segment["adjusted_duration"] = None
        segment["fits"] = None
        segment["overflow_seconds"] = None
        segment["clamped"] = None
        segment["final_speed_factor"] = None
        segment["final_adjusted_duration"] = None
        segment["final_fits"] = None
        segment["final_overflow_seconds"] = None
        segment["trimmed"] = None

    state["status"] = "draft"
    state["target_language_code"] = target_language_code
    state["target_language_name"] = target_language_name
    state["tone"] = tone
    state["translation_model"] = translation_model
    state["translation_engine"] = translation_engine
    state["remove_filler_words"] = remove_filler_words
    state["dubbing_adaptation"] = dubbing_adaptation
    state["modulation_preset"] = None
    # A voice only speaks its own language, so the previous language's
    # voice can't carry over. The measured speaker pitch does, though - the
    # next synthesis re-matches it against the new language's voices.
    state["voice_name"] = None

    return _save_state(output_dir, state)


# ============================================================
# PHASE 0: TRANSCRIBE ONLY (no target language yet)
#
# For the Studio wizard's upload/trim/resolution step, which no longer
# collects a target language before processing starts. Produces a
# status="transcribed" state - the same shape run_draft_pipeline produces,
# translation-dependent fields simply empty - so run_retranslate_pipeline
# can be pointed at it exactly as it already handles jobs that started with
# run_draft_pipeline. That function already treats a missing setting as
# "use the state's own value or a sensible default" and always ends by
# setting status="draft", which is exactly the transcribed -> draft
# transition this step needs; nothing about it changes here.
# ============================================================

def run_transcribe_pipeline(
    video_path: str,
    output_dir: str,
    source_clip: Optional[dict] = None,
) -> dict:
    """Transcribe only - no translation, no target language required yet.
    Call run_retranslate_pipeline(output_dir, target_language_code, ...)
    once the user has picked one; that call fills in every translation-
    dependent field this leaves empty and moves status to "draft"."""

    video_path = Path(video_path)
    output_dir = Path(output_dir)
    work_dir = output_dir / "work"

    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    print("Transcribing...")
    transcription = transcribe_video(str(video_path), str(output_dir))
    segments_data = transcription["segments_data"]

    if not segments_data:
        raise RuntimeError("Transcription produced no segments")

    source_language_code = transcription.get("language") or "en"

    video_duration = probe_duration_seconds(video_path)
    transcript_segments = build_segments(segments_data)

    segments = []

    for i, segment in enumerate(transcript_segments):
        next_segment = transcript_segments[i + 1] if i + 1 < len(transcript_segments) else None
        available_duration = calculate_available_duration(segment, next_segment, video_duration)

        segments.append({
            "index": i,
            "start": segment.start,
            "end": segment.end,
            "original_text": segment.text,
            # Everything below is filled in by run_retranslate_pipeline the
            # moment a language is chosen - see that function's own
            # per-segment assignments, which this list matches field for
            # field so nothing downstream has to special-case "not
            # translated yet" beyond checking for None.
            "translated_text": None,
            "back_translation": None,
            "translation_flag": None,
            "translation_retried": None,
            "sentence_span": None,
            "attempt_count": None,
            "engine_used": None,
            "quality_score": None,
            "failure_reasons": [],
            "dubbed_text": None,
            "source_duration": None,
            "target_word_count": None,
            "estimated_duration": None,
            "synthesized_text": None,
            "tts_duration": None,
            "target_duration": segment.target_duration,
            "available_duration": available_duration,
            "required_speed_factor": None,
            "applied_speed_factor": None,
            "adjusted_duration": None,
            "fits": None,
            "overflow_seconds": None,
            "clamped": None,
            "final_speed_factor": None,
            "final_adjusted_duration": None,
            "final_fits": None,
            "final_overflow_seconds": None,
            "trimmed": None,
            "pitch_override": None,
            "speed_override": None,
            "room_override": None,
        })

    state = {
        "job_id": output_dir.name,
        "status": "transcribed",
        "video_path": str(video_path),
        "video_duration": video_duration,
        "source_clip": source_clip,
        "source_language_code": source_language_code,
        # Not chosen yet - present (rather than omitted) so a client can
        # render "not picked yet" without a KeyError, and so
        # run_retranslate_pipeline's own state.get(..., default) fallbacks
        # see the same defaults run_draft_pipeline would have started with.
        "target_language_code": None,
        "target_language_name": None,
        "tone": DEFAULT_TONE,
        "translation_model": DEFAULT_TRANSLATION_MODEL,
        "translation_engine": DEFAULT_TRANSLATION_ENGINE,
        "remove_filler_words": False,
        "sentence_mode": True,
        "dubbing_adaptation": False,
        "glossary_text": "",
        "glossary": {},
        "protected_terms": [],
        "modulation_preset": None,
        "speed_multiplier": 1.0,
        "pitch_semitones": 0.0,
        "tone_preset": "neutral",
        "loudness_normalize": True,
        "room_preset": "dry",
        "clean_background_noise": False,
        "background_mix_mode": "flat",
        "voice_mode": "preset",
        "voice_name": None,
        "preserve_background_music": True,
        # Resolution is now fixed once, at the trim/prep step (baked into
        # the clip itself) - this stays "original" so synthesis never
        # crops a second time. Kept only because run_synthesis_pipeline
        # still takes a crop_preset; the Studio UI no longer offers one.
        "crop_preset": "original",
        "trim_end_seconds": None,
        "caption_languages": [],
        "caption_tracks": {},
        "burn_caption_language": None,
        "burn_captions": False,
        "output_duration": video_duration,
        "transcript_path": transcription["transcript_path"],
        "srt_path": transcription["srt_path"],
        "output_video": None,
        "output_video_filename": None,
        "dubbed_track_wav": None,
        "warnings": [],
        "segments": segments,
    }

    return _save_state(output_dir, state)


# ============================================================
# PHASE 1: DRAFT (transcribe + translate)
# ============================================================

def run_draft_pipeline(
    video_path: str,
    output_dir: str,
    target_language_code: str = "ru",
    tone: str = DEFAULT_TONE,
    translation_model: str = DEFAULT_TRANSLATION_MODEL,
    translation_engine: str = DEFAULT_TRANSLATION_ENGINE,
    remove_filler_words: bool = False,
    burn_captions: bool = False,
    caption_languages: Optional[list[str]] = None,
    burn_caption_language: Optional[str] = None,
    glossary_text: str = "",
    sentence_mode: bool = True,
    dubbing_adaptation: bool = False,
    source_clip: Optional[dict] = None,
) -> dict:

    video_path = Path(video_path)
    output_dir = Path(output_dir)
    work_dir = output_dir / "work"

    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    target_language_name = LANGUAGES.get(target_language_code, target_language_code)

    print("Draft 1/2: Transcribing...")
    transcription = transcribe_video(str(video_path), str(output_dir))
    segments_data = transcription["segments_data"]

    if not segments_data:
        raise RuntimeError("Transcription produced no segments")

    # Whisper detects what language was actually spoken. The translator has
    # to be told, or it tags the text as English and translates from the
    # wrong language.
    source_language_code = transcription.get("language") or "en"
    glossary = parse_glossary(glossary_text)

    # Resolved once for the whole job and stored, so re-translating and every
    # extra caption language protect exactly the same names without paying
    # for the classification call again.
    protected_terms = resolve_protected_terms(
        [s["text"] for s in segments_data], model=translation_model, glossary=glossary,
    )

    print(f"Draft 2/2: Translating {len(segments_data)} segments {source_language_code} -> {target_language_name} (tone={tone}, model={translation_model})...")
    translations = translate_segments(
        segments_data, target_language_name, tone=tone, model=translation_model,
        target_language_code=target_language_code, engine=translation_engine,
        remove_filler_words=remove_filler_words,
        source_language_code=source_language_code,
        glossary=glossary,
        sentence_mode=sentence_mode,
        protected_terms=protected_terms,
        dubbing_adaptation=dubbing_adaptation,
    )

    video_duration = probe_duration_seconds(video_path)
    transcript_segments = build_segments(segments_data)

    segments = []

    for i, segment in enumerate(transcript_segments):
        next_segment = transcript_segments[i + 1] if i + 1 < len(transcript_segments) else None
        available_duration = calculate_available_duration(segment, next_segment, video_duration)
        translated_text = translations[i]["translated_text"]
        back_translation = translations[i]["back_translation"]

        segments.append({
            "index": i,
            "start": segment.start,
            "end": segment.end,
            "original_text": segment.text,
            "translated_text": translated_text,
            "back_translation": back_translation,
            "translation_flag": translations[i]["translation_flag"],
            "translation_retried": translations[i]["retried"],
            # [first, last] when this line was translated as part of a
            # sentence spanning several clips, so the editor can show them
            # as one thought rather than as unrelated fragments.
            "sentence_span": translations[i].get("sentence_span"),
            # Phase 6 retry-ladder telemetry (see translate_segments).
            "attempt_count": translations[i].get("attempt_count"),
            "engine_used": translations[i].get("engine_used"),
            "quality_score": translations[i].get("quality_score"),
            "failure_reasons": translations[i].get("failure_reasons"),
            # Phase 7: what TTS actually speaks - equals translated_text
            # unless dubbing adaptation was on and changed something (see
            # dubbing_adapter.adapt_for_dubbing).
            "dubbed_text": translations[i].get("dubbed_text") or translated_text,
            "source_duration": translations[i].get("source_duration"),
            "target_word_count": translations[i].get("target_word_count"),
            "estimated_duration": translations[i].get("estimated_duration"),
            "synthesized_text": None,
            "tts_duration": None,
            "target_duration": segment.target_duration,
            "available_duration": available_duration,
            "required_speed_factor": None,
            "applied_speed_factor": None,
            "adjusted_duration": None,
            "fits": None,
            "overflow_seconds": None,
            "clamped": None,
            "final_speed_factor": None,
            "final_adjusted_duration": None,
            "final_fits": None,
            "final_overflow_seconds": None,
            "trimmed": None,
            "pitch_override": None,
            "speed_override": None,
            "room_override": None,
        })

    state = {
        "job_id": output_dir.name,
        "status": "draft",
        "video_path": str(video_path),
        "video_duration": video_duration,
        # Set when this job's source is a clip cut out of a longer video
        # during preparation (which part of which original, and with what
        # crop). None for a whole file dubbed directly.
        "source_clip": source_clip,
        "source_language_code": source_language_code,
        "target_language_code": target_language_code,
        "target_language_name": target_language_name,
        "tone": tone,
        "translation_model": translation_model,
        "translation_engine": translation_engine,
        "remove_filler_words": remove_filler_words,
        "sentence_mode": sentence_mode,
        "dubbing_adaptation": dubbing_adaptation,
        # As the user typed it (so it can be shown back for editing) and as
        # parsed. Names resolved for this transcript are kept alongside so
        # captions and re-translations protect the same set.
        "glossary_text": glossary_text,
        "glossary": glossary,
        "protected_terms": sorted(protected_terms),
        "modulation_preset": None,
        "speed_multiplier": 1.0,
        "pitch_semitones": 0.0,
        "tone_preset": "neutral",
        "loudness_normalize": True,
        "room_preset": "dry",
        "clean_background_noise": False,
        "background_mix_mode": "flat",
        "voice_mode": "preset",
        # Filled in by the first synthesis, which matches a voice to the
        # original speaker's pitch (see _match_voice_to_speaker). Deliberately
        # no speaker_pitch_hz key yet - its absence is what marks the pitch as
        # not measured for this job.
        "voice_name": None,
        "preserve_background_music": True,
        "crop_preset": "original",
        "trim_end_seconds": None,
        # Captions are their own choice, not a by-product of the dub: a list
        # of languages to produce, and at most one of them burned into the
        # picture. burn_captions stays as the plain on/off the older jobs
        # and the synthesis call already speak.
        "caption_languages": [],
        "caption_tracks": {},
        "burn_caption_language": None,
        "burn_captions": False,
        "output_duration": video_duration,
        "transcript_path": transcription["transcript_path"],
        "srt_path": transcription["srt_path"],
        "output_video": None,
        "output_video_filename": None,
        "dubbed_track_wav": None,
        "warnings": [],
        "segments": segments,
    }

    apply_caption_selection(
        state,
        # No explicit list, but captions asked for, means the dub's own
        # language - which is what "burn captions" meant before caption
        # languages existed.
        caption_languages if caption_languages is not None
        else ([target_language_code] if burn_captions else []),
        burn_caption_language if burn_caption_language is not None
        else (target_language_code if burn_captions else None),
    )

    return _save_state(output_dir, state)


def apply_caption_selection(
    state: dict,
    languages: Optional[list[str]],
    burn_language: Optional[str],
) -> list[str]:
    """Set which languages this job is captioned in, translating any track
    it doesn't have yet, and which one (if any) is burned into the picture.

    Returns warnings for languages that could not be produced; those are
    dropped from the selection rather than failing the whole request."""

    languages = list(languages or [])

    # Burning in a language means producing it, so asking for one that isn't
    # selected selects it rather than being silently ignored.
    if burn_language and burn_language not in languages:
        languages.append(burn_language)

    warnings = caption_service.ensure_tracks(state, languages)

    state["burn_caption_language"] = burn_language if burn_language in state["caption_languages"] else None
    state["burn_captions"] = state["burn_caption_language"] is not None

    return warnings


def update_caption_selection(
    output_dir: Path,
    caption_languages: list[str],
    burn_caption_language: Optional[str] = None,
) -> dict:
    """Set which languages an existing job is captioned in, and persist it -
    the load/apply/save wrapper apply_caption_selection itself doesn't do,
    since that function is also called mid-way through run_draft_pipeline
    before there's a state.json to save yet.

    Independent of the dub's own language (see caption_service's module
    docstring) - callable as soon as a job has been transcribed, which is
    also why this doesn't require status="draft" or later."""

    output_dir = Path(output_dir)
    state = load_state(output_dir)

    state["warnings"] = apply_caption_selection(state, caption_languages, burn_caption_language)

    return _save_state(output_dir, state)


# ============================================================
# PHASE 2: SYNTHESIZE (TTS + timing + mux, incremental)
# ============================================================

def _match_voice_to_speaker(state: dict, work_dir: Path, video_path: Path) -> str:
    """The preset voice this job should speak in, matched to the original
    speaker's pitch rather than chosen by hand.

    The estimate is cached in state so a re-synthesis doesn't pay for it
    again, but a cache taken from the mixed track is redone once the
    isolated vocals exist - a music bed pulls the mixed-track estimate down
    toward the bass line, so the vocals stem is the better measurement
    whenever this job has one.

    Never fatal: a voice this can't match falls back to the target
    language's default, which is what the job would have used anyway.
    """

    target_language_code = state["target_language_code"]
    vocals_wav = work_dir / "vocals.wav"
    source = "vocals" if vocals_wav.exists() else "mixed"

    cached_source = state.get("speaker_pitch_source")
    already_measured = "speaker_pitch_hz" in state and not (cached_source == "mixed" and source == "vocals")

    if already_measured:
        return pick_voice_name(target_language_code, state["speaker_pitch_hz"])

    try:
        if source == "vocals":
            audio_path = vocals_wav
        else:
            audio_path = work_dir / "original_audio.wav"
            if not audio_path.exists():
                extract_audio(video_path, audio_path)

        # Only where the transcript says someone is speaking - on a mixed
        # track the gaps between lines are pure music.
        speech_spans = [(segment["start"], segment["end"]) for segment in state["segments"]]
        pitch_hz = estimate_speaker_pitch_hz(audio_path, speech_spans)
    except Exception as exc:
        # Left uncached on purpose, so a transient failure (a missing wav, a
        # decode error) is retried next time rather than pinning this job to
        # the default voice forever.
        print(f"Voice matching failed ({exc}) - falling back to the default voice for {target_language_code}")
        return VOICE_NAMES[target_language_code]

    state["speaker_pitch_hz"] = pitch_hz
    state["speaker_pitch_source"] = source
    print(f"Voice matching: {describe_pitch(pitch_hz)} (measured on the {source} track)")

    return pick_voice_name(target_language_code, pitch_hz)

def run_synthesis_pipeline(
    output_dir: str,
    modulation_preset: str = DEFAULT_MODULATION_PRESET,
    speed_multiplier: float = 1.0,
    pitch_semitones: float = 0.0,
    tone_preset: str = "neutral",
    loudness_normalize: bool = True,
    room_preset: str = "dry",
    clean_background_noise: bool = False,
    background_mix_mode: str = "flat",
    voice_mode: str = "preset",
    preserve_background_music: bool = True,
    crop_preset: str = "original",
    trim_end_seconds: Optional[float] = None,
    # None (not False) means "use whatever the captions step already
    # decided" (state["burn_captions"], set by update_caption_selection) -
    # captions are now their own step, configured ahead of synthesis, not
    # a synthesize-time toggle. Passing True/False here still overrides
    # that, for any caller that wants explicit control (the standalone
    # test script, run_dubbing_pipeline's convenience wrapper).
    burn_captions: Optional[bool] = None,
    timing_config: Optional[TimingConfig] = None,
) -> dict:

    output_dir = Path(output_dir)
    work_dir = output_dir / "work"
    timing_config = timing_config or TimingConfig()

    state = load_state(output_dir)
    video_path = Path(state["video_path"])
    target_language_code = state["target_language_code"]

    if burn_captions is None:
        burn_captions = state.get("burn_captions", False)

    if crop_preset not in CROP_PRESETS:
        raise ValueError(f"Unknown crop_preset '{crop_preset}'. Available: {list(CROP_PRESETS)}")

    if tone_preset not in TONE_PRESETS:
        raise ValueError(f"Unknown tone_preset '{tone_preset}'. Available: {list(TONE_PRESETS)}")

    if room_preset not in ROOM_PRESETS:
        raise ValueError(f"Unknown room_preset '{room_preset}'. Available: {list(ROOM_PRESETS)}")

    if background_mix_mode not in BACKGROUND_MIX_MODES:
        raise ValueError(f"Unknown background_mix_mode '{background_mix_mode}'. Available: {BACKGROUND_MIX_MODES}")

    if voice_mode not in VOICE_MODES:
        raise ValueError(f"Unknown voice_mode '{voice_mode}'. Available: {VOICE_MODES}")

    if voice_mode == "clone" and target_language_code not in VOICE_CLONE_SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Voice cloning isn't supported for language '{target_language_code}'. "
            f"Available: {VOICE_CLONE_SUPPORTED_LANGUAGES}"
        )

    # Effective output length after end-trim - segments starting at or past
    # this point are dropped entirely (not even synthesized), and both the
    # assembled audio track and the final video are capped here.
    output_duration = trim_end_seconds if trim_end_seconds is not None else state["video_duration"]
    output_duration = min(output_duration, state["video_duration"])

    modulation_changed = state.get("modulation_preset") != modulation_preset
    speed_changed = state.get("speed_multiplier") != speed_multiplier
    pitch_changed = state.get("pitch_semitones") != pitch_semitones
    voice_mode_changed = state.get("voice_mode") != voice_mode

    print(
        f"Synthesize: voice_mode={voice_mode}, modulation={modulation_preset} "
        f"(changed={modulation_changed}), speed_multiplier={speed_multiplier}x "
        f"(changed={speed_changed}), pitch={pitch_semitones} semitones "
        f"(changed={pitch_changed}), tone={tone_preset}, room={room_preset}, "
        f"crop={crop_preset}, trim_end={output_duration:.2f}s"
    )

    # --------------------------------------------------------
    # Voice engine setup (Piper preset voice, or XTTS clone of the
    # original speaker)
    # --------------------------------------------------------

    voice = None
    syn_config = None
    reference_wav = None

    needs_separation = preserve_background_music or voice_mode == "clone"
    background_raw_wav = work_dir / "background_raw.wav"
    vocals_wav = work_dir / "vocals.wav"

    if needs_separation and (not background_raw_wav.exists() or (voice_mode == "clone" and not vocals_wav.exists())):
        original_audio = work_dir / "original_audio.wav"
        extract_audio(video_path, original_audio)
        separated = separate_vocals_and_background(original_audio, work_dir / "separation")
        background_raw_wav.write_bytes(Path(separated["background"]).read_bytes())
        vocals_wav.write_bytes(Path(separated["vocals"]).read_bytes())

    # Matched after separation, not before, so the pitch estimate can use the
    # isolated vocals when this job has them. Only meaningful for preset mode -
    # cloning derives its voice from the original speaker directly.
    resolved_voice_name = _match_voice_to_speaker(state, work_dir, video_path) if voice_mode == "preset" else None

    # Jobs synthesized before the voice was matched automatically have no
    # voice_name but were rendered with what was then the language's only
    # voice - still its default. Treating that as "unknown" instead would
    # re-run TTS on every segment of every existing job for no audible change.
    previous_voice_name = state.get("voice_name")
    if previous_voice_name is None and state.get("voice_mode", "preset") == "preset":
        previous_voice_name = VOICE_NAMES.get(target_language_code)
    voice_name_changed = previous_voice_name != resolved_voice_name

    if voice_mode == "preset":
        print(f"Voice: {resolved_voice_name} (changed={voice_name_changed})")

    if voice_mode == "clone":
        reference_wav = work_dir / "voice_reference.wav"
        if not reference_wav.exists():
            prepare_reference_clip(vocals_wav, reference_wav)
        sample_rate = XTTS_SAMPLE_RATE
    else:
        voice = get_voice(target_language_code, resolved_voice_name)
        syn_config = resolve_modulation(voice, modulation_preset)
        sample_rate = voice.config.sample_rate

    segment_clips = []
    warnings = []

    for segment in state["segments"]:
        i = segment["index"]

        if segment["start"] >= output_duration:
            print(f"  segment {i}: dropped (starts at {segment['start']:.2f}s, past trim point {output_duration:.2f}s)")
            continue

        raw_wav = work_dir / f"segment_{i:02d}_raw.wav"

        # dubbed_text (Phase 7) is what actually gets spoken when dubbing
        # adaptation produced one - a reshaping of translated_text for
        # natural spoken pacing, never a different meaning. Falls back to
        # translated_text itself for every job that hasn't opted into
        # adaptation, or where a segment's dub fell back to the plain
        # translation (see dubbing_adapter.adapt_for_dubbing).
        speech_text = segment.get("dubbed_text") or segment["translated_text"]

        text_changed = segment["synthesized_text"] != speech_text
        needs_tts = modulation_changed or voice_mode_changed or voice_name_changed or text_changed or not raw_wav.exists()

        if needs_tts:
            reason = "text changed" if text_changed else "voice mode changed" if voice_mode_changed else "voice changed" if voice_name_changed else "modulation changed" if modulation_changed else "no cached audio"
            print(f"  segment {i}: synthesizing ({reason})")

            if voice_mode == "clone":
                synthesize_clone_to_wav(speech_text, reference_wav, target_language_code, raw_wav)
            else:
                synthesize_to_wav(speech_text, raw_wav, voice=voice, syn_config=syn_config)

            segment["tts_duration"] = get_wav_duration_seconds(raw_wav)
            segment["synthesized_text"] = speech_text
        else:
            print(f"  segment {i}: reusing cached audio")

        target_duration = segment["target_duration"]
        available_duration = segment["available_duration"]
        tts_duration = segment["tts_duration"]

        required_speed_factor = (
            tts_duration / target_duration if target_duration > 0 else timing_config.max_speed_factor
        )
        applied_speed_factor = min(
            max(required_speed_factor, timing_config.min_speed_factor),
            timing_config.max_speed_factor,
        )
        adjusted_duration = tts_duration / applied_speed_factor
        fits = adjusted_duration <= available_duration + timing_config.epsilon_seconds
        overflow_seconds = max(0.0, adjusted_duration - available_duration)
        clamped = abs(applied_speed_factor - required_speed_factor) > timing_config.epsilon_seconds

        # speed_multiplier is a manual user override layered on top of the
        # automatic speed calculation above - a per-segment override (set
        # via the review UI's "tweak this clip" panel) replaces the
        # job-level multiplier for just that one clip.
        effective_speed_multiplier = segment.get("speed_override")
        if effective_speed_multiplier is None:
            effective_speed_multiplier = speed_multiplier

        effective_pitch = segment.get("pitch_override")
        if effective_pitch is None:
            effective_pitch = pitch_semitones

        effective_room = segment.get("room_override") or room_preset

        final_speed_factor = applied_speed_factor * effective_speed_multiplier
        final_adjusted_duration = tts_duration / final_speed_factor
        final_fits = final_adjusted_duration <= available_duration + timing_config.epsilon_seconds
        final_overflow = max(0.0, final_adjusted_duration - available_duration)

        segment.update({
            "required_speed_factor": required_speed_factor,
            "applied_speed_factor": applied_speed_factor,
            "adjusted_duration": adjusted_duration,
            "fits": fits,
            "overflow_seconds": overflow_seconds,
            "clamped": clamped,
            "final_speed_factor": final_speed_factor,
            "final_adjusted_duration": final_adjusted_duration,
            "final_fits": final_fits,
            "final_overflow_seconds": final_overflow,
        })

        has_segment_override = any(
            segment.get(k) is not None for k in ("pitch_override", "speed_override", "room_override")
        )

        adjusted_wav = work_dir / f"segment_{i:02d}_adjusted.wav"
        needs_respeed = needs_tts or speed_changed or pitch_changed or has_segment_override or not adjusted_wav.exists()

        if needs_respeed:
            change_speed(raw_wav, adjusted_wav, final_speed_factor, pitch_semitones=effective_pitch)

        room_wav = work_dir / f"segment_{i:02d}_room.wav"
        needs_room = needs_respeed or not room_wav.exists()

        if effective_room != "dry":
            if needs_room:
                apply_room_effect(adjusted_wav, room_wav, effective_room)
            working_wav = room_wav
        else:
            working_wav = adjusted_wav

        needs_pad = final_adjusted_duration < target_duration - timing_config.epsilon_seconds
        # Sync safety net: even at max speed, some segments are still too
        # long for their slot. Rather than let that audio bleed into the
        # next segment's start (a sync/overlap bug), hard-trim it to
        # available_duration so it can never overlap - trades a possibly
        # truncated tail for guaranteed sync. Also catches any tail a room
        # effect (echo) adds.
        needs_trim = final_adjusted_duration > available_duration + timing_config.epsilon_seconds
        padded_wav = work_dir / f"segment_{i:02d}_padded.wav"
        trimmed_wav = work_dir / f"segment_{i:02d}_trimmed.wav"
        final_wav = working_wav

        if needs_pad:
            if needs_room or not padded_wav.exists():
                pad_to_duration(working_wav, padded_wav, target_duration)
            final_wav = padded_wav
            clip_duration = target_duration
        elif needs_trim:
            if needs_room or not trimmed_wav.exists():
                trim_to_duration(working_wav, trimmed_wav, available_duration)
            final_wav = trimmed_wav
            clip_duration = available_duration
        else:
            clip_duration = final_adjusted_duration

        segment["trimmed"] = needs_trim
        # How long this clip actually is once padded/trimmed, recorded here
        # because this is where the decision is made. Captions read it so
        # they can't drift from the voice: the original transcript end no
        # longer describes the dubbed audio once it has been sped up,
        # padded or trimmed.
        segment["final_clip_duration"] = clip_duration
        segment_clips.append({"path": final_wav, "start_seconds": segment["start"]})

        if needs_trim:
            warnings.append(
                f"segment {i} ('{segment['original_text'][:40]}...'): trimmed "
                f"{final_overflow:.2f}s off the end at final speed ({final_speed_factor:.2f}x) "
                f"to keep it from overlapping the next segment - some audio may be cut off"
            )

    background_track = None

    if preserve_background_music:
        background_wav = work_dir / "background.wav"
        denoise_changed = state.get("clean_background_noise") != clean_background_noise

        if denoise_changed or not background_wav.exists():
            if clean_background_noise:
                denoise_background(background_raw_wav, background_wav)
            else:
                background_wav.write_bytes(background_raw_wav.read_bytes())

        background_track = background_wav

    dubbed_track_wav = work_dir / "dubbed_track.wav"
    build_dubbed_track(
        segment_clips,
        total_duration=output_duration,
        sample_rate=sample_rate,
        out_wav=dubbed_track_wav,
        background_track=background_track,
        background_mix_mode=background_mix_mode,
    )

    # Whole-track finishing passes - tone/loudness are properties of the
    # final mix, not any one segment, so they're applied once here rather
    # than cached per segment.
    processed_track_wav = dubbed_track_wav

    if tone_preset != "neutral":
        toned_wav = work_dir / "dubbed_track_toned.wav"
        apply_tone_eq(processed_track_wav, toned_wav, tone_preset)
        processed_track_wav = toned_wav

    if loudness_normalize:
        normalized_wav = work_dir / "dubbed_track_normalized.wav"
        normalize_loudness(processed_track_wav, normalized_wav)
        processed_track_wav = normalized_wav

    subtitles_path = None
    if burn_captions:
        # Whichever language the captions step selected to burn - falls
        # back to the dub's own language (today's only behaviour, before
        # multi-language captions existed) when none was explicitly chosen,
        # or if the chosen language's track is missing/stale for some
        # reason (caption_texts returns None - see its own docstring).
        burn_language = state.get("burn_caption_language") or target_language_code
        burn_texts = caption_service.caption_texts(state, burn_language)

        if burn_texts is None and burn_language != target_language_code:
            print(f"  captions: no usable track for '{burn_language}' - burning the dub's own language instead")
            burn_language = target_language_code
            burn_texts = caption_service.caption_texts(state, burn_language)

        subtitles_path = build_srt(state["segments"], work_dir / "captions.srt", output_duration, burn_texts)

    output_video = output_dir / f"{video_path.stem}_{target_language_code}_dubbed.mp4"
    mux_audio_into_video(
        video_path, processed_track_wav, output_video,
        crop_preset=crop_preset,
        trim_end_seconds=trim_end_seconds,
        subtitles_path=subtitles_path,
    )

    if warnings:
        print(f"WARNING: {len(warnings)} segment(s) needed trimming to stay in sync:")
        for warning in warnings:
            print(f"  - {warning}")

    state["status"] = "synthesized"
    state["modulation_preset"] = modulation_preset
    state["speed_multiplier"] = speed_multiplier
    state["pitch_semitones"] = pitch_semitones
    state["tone_preset"] = tone_preset
    state["loudness_normalize"] = loudness_normalize
    state["room_preset"] = room_preset
    state["clean_background_noise"] = clean_background_noise
    state["background_mix_mode"] = background_mix_mode
    state["voice_mode"] = voice_mode
    state["voice_name"] = resolved_voice_name
    state["preserve_background_music"] = preserve_background_music
    state["crop_preset"] = crop_preset
    state["trim_end_seconds"] = trim_end_seconds
    state["burn_captions"] = burn_captions
    state["output_duration"] = output_duration
    state["output_video"] = str(output_video)
    state["output_video_filename"] = output_video.name
    state["dubbed_track_wav"] = str(processed_track_wav)
    state["warnings"] = warnings

    return _save_state(output_dir, state)


# ============================================================
# CONVENIENCE: draft + synthesize in one call
# ============================================================

def run_dubbing_pipeline(
    video_path: str,
    output_dir: str,
    target_language_code: str = "ru",
    tone: str = DEFAULT_TONE,
    translation_model: str = DEFAULT_TRANSLATION_MODEL,
    modulation_preset: str = DEFAULT_MODULATION_PRESET,
    speed_multiplier: float = 1.0,
    voice_mode: str = "preset",
    preserve_background_music: bool = True,
    timing_config: Optional[TimingConfig] = None,
) -> dict:

    run_draft_pipeline(
        video_path, output_dir,
        target_language_code=target_language_code,
        tone=tone,
        translation_model=translation_model,
    )

    return run_synthesis_pipeline(
        output_dir,
        modulation_preset=modulation_preset,
        speed_multiplier=speed_multiplier,
        voice_mode=voice_mode,
        preserve_background_music=preserve_background_music,
        timing_config=timing_config,
    )
