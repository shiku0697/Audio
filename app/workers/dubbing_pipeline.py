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
    LANGUAGES,
    DEFAULT_TONE,
    DEFAULT_MODEL as DEFAULT_TRANSLATION_MODEL,
)
from app.services.tts_service import (
    get_voice,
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
from app.services.subtitle_service import build_srt
from app.services.voice_clone_service import (
    prepare_reference_clip,
    synthesize_clone_to_wav,
    VOICE_CLONE_SUPPORTED_LANGUAGES,
    XTTS_SAMPLE_RATE,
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

    for segment in state["segments"]:
        if segment["index"] == index:
            segment["translated_text"] = translated_text
            segment["translation_flag"] = looks_mismatched(segment["original_text"], translated_text, state.get("target_language_code"))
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
    target_language_name = LANGUAGES.get(target_language_code, target_language_code)

    segments_data = [{"start": s["start"], "end": s["end"], "text": s["original_text"]} for s in state["segments"]]

    print(f"Re-translating {len(segments_data)} segments -> {target_language_name} (tone={tone}, model={translation_model})...")
    translations = translate_segments(segments_data, target_language_name, tone=tone, model=translation_model)

    for segment, translated_text in zip(state["segments"], translations):
        segment["translated_text"] = translated_text
        segment["translation_flag"] = looks_mismatched(segment["original_text"], translated_text, target_language_code)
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
    state["modulation_preset"] = None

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

    print(f"Draft 2/2: Translating {len(segments_data)} segments -> {target_language_name} (tone={tone}, model={translation_model})...")
    translations = translate_segments(segments_data, target_language_name, tone=tone, model=translation_model)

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
            "translated_text": translations[i],
            "translation_flag": looks_mismatched(segment.text, translations[i], target_language_code),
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
        "target_language_code": target_language_code,
        "target_language_name": target_language_name,
        "tone": tone,
        "translation_model": translation_model,
        "modulation_preset": None,
        "speed_multiplier": 1.0,
        "pitch_semitones": 0.0,
        "tone_preset": "neutral",
        "loudness_normalize": True,
        "room_preset": "dry",
        "clean_background_noise": False,
        "background_mix_mode": "flat",
        "voice_mode": "preset",
        "preserve_background_music": True,
        "crop_preset": "original",
        "trim_end_seconds": None,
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
# PHASE 2: SYNTHESIZE (TTS + timing + mux, incremental)
# ============================================================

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
    burn_captions: bool = False,
    timing_config: Optional[TimingConfig] = None,
) -> dict:

    output_dir = Path(output_dir)
    work_dir = output_dir / "work"
    timing_config = timing_config or TimingConfig()

    state = load_state(output_dir)
    video_path = Path(state["video_path"])
    target_language_code = state["target_language_code"]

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

    if voice_mode == "clone":
        reference_wav = work_dir / "voice_reference.wav"
        if not reference_wav.exists():
            prepare_reference_clip(vocals_wav, reference_wav)
        sample_rate = XTTS_SAMPLE_RATE
    else:
        voice = get_voice(target_language_code)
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

        text_changed = segment["synthesized_text"] != segment["translated_text"]
        needs_tts = modulation_changed or voice_mode_changed or text_changed or not raw_wav.exists()

        if needs_tts:
            reason = "text changed" if text_changed else "voice mode changed" if voice_mode_changed else "modulation changed" if modulation_changed else "no cached audio"
            print(f"  segment {i}: synthesizing ({reason})")

            if voice_mode == "clone":
                synthesize_clone_to_wav(segment["translated_text"], reference_wav, target_language_code, raw_wav)
            else:
                synthesize_to_wav(segment["translated_text"], raw_wav, voice=voice, syn_config=syn_config)

            segment["tts_duration"] = get_wav_duration_seconds(raw_wav)
            segment["synthesized_text"] = segment["translated_text"]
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
        elif needs_trim:
            if needs_room or not trimmed_wav.exists():
                trim_to_duration(working_wav, trimmed_wav, available_duration)
            final_wav = trimmed_wav

        segment["trimmed"] = needs_trim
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
        subtitles_path = build_srt(state["segments"], work_dir / "captions.srt", output_duration)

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
