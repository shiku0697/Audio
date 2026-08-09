import sys

# Windows consoles default to the system codepage (e.g. cp1252), which
# can't encode most non-Latin script (Devanagari, Cyrillic, CJK, etc).
# Any print() of transcribed/translated text anywhere in the request
# lifecycle - including inside dubbing_pipeline.py's warning log - would
# crash the whole request with UnicodeEncodeError otherwise. Reconfigure
# once here, before anything else prints, so it's safe everywhere.
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from app.utils.cuda import setup_cuda_dlls

# Load NVIDIA CUDA/cuDNN DLLs before importing transcription services
setup_cuda_dlls()

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from uuid import uuid4

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.services import auth_service
from app.services.transcription_service import transcribe_video
from app.services.translation_service import LANGUAGES, TONE_INSTRUCTIONS, DEFAULT_TONE, TRANSLATION_MODELS, DEFAULT_MODEL as DEFAULT_TRANSLATION_MODEL
from app.services.tts_service import VOICE_NAMES, MODULATION_PRESETS, DEFAULT_MODULATION_PRESET
from app.services.audio_service import CROP_PRESETS, TONE_PRESETS, ROOM_PRESETS, BACKGROUND_MIX_MODES
from app.services.voice_clone_service import VOICE_CLONE_SUPPORTED_LANGUAGES
from app.workers.dubbing_pipeline import (
    run_draft_pipeline,
    run_synthesis_pipeline,
    run_retranslate_pipeline,
    update_segment_translation,
    update_segment_overrides,
    load_state,
)


app = FastAPI(
    title="Local Video Dubbing API",
    version="0.2.0",
)


# ============================================================
# PROJECT DIRECTORIES
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_ROOT / "data" / "inputs"
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs"
STATIC_DIR = PROJECT_ROOT / "app" / "static"
LEGACY_INPUT_DIR = PROJECT_ROOT / "input"

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}

INPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Serves shared CSS/JS (studio.css, sidebar.js) for the Studio/Dashboard
# pages. Those pages are still returned as HTMLResponse via their own
# routes below (not through this mount) so job existence can be checked.
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ============================================================
# AUTH GATE
#
# Every route is login-gated except the landing/login page itself, the
# auth API, health, and static assets. A single middleware (rather than a
# Depends() on every route) so existing and future endpoints stay covered
# without individually opting in. Browser page loads (GET, Accept: text/html)
# get redirected to "/"; everything else (fetch() calls from the app's own
# JS, direct API use) gets a plain 401 so callers can handle it themselves.
# ============================================================

PUBLIC_EXACT_PATHS = {"/", "/health"}
PUBLIC_PATH_PREFIXES = ("/static/", "/auth/")


def get_current_user_email(request: Request) -> Optional[str]:
    token = request.cookies.get(auth_service.SESSION_COOKIE_NAME)
    return auth_service.get_session_email(token)


@app.middleware("http")
async def auth_gate(request: Request, call_next):
    path = request.url.path

    if path in PUBLIC_EXACT_PATHS or path.startswith(PUBLIC_PATH_PREFIXES):
        return await call_next(request)

    if get_current_user_email(request) is None:
        wants_html = "text/html" in request.headers.get("accept", "")

        if request.method == "GET" and wants_html:
            return RedirectResponse("/", status_code=303)

        return JSONResponse({"detail": "Not authenticated"}, status_code=401)

    return await call_next(request)


# ============================================================
# ROOT / LANDING / LOGIN
# ============================================================

@app.get("/", response_class=HTMLResponse)
def root(request: Request):
    """Landing + login/register page. Already-logged-in visitors go
    straight to the dashboard instead of seeing the login form again."""

    if get_current_user_email(request) is not None:
        return RedirectResponse("/review", status_code=303)

    return HTMLResponse((STATIC_DIR / "landing.html").read_text(encoding="utf-8"))


class RegisterIn(BaseModel):
    email: str
    password: str


class LoginIn(BaseModel):
    email: str
    password: str
    remember: bool = True


def _set_session_cookie(response: JSONResponse, token: str, remember: bool = True) -> None:
    # remember=False sets a session cookie (no Max-Age) - the browser drops
    # it on close, same "stay signed in" behavior most login forms offer.
    response.set_cookie(
        key=auth_service.SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=auth_service.SESSION_MAX_AGE_SECONDS if remember else None,
    )


@app.post("/auth/register")
def register(payload: RegisterIn):
    try:
        user = auth_service.create_user(payload.email, payload.password)
    except auth_service.AuthError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    token = auth_service.create_session(user["email"])
    response = JSONResponse({"email": user["email"]})
    _set_session_cookie(response, token)
    return response


@app.post("/auth/login")
def login(payload: LoginIn):
    try:
        user = auth_service.authenticate(payload.email, payload.password)
    except auth_service.AuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc))

    token = auth_service.create_session(user["email"])
    response = JSONResponse({"email": user["email"]})
    _set_session_cookie(response, token, remember=payload.remember)
    return response


@app.post("/auth/logout")
def logout(request: Request):
    token = request.cookies.get(auth_service.SESSION_COOKIE_NAME)
    auth_service.delete_session(token)
    response = JSONResponse({"status": "logged_out"})
    response.delete_cookie(auth_service.SESSION_COOKIE_NAME)
    return response


@app.get("/auth/me")
def auth_me(request: Request):
    email = get_current_user_email(request)

    if email is None:
        raise HTTPException(status_code=401, detail="Not authenticated")

    return {"email": email}


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health():
    return {
        "status": "healthy",
    }


# ============================================================
# TRANSCRIBE VIDEO
# ============================================================

@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename provided",
        )

    extension = Path(file.filename).suffix.lower()

    if extension not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format: {extension}",
        )

    # --------------------------------------------------------
    # Create job
    # --------------------------------------------------------

    job_id = uuid4().hex[:12]

    input_path = INPUT_DIR / f"{job_id}{extension}"
    job_output_dir = OUTPUT_DIR / job_id

    job_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Save uploaded video
    # --------------------------------------------------------

    with input_path.open("wb") as buffer:

        while chunk := await file.read(1024 * 1024):
            buffer.write(chunk)

    print()
    print("=" * 60)
    print("TRANSCRIPTION JOB")
    print("=" * 60)
    print(f"Job ID : {job_id}")
    print(f"Video  : {input_path}")
    print("=" * 60)

    # --------------------------------------------------------
    # Run transcription
    # --------------------------------------------------------

    try:

        result = transcribe_video(
            str(input_path),
            str(job_output_dir),
        )

    except Exception as exc:

        print()
        print("TRANSCRIPTION ERROR:")
        print(exc)

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )

    # --------------------------------------------------------
    # Return result
    # --------------------------------------------------------

    return {
        "job_id": job_id,
        "status": "completed",
        "original_filename": file.filename,
        "language": result["language"],
        "language_probability": result["language_probability"],
        "segments": result["segments"],
        "transcript_path": result["transcript_path"],
        "srt_path": result["srt_path"],
        "segments_data": result["segments_data"],
    }


# ============================================================
# DUBBING STUDIO - run the pipeline from the browser, two phases:
#
#   POST /draft                       transcribe + translate (fast, no TTS)
#   PATCH /review/{job}/segments/{i}  edit a segment's translated text
#   POST /review/{job}/synthesize     TTS + timing + mux (incremental)
#
# /options tells the UI what languages/tones/modulation presets/source
# videos are actually available. Each /draft call writes a new job
# directory (so each run is kept and comparable via /review).
# ============================================================

def _slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()


@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    """Save a video uploaded from the Studio UI so /generate can dub it -
    same save pattern as /transcribe, but returns a path for /generate
    instead of running transcription immediately."""

    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    extension = Path(file.filename).suffix.lower()

    if extension not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported video format: {extension}")

    upload_id = uuid4().hex[:12]
    saved_path = INPUT_DIR / f"{upload_id}{extension}"

    with saved_path.open("wb") as buffer:
        while chunk := await file.read(1024 * 1024):
            buffer.write(chunk)

    print(f"Uploaded video: {file.filename} -> {saved_path}")

    return {
        "uploaded_video_path": str(saved_path.relative_to(PROJECT_ROOT)),
        "display_name": file.filename,
    }


@app.get("/options")
def get_options():
    videos = [
        {"filename": p.name, "size_bytes": p.stat().st_size}
        for p in sorted(LEGACY_INPUT_DIR.glob("*"))
        if p.suffix.lower() in ALLOWED_VIDEO_EXTENSIONS
    ]

    return {
        "videos": videos,
        "languages": [
            {"code": code, "name": name}
            for code, name in LANGUAGES.items()
            if code in VOICE_NAMES  # only languages we actually have a TTS voice for
        ],
        "tones": list(TONE_INSTRUCTIONS.keys()),
        "default_tone": DEFAULT_TONE,
        "translation_models": [
            {"code": code, "name": name} for code, name in TRANSLATION_MODELS.items()
        ],
        "default_translation_model": DEFAULT_TRANSLATION_MODEL,
        "modulation_presets": list(MODULATION_PRESETS.keys()),
        "default_modulation_preset": DEFAULT_MODULATION_PRESET,
        "crop_presets": list(CROP_PRESETS.keys()),
        "tone_presets": list(TONE_PRESETS.keys()),
        "room_presets": list(ROOM_PRESETS.keys()),
        "background_mix_modes": BACKGROUND_MIX_MODES,
        "voice_clone_supported_languages": VOICE_CLONE_SUPPORTED_LANGUAGES,
    }


class DraftIn(BaseModel):
    video_filename: Optional[str] = None          # existing file under input/
    uploaded_video_path: Optional[str] = None      # path returned by /upload, takes priority
    target_language_code: str
    tone: str = DEFAULT_TONE
    translation_model: str = DEFAULT_TRANSLATION_MODEL


def _resolve_video_path(video_filename: Optional[str], uploaded_video_path: Optional[str]) -> Path:
    if uploaded_video_path:
        video_path = (PROJECT_ROOT / uploaded_video_path).resolve()

        try:
            video_path.relative_to(INPUT_DIR.resolve())
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid uploaded_video_path")

        if not video_path.is_file():
            raise HTTPException(status_code=404, detail="Uploaded video not found - it may have been removed")

        return video_path

    if video_filename:
        video_path = LEGACY_INPUT_DIR / video_filename

        if not video_path.is_file():
            raise HTTPException(status_code=404, detail=f"Video not found: {video_filename}")

        return video_path

    raise HTTPException(status_code=400, detail="Provide either video_filename or uploaded_video_path")


@app.get("/source-video")
def source_video(video_filename: Optional[str] = None, uploaded_video_path: Optional[str] = None):
    """Serves an existing input/ video or a just-uploaded one, for the
    wizard's preview player before a job exists."""

    video_path = _resolve_video_path(video_filename, uploaded_video_path)
    return FileResponse(video_path, media_type="video/mp4")


@app.post("/draft")
def draft(payload: DraftIn):
    """Phase 1: transcribe + translate only. Returns editable segments -
    no TTS/timing/video yet, so this is fast (~10-20s, no audio synthesis)."""

    video_path = _resolve_video_path(payload.video_filename, payload.uploaded_video_path)

    if payload.target_language_code not in VOICE_NAMES:
        raise HTTPException(
            status_code=400,
            detail=f"No TTS voice for language '{payload.target_language_code}'. Available: {list(VOICE_NAMES)}",
        )

    if payload.translation_model not in TRANSLATION_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown translation_model. Available: {list(TRANSLATION_MODELS)}",
        )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    job_id = f"{_slugify(video_path.stem)}_{payload.target_language_code}_{payload.tone}_{timestamp}"

    print()
    print("=" * 60)
    print("DUBBING STUDIO - DRAFT")
    print(f"Job ID   : {job_id}")
    print(f"Video    : {video_path}")
    print(f"Language : {payload.target_language_code}")
    print(f"Tone     : {payload.tone}")
    print(f"Model    : {payload.translation_model}")
    print("=" * 60)

    try:
        state = run_draft_pipeline(
            video_path=str(video_path),
            output_dir=str(OUTPUT_DIR / job_id),
            target_language_code=payload.target_language_code,
            tone=payload.tone,
            translation_model=payload.translation_model,
        )
    except Exception as exc:
        print("DRAFT ERROR:", exc)
        raise HTTPException(status_code=500, detail=str(exc))

    return {"job_id": job_id, "review_url": f"/review/{job_id}", **state}


class SegmentEditIn(BaseModel):
    translated_text: str


@app.patch("/review/{job_id}/segments/{index}")
def edit_segment(job_id: str, index: int, payload: SegmentEditIn):
    """Edit one segment's translated text before (or after) synthesis.
    Does not re-run TTS itself - call /synthesize afterwards to apply it."""

    job_dir = _job_dir(job_id)
    text = payload.translated_text.strip()

    if not text:
        raise HTTPException(status_code=400, detail="translated_text cannot be empty")

    try:
        segment = update_segment_translation(job_dir, index, text)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No draft found for this job yet")
    except IndexError:
        raise HTTPException(status_code=404, detail=f"No segment with index {index}")

    return segment


class SegmentOverrideIn(BaseModel):
    pitch_semitones: Optional[float] = None
    speed_multiplier: Optional[float] = None
    room_preset: Optional[str] = None


@app.patch("/review/{job_id}/segments/{index}/overrides")
def edit_segment_overrides(job_id: str, index: int, payload: SegmentOverrideIn):
    """Per-clip audio tweaks (pitch/speed/room) layered on top of the
    job-level settings for just this one segment - omit a field (or send
    null) to fall back to the job-level setting for it. Separate from the
    text-edit endpoint above so the two never clobber each other."""

    job_dir = _job_dir(job_id)

    if payload.pitch_semitones is not None and not (-6 <= payload.pitch_semitones <= 6):
        raise HTTPException(status_code=400, detail="pitch_semitones must be between -6 and 6")

    if payload.speed_multiplier is not None and not (0.5 <= payload.speed_multiplier <= 2.0):
        raise HTTPException(status_code=400, detail="speed_multiplier must be between 0.5 and 2.0")

    if payload.room_preset is not None and payload.room_preset not in ROOM_PRESETS:
        raise HTTPException(status_code=400, detail=f"Unknown room_preset. Available: {list(ROOM_PRESETS)}")

    try:
        segment = update_segment_overrides(
            job_dir, index,
            pitch_override=payload.pitch_semitones,
            speed_override=payload.speed_multiplier,
            room_override=payload.room_preset,
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No draft found for this job yet")
    except IndexError:
        raise HTTPException(status_code=404, detail=f"No segment with index {index}")

    return segment


class LanguageChangeIn(BaseModel):
    target_language_code: str
    tone: Optional[str] = None
    translation_model: Optional[str] = None


@app.post("/review/{job_id}/language")
def change_language(job_id: str, payload: LanguageChangeIn):
    """Re-translate this job's already-transcribed segments into a
    different target language, without re-running transcription. Resets
    the job to draft status - call /synthesize afterwards to generate
    audio in the new language/voice."""

    job_dir = _job_dir(job_id)

    if payload.target_language_code not in VOICE_NAMES:
        raise HTTPException(
            status_code=400,
            detail=f"No TTS voice for language '{payload.target_language_code}'. Available: {list(VOICE_NAMES)}",
        )

    if payload.tone is not None and payload.tone not in TONE_INSTRUCTIONS:
        raise HTTPException(status_code=400, detail=f"Unknown tone. Available: {list(TONE_INSTRUCTIONS)}")

    if payload.translation_model is not None and payload.translation_model not in TRANSLATION_MODELS:
        raise HTTPException(status_code=400, detail=f"Unknown translation_model. Available: {list(TRANSLATION_MODELS)}")

    try:
        state = run_retranslate_pipeline(
            job_dir, payload.target_language_code,
            tone=payload.tone,
            translation_model=payload.translation_model,
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No draft found for this job yet")
    except Exception as exc:
        print("LANGUAGE CHANGE ERROR:", exc)
        raise HTTPException(status_code=500, detail=str(exc))

    return {"job_id": job_id, "review_url": f"/review/{job_id}", **state}


class SynthesizeIn(BaseModel):
    modulation_preset: str = DEFAULT_MODULATION_PRESET
    speed_multiplier: float = 1.0
    pitch_semitones: float = 0.0
    tone_preset: str = "neutral"
    loudness_normalize: bool = True
    room_preset: str = "dry"
    clean_background_noise: bool = False
    background_mix_mode: str = "flat"
    voice_mode: str = "preset"
    preserve_background_music: bool = True
    crop_preset: str = "original"
    trim_end_seconds: Optional[float] = None
    burn_captions: bool = False


@app.post("/review/{job_id}/synthesize")
def synthesize(job_id: str, payload: SynthesizeIn):
    """Phase 2: TTS + timing + mux against the job's current (possibly
    edited) translated_text per segment. Incremental - only re-synthesizes
    segments whose text or the modulation/speed settings actually changed."""

    job_dir = _job_dir(job_id)

    if payload.modulation_preset not in MODULATION_PRESETS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown modulation preset. Available: {list(MODULATION_PRESETS)}",
        )

    if not (0.5 <= payload.speed_multiplier <= 2.0):
        raise HTTPException(status_code=400, detail="speed_multiplier must be between 0.5 and 2.0")

    if not (-6 <= payload.pitch_semitones <= 6):
        raise HTTPException(status_code=400, detail="pitch_semitones must be between -6 and 6")

    if payload.tone_preset not in TONE_PRESETS:
        raise HTTPException(status_code=400, detail=f"Unknown tone_preset. Available: {list(TONE_PRESETS)}")

    if payload.room_preset not in ROOM_PRESETS:
        raise HTTPException(status_code=400, detail=f"Unknown room_preset. Available: {list(ROOM_PRESETS)}")

    if payload.background_mix_mode not in BACKGROUND_MIX_MODES:
        raise HTTPException(status_code=400, detail=f"Unknown background_mix_mode. Available: {BACKGROUND_MIX_MODES}")

    if payload.voice_mode not in ("preset", "clone"):
        raise HTTPException(status_code=400, detail="voice_mode must be 'preset' or 'clone'")

    if payload.crop_preset not in CROP_PRESETS:
        raise HTTPException(status_code=400, detail=f"Unknown crop_preset. Available: {list(CROP_PRESETS)}")

    if payload.trim_end_seconds is not None and payload.trim_end_seconds <= 0:
        raise HTTPException(status_code=400, detail="trim_end_seconds must be positive")

    print()
    print("=" * 60)
    print("DUBBING STUDIO - SYNTHESIZE")
    print(f"Job ID     : {job_id}")
    print(f"Voice mode : {payload.voice_mode}")
    print(f"Modulation : {payload.modulation_preset}")
    print(f"Speed x    : {payload.speed_multiplier}")
    print(f"Pitch      : {payload.pitch_semitones} semitones")
    print(f"Tone       : {payload.tone_preset}")
    print(f"Room       : {payload.room_preset}")
    print(f"Keep music : {payload.preserve_background_music}")
    print(f"Music mode : {payload.background_mix_mode}")
    print(f"Crop       : {payload.crop_preset}")
    print(f"Trim end   : {payload.trim_end_seconds}")
    print(f"Captions   : {payload.burn_captions}")
    print("=" * 60)

    try:
        state = run_synthesis_pipeline(
            job_dir,
            modulation_preset=payload.modulation_preset,
            speed_multiplier=payload.speed_multiplier,
            pitch_semitones=payload.pitch_semitones,
            tone_preset=payload.tone_preset,
            loudness_normalize=payload.loudness_normalize,
            room_preset=payload.room_preset,
            clean_background_noise=payload.clean_background_noise,
            background_mix_mode=payload.background_mix_mode,
            voice_mode=payload.voice_mode,
            preserve_background_music=payload.preserve_background_music,
            crop_preset=payload.crop_preset,
            trim_end_seconds=payload.trim_end_seconds,
            burn_captions=payload.burn_captions,
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No draft found for this job yet - call /draft first")
    except Exception as exc:
        print("SYNTHESIZE ERROR:", exc)
        raise HTTPException(status_code=500, detail=str(exc))

    return {"job_id": job_id, "review_url": f"/review/{job_id}", **state}


# ============================================================
# DUBBING REVIEW UI
#
# Reads the state.json / feedback.json a dubbing_pipeline run writes into
# a job's output directory. Lets a human watch the dubbed video, see the
# per-segment translation/timing, edit a translation and re-synthesize it,
# and leave comments that are saved to feedback.json for a future session
# to read back.
# ============================================================

class FeedbackIn(BaseModel):
    segment_index: Optional[int] = None
    comment: str


def _job_dir(job_id: str) -> Path:
    job_dir = OUTPUT_DIR / job_id

    if not job_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"No job found: {job_id}")

    return job_dir


@app.get("/jobs")
def list_jobs():
    jobs = []

    for job_dir in sorted(OUTPUT_DIR.iterdir(), reverse=True):
        state_path = job_dir / "state.json"

        if not job_dir.is_dir() or not state_path.exists():
            continue

        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue

        video_path = state.get("video_path") or ""
        segments = state.get("segments") or []
        overflow_count = sum(1 for s in segments if s.get("final_fits") is False)

        jobs.append({
            "job_id": job_dir.name,
            "status": state.get("status"),
            "video_filename": Path(video_path).name if video_path else None,
            "video_duration": state.get("video_duration"),
            "target_language_code": state.get("target_language_code"),
            "target_language_name": state.get("target_language_name"),
            "tone": state.get("tone"),
            "modulation_preset": state.get("modulation_preset"),
            "speed_multiplier": state.get("speed_multiplier"),
            "segment_count": len(segments),
            "overflow_count": overflow_count,
        })

    return jobs


@app.get("/review", response_class=HTMLResponse)
def review_index():
    """Home dashboard: sidebar + Create card + Recent Projects grid,
    populated client-side from /jobs."""
    return HTMLResponse((STATIC_DIR / "dashboard.html").read_text(encoding="utf-8"))


@app.get("/studio", response_class=HTMLResponse)
def studio_page():
    """New Project wizard: upload/pick a video, language, tone. On submit
    calls /draft then redirects to /review/{job_id} (the editor)."""
    return HTMLResponse((STATIC_DIR / "wizard.html").read_text(encoding="utf-8"))


@app.get("/review/{job_id}", response_class=HTMLResponse)
def review_page(job_id: str):
    _job_dir(job_id)
    return HTMLResponse((STATIC_DIR / "review.html").read_text(encoding="utf-8"))


@app.get("/review/{job_id}/state")
def review_state(job_id: str):
    job_dir = _job_dir(job_id)

    try:
        return load_state(job_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No draft for this job yet")


@app.get("/review/{job_id}/video")
def review_video(job_id: str):
    job_dir = _job_dir(job_id)
    candidates = list(job_dir.glob("*_dubbed.mp4"))

    if not candidates:
        raise HTTPException(status_code=404, detail="No dubbed video yet - run /synthesize first")

    return FileResponse(candidates[0], media_type="video/mp4")


@app.get("/review/{job_id}/source-video")
def review_source_video(job_id: str):
    """The original (untranslated) source video, for preview before
    synthesis has produced a dubbed video yet."""

    job_dir = _job_dir(job_id)

    try:
        state = load_state(job_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No draft for this job yet")

    video_path = Path(state["video_path"])

    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Source video no longer exists on disk")

    return FileResponse(video_path, media_type="video/mp4")


@app.get("/review/{job_id}/feedback")
def get_feedback(job_id: str):
    job_dir = _job_dir(job_id)
    feedback_path = job_dir / "feedback.json"

    if not feedback_path.exists():
        return []

    return json.loads(feedback_path.read_text(encoding="utf-8"))


@app.post("/review/{job_id}/feedback")
def post_feedback(job_id: str, feedback: FeedbackIn):
    job_dir = _job_dir(job_id)
    feedback_path = job_dir / "feedback.json"

    comment = feedback.comment.strip()

    if not comment:
        raise HTTPException(status_code=400, detail="comment cannot be empty")

    existing = json.loads(feedback_path.read_text(encoding="utf-8")) if feedback_path.exists() else []

    existing.append({
        "segment_index": feedback.segment_index,
        "comment": comment,
        "created_at": datetime.now(timezone.utc).isoformat(),
    })

    feedback_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"status": "saved", "count": len(existing)}