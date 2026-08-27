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
import mimetypes
import re
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from uuid import uuid4

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.services import auth_service
from app.services.transcription_service import transcribe_video
from app.services.translation_service import LANGUAGES, CAPTION_LANGUAGES, TONE_INSTRUCTIONS, DEFAULT_TONE, TRANSLATION_MODELS, DEFAULT_MODEL as DEFAULT_TRANSLATION_MODEL, TRANSLATION_ENGINES, DEFAULT_ENGINE as DEFAULT_TRANSLATION_ENGINE
from app.services.tts_service import VOICE_NAMES, MODULATION_PRESETS, DEFAULT_MODULATION_PRESET, list_voices
from app.services.audio_service import CROP_PRESETS, TONE_PRESETS, ROOM_PRESETS, BACKGROUND_MIX_MODES
from app.services.voice_clone_service import VOICE_CLONE_SUPPORTED_LANGUAGES
from app.services.video_prep_service import (
    ClipPlanError,
    MediaAnalysisError,
    MAX_CLIP_COUNT,
    MIN_CLIP_COUNT,
    analyze_media,
    generate_clips,
    load_clip_metadata,
    plan_clips,
    prep_id_for_source,
)
from app.workers.dubbing_pipeline import (
    run_transcribe_pipeline,
    run_draft_pipeline,
    run_synthesis_pipeline,
    run_retranslate_pipeline,
    update_segment_translation,
    update_segment_overrides,
    update_caption_selection,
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
# Clips cut out of an uploaded file during preparation (crop/trim/split).
# Separate from inputs/ so the original upload is never sitting in the same
# directory as something derived from it - and never overwritten by one.
CLIPS_DIR = PROJECT_ROOT / "data" / "clips"
STATIC_DIR = PROJECT_ROOT / "app" / "static"
LEGACY_INPUT_DIR = PROJECT_ROOT / "input"

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
# Audio-only sources are dubbed by the same pipeline - transcription and
# translation never needed the picture, and synthesis renders the dubbed
# audio onto a plain canvas so the review player/export stay unchanged.
ALLOWED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma"}
ALLOWED_MEDIA_EXTENSIONS = ALLOWED_VIDEO_EXTENSIONS | ALLOWED_AUDIO_EXTENSIONS

INPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CLIPS_DIR.mkdir(parents=True, exist_ok=True)

# Deleting a job moves it here instead of removing it outright - Trash,
# not rm. Purged automatically after TRASH_RETENTION_DAYS (see
# _purge_expired_trash), same "Recently Deleted" pattern as Photos/Mail/
# Notes, so a wrong click never means permanent data loss.
TRASH_DIR = PROJECT_ROOT / "data" / "trash"
TRASH_DIR.mkdir(parents=True, exist_ok=True)
TRASH_RETENTION_DAYS = 30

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

    if extension not in ALLOWED_MEDIA_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported media format: {extension}",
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
    """Save an audio or video file uploaded from the Studio UI so /draft can
    dub it - same save pattern as /transcribe, but returns a path for /draft
    instead of running transcription immediately."""

    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    extension = Path(file.filename).suffix.lower()

    if extension not in ALLOWED_MEDIA_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported media format: {extension}")

    upload_id = uuid4().hex[:12]
    saved_path = INPUT_DIR / f"{upload_id}{extension}"

    with saved_path.open("wb") as buffer:
        while chunk := await file.read(1024 * 1024):
            buffer.write(chunk)

    print(f"Uploaded media: {file.filename} -> {saved_path}")

    # Analyzed here rather than in a second round trip, so the preparation
    # controls (crop bounds, trim range, "this has no audio track") can be
    # drawn the moment the file lands. Metadata only - ffprobe reads the
    # header, never the whole file, so a 4GB upload costs the same as a 4MB
    # one. A file that can't be read at all is rejected now instead of
    # failing deep inside transcription later.
    try:
        media_info = analyze_media(saved_path)
    except MediaAnalysisError as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))

    return {
        "uploaded_video_path": str(saved_path.relative_to(PROJECT_ROOT)),
        "display_name": file.filename,
        "is_audio": extension in ALLOWED_AUDIO_EXTENSIONS,
        "prep_id": prep_id_for_source(saved_path),
        "media_info": media_info,
    }


@app.get("/options")
def get_options():
    videos = [
        {
            "filename": p.name,
            "size_bytes": p.stat().st_size,
            "is_audio": p.suffix.lower() in ALLOWED_AUDIO_EXTENSIONS,
        }
        for p in sorted(LEGACY_INPUT_DIR.glob("*"))
        if p.suffix.lower() in ALLOWED_MEDIA_EXTENSIONS
    ]

    return {
        "videos": videos,
        "languages": [
            {"code": code, "name": name}
            for code, name in LANGUAGES.items()
            if code in VOICE_NAMES  # only languages we actually have a TTS voice for
        ],
        # Every language a caption track can be produced in - much longer
        # than "languages" above, since a caption needs no TTS voice. Dub
        # languages first (see CAPTION_LANGUAGES), so the language someone
        # just dubbed into is the obvious first caption choice too.
        "caption_languages": [
            {"code": code, "name": name} for code, name in CAPTION_LANGUAGES.items()
        ],
        "tones": list(TONE_INSTRUCTIONS.keys()),
        "default_tone": DEFAULT_TONE,
        "translation_models": [
            {"code": code, "name": name} for code, name in TRANSLATION_MODELS.items()
        ],
        "default_translation_model": DEFAULT_TRANSLATION_MODEL,
        "translation_engines": [
            {"code": code, "name": name} for code, name in TRANSLATION_ENGINES.items()
        ],
        "default_translation_engine": DEFAULT_TRANSLATION_ENGINE,
        # Keyed by language code so the review UI can name the voice a job
        # was matched with, without another round trip. Not a picker - the
        # voice is matched to the original speaker, not chosen.
        "voices": {code: list_voices(code) for code in VOICE_NAMES},
        "modulation_presets": list(MODULATION_PRESETS.keys()),
        "default_modulation_preset": DEFAULT_MODULATION_PRESET,
        "crop_presets": list(CROP_PRESETS.keys()),
        "tone_presets": list(TONE_PRESETS.keys()),
        "room_presets": list(ROOM_PRESETS.keys()),
        "background_mix_modes": BACKGROUND_MIX_MODES,
        "voice_clone_supported_languages": VOICE_CLONE_SUPPORTED_LANGUAGES,
        # How many clips the preparation step will let someone ask for. A
        # flat project-level range - deliberately not derived from the
        # video's duration.
        "min_clip_count": MIN_CLIP_COUNT,
        "max_clip_count": MAX_CLIP_COUNT,
    }


class DraftIn(BaseModel):
    video_filename: Optional[str] = None          # existing file under input/
    uploaded_video_path: Optional[str] = None      # path returned by /upload, takes priority
    # Omitted (or null) means "transcribe only, pick a language later" - the
    # Studio wizard's flow. Still required in spirit for anyone who wants
    # the old one-call transcribe+translate behavior; provide it and
    # nothing else here changes.
    target_language_code: Optional[str] = None
    tone: str = DEFAULT_TONE
    translation_model: str = DEFAULT_TRANSLATION_MODEL
    translation_engine: str = DEFAULT_TRANSLATION_ENGINE
    remove_filler_words: bool = False
    burn_captions: bool = False
    dubbing_adaptation: bool = False


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _media_type_for(path: Path) -> str:
    guessed, _ = mimetypes.guess_type(path.name)

    if guessed:
        return guessed

    return "audio/mpeg" if path.suffix.lower() in ALLOWED_AUDIO_EXTENSIONS else "video/mp4"


def _resolve_video_path(video_filename: Optional[str], uploaded_video_path: Optional[str]) -> Path:
    if uploaded_video_path:
        video_path = (PROJECT_ROOT / uploaded_video_path).resolve()

        # Uploads and the clips cut from them are both valid sources for a
        # dub - a clip is what /draft is pointed at once the user has
        # prepared their video. Anything outside those two directories is a
        # path traversal attempt, not a source.
        allowed_roots = (INPUT_DIR.resolve(), CLIPS_DIR.resolve())

        if not any(_is_within(video_path, root) for root in allowed_roots):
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
    """Serves an existing input/ file or a just-uploaded one, for the
    wizard's preview player before a job exists. Audio sources are served
    with an audio content type so the wizard's <audio> player accepts them."""

    video_path = _resolve_video_path(video_filename, uploaded_video_path)
    return FileResponse(video_path, media_type=_media_type_for(video_path))


# ============================================================
# VIDEO PREPARATION - crop / trim / equal split
#
# Sits between /upload and /draft: the user frames and cuts their source
# into clips, then each clip goes through the existing dubbing pipeline on
# its own. Three endpoints, deliberately split by cost:
#
#   GET  /media-info            what is this file (ffprobe, instant)
#   POST /prepare/preview-clips where would the cuts fall (arithmetic, instant)
#   POST /prepare/create-clips  actually cut them (ffmpeg, slow)
#
# The UI can call the first two as often as it likes while the user drags
# handles around; only the last one writes anything.
# ============================================================

class CropIn(BaseModel):
    enabled: bool = True
    x: float
    y: float
    width: float
    height: float


class TrimIn(BaseModel):
    start: Optional[float] = None
    end: Optional[float] = None


class PrepareIn(BaseModel):
    video_filename: Optional[str] = None
    uploaded_video_path: Optional[str] = None
    crop: Optional[CropIn] = None
    trim: Optional[TrimIn] = None
    clip_count: int = 1


def _analyze_or_400(media_path: Path) -> dict:
    try:
        return analyze_media(media_path)
    except MediaAnalysisError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _plan_or_400(payload: PrepareIn, media_info: dict) -> dict:
    try:
        return plan_clips(
            media_info,
            crop=payload.crop.model_dump() if payload.crop else None,
            trim=payload.trim.model_dump() if payload.trim else None,
            clip_count=payload.clip_count,
        )
    except ClipPlanError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/media-info")
def media_info(video_filename: Optional[str] = None, uploaded_video_path: Optional[str] = None):
    """Duration, dimensions, frame rate, codecs and whether there's an audio
    track - for a file already on disk (an existing library file, or an
    upload from a previous visit). Fresh uploads get this back from /upload
    directly."""

    media_path = _resolve_video_path(video_filename, uploaded_video_path)

    return {
        "prep_id": prep_id_for_source(media_path),
        "media_info": _analyze_or_400(media_path),
    }


@app.post("/prepare/preview-clips")
def preview_clips(payload: PrepareIn):
    """Where the cuts would fall for this crop/trim/clip-count, without
    cutting anything. Safe to call on every slider move - no ffmpeg runs
    here, so the UI can show live boundaries at no cost."""

    media_path = _resolve_video_path(payload.video_filename, payload.uploaded_video_path)
    info = _analyze_or_400(media_path)

    return {
        "prep_id": prep_id_for_source(media_path),
        "media_info": info,
        **_plan_or_400(payload, info),
    }


@app.post("/prepare/create-clips")
def create_clips(payload: PrepareIn):
    """Cut the real clip files. Re-running this for the same source replaces
    that source's previous clips (same prep_id directory) - the original
    upload is only ever read."""

    media_path = _resolve_video_path(payload.video_filename, payload.uploaded_video_path)
    info = _analyze_or_400(media_path)

    # Validated before any encoding starts, so a bad crop or an impossible
    # clip count costs nothing and leaves no half-written clip set behind.
    _plan_or_400(payload, info)

    prep_id = prep_id_for_source(media_path)

    print()
    print("=" * 60)
    print("VIDEO PREPARATION - CREATE CLIPS")
    print(f"Prep ID  : {prep_id}")
    print(f"Source   : {media_path}")
    print(f"Crop     : {payload.crop.model_dump() if payload.crop else 'none'}")
    print(f"Trim     : {payload.trim.model_dump() if payload.trim else 'whole file'}")
    print(f"Clips    : {payload.clip_count}")
    print("=" * 60)

    try:
        metadata = generate_clips(
            media_path,
            CLIPS_DIR / prep_id,
            info,
            crop=payload.crop.model_dump() if payload.crop else None,
            trim=payload.trim.model_dump() if payload.trim else None,
            clip_count=payload.clip_count,
            source_display_name=media_path.name,
        )
    except ClipPlanError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        # Raw ffmpeg output goes to the log; the user gets a sentence.
        print("CREATE CLIPS ERROR:", exc)
        raise HTTPException(status_code=500, detail="Unable to generate the selected clips. Please try again.")

    return _clip_set_response(metadata)


def _clip_set_response(metadata: dict) -> dict:
    """Clip metadata with the paths the browser needs: one to play the clip,
    one to hand to /draft."""

    clips = [
        {
            **clip,
            "preview_url": f"/prepare/{metadata['prep_id']}/clips/{clip['clip_id']}/file",
            "source_path": str(Path(clip["path"]).relative_to(PROJECT_ROOT)),
        }
        for clip in metadata["clips"]
    ]

    return {**metadata, "clips": clips}


@app.get("/prepare/{prep_id}/clips")
def get_clips(prep_id: str):
    """The clip set previously created for this source, if any."""

    try:
        metadata = load_clip_metadata(_prep_dir(prep_id))
    except (FileNotFoundError, json.JSONDecodeError):
        raise HTTPException(status_code=404, detail="No clips have been created for this video yet")

    return _clip_set_response(metadata)


@app.get("/prepare/{prep_id}/clips/{clip_id}/file")
def get_clip_file(prep_id: str, clip_id: str):
    """Serves one generated clip so it can be previewed in the browser."""

    if not re.fullmatch(r"clip_\d{3}", clip_id):
        raise HTTPException(status_code=400, detail="Invalid clip id")

    clip_path = _prep_dir(prep_id) / f"{clip_id}.mp4"

    if not clip_path.is_file():
        raise HTTPException(status_code=404, detail=f"No such clip: {clip_id}")

    return FileResponse(clip_path, media_type="video/mp4")


def _source_clip_for(video_path: Path) -> Optional[dict]:
    """The clip record for a path under data/clips, or None for anything
    else (a plain upload, a library file). Missing or unreadable metadata is
    not an error - the dub works fine without provenance."""

    if not _is_within(video_path.resolve(), CLIPS_DIR.resolve()):
        return None

    try:
        metadata = load_clip_metadata(video_path.parent)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None

    clip = next((c for c in metadata["clips"] if c["file"] == video_path.name), None)

    if clip is None:
        return None

    return {
        "prep_id": metadata["prep_id"],
        "clip_id": clip["clip_id"],
        "index": clip["index"],
        "clip_count": metadata["clip_count"],
        "start": clip["start"],
        "end": clip["end"],
        "duration": clip["duration"],
        "crop": clip["crop"],
        "source_video": metadata["source_path"],
        "source_display_name": metadata["source_display_name"],
    }


def _prep_dir(prep_id: str) -> Path:
    prep_dir = (CLIPS_DIR / prep_id).resolve()

    if not _is_within(prep_dir, CLIPS_DIR.resolve()):
        raise HTTPException(status_code=400, detail="Invalid prep id")

    if not prep_dir.is_dir():
        raise HTTPException(status_code=404, detail="No clips have been created for this video yet")

    return prep_dir


@app.post("/draft")
def draft(payload: DraftIn):
    """Without target_language_code: transcribe only (the Studio wizard's
    flow) - fast, no Ollama calls, status="transcribed". Pick a language
    afterwards via POST /review/{job_id}/language, which works on a job in
    either status (see run_retranslate_pipeline).

    With target_language_code: the original one-call transcribe + translate
    behavior, unchanged, for any caller that wants it in a single request."""

    video_path = _resolve_video_path(payload.video_filename, payload.uploaded_video_path)

    # A clip prepared by the crop/trim step carries its provenance into the
    # job, so the editor and any later reprocessing can say which part of
    # which original video this dub came from. Read off disk rather than
    # taken from the request - the client can't invent it.
    source_clip = _source_clip_for(video_path)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    if payload.target_language_code is None:
        job_id = f"{_slugify(video_path.stem)}_{timestamp}"

        print()
        print("=" * 60)
        print("DUBBING STUDIO - TRANSCRIBE")
        print(f"Job ID   : {job_id}")
        print(f"Video    : {video_path}")
        print("=" * 60)

        try:
            state = run_transcribe_pipeline(
                video_path=str(video_path),
                output_dir=str(OUTPUT_DIR / job_id),
                source_clip=source_clip,
            )
        except Exception as exc:
            print("TRANSCRIBE ERROR:", exc)
            raise HTTPException(status_code=500, detail=str(exc))

        return {"job_id": job_id, "review_url": f"/review/{job_id}", **state}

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

    if payload.translation_engine not in TRANSLATION_ENGINES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown translation_engine. Available: {list(TRANSLATION_ENGINES)}",
        )

    job_id = f"{_slugify(video_path.stem)}_{payload.target_language_code}_{payload.tone}_{timestamp}"

    print()
    print("=" * 60)
    print("DUBBING STUDIO - DRAFT")
    print(f"Job ID   : {job_id}")
    print(f"Video    : {video_path}")
    print(f"Language : {payload.target_language_code}")
    print(f"Tone     : {payload.tone}")
    print(f"Model    : {payload.translation_model}")
    print(f"Engine   : {payload.translation_engine}")
    print(f"Fillers  : {'removed' if payload.remove_filler_words else 'kept'}")
    print(f"Captions : {payload.burn_captions}")
    print("=" * 60)

    try:
        state = run_draft_pipeline(
            video_path=str(video_path),
            output_dir=str(OUTPUT_DIR / job_id),
            target_language_code=payload.target_language_code,
            tone=payload.tone,
            translation_model=payload.translation_model,
            translation_engine=payload.translation_engine,
            remove_filler_words=payload.remove_filler_words,
            burn_captions=payload.burn_captions,
            dubbing_adaptation=payload.dubbing_adaptation,
            source_clip=source_clip,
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
    translation_engine: Optional[str] = None
    remove_filler_words: Optional[bool] = None
    dubbing_adaptation: Optional[bool] = None


@app.post("/review/{job_id}/language")
def change_language(job_id: str, payload: LanguageChangeIn):
    """Translate this job's already-transcribed segments into a target
    language, without re-running transcription - the *first* translation
    for a job created via /draft with no language yet (status="transcribed"),
    and equally how a later language change works (status="draft" or
    "synthesized"). Either way, resets the job to draft status - call
    /synthesize afterwards to generate audio in the chosen language/voice."""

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

    if payload.translation_engine is not None and payload.translation_engine not in TRANSLATION_ENGINES:
        raise HTTPException(status_code=400, detail=f"Unknown translation_engine. Available: {list(TRANSLATION_ENGINES)}")

    try:
        state = run_retranslate_pipeline(
            job_dir, payload.target_language_code,
            tone=payload.tone,
            translation_model=payload.translation_model,
            translation_engine=payload.translation_engine,
            remove_filler_words=payload.remove_filler_words,
            dubbing_adaptation=payload.dubbing_adaptation,
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No draft found for this job yet")
    except Exception as exc:
        print("LANGUAGE CHANGE ERROR:", exc)
        raise HTTPException(status_code=500, detail=str(exc))

    return {"job_id": job_id, "review_url": f"/review/{job_id}", **state}


class CaptionSelectionIn(BaseModel):
    caption_languages: list[str] = []
    burn_caption_language: Optional[str] = None


@app.post("/review/{job_id}/captions")
def set_captions(job_id: str, payload: CaptionSelectionIn):
    """Which languages this job is captioned in, and which one (if any) is
    burned into the picture - independent of the dub's own language, so
    this can be called any time after transcription, not just once a
    language has been picked."""

    job_dir = _job_dir(job_id)

    try:
        state = update_caption_selection(
            job_dir, payload.caption_languages, payload.burn_caption_language,
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No draft found for this job yet")
    except Exception as exc:
        print("CAPTIONS ERROR:", exc)
        raise HTTPException(status_code=500, detail=str(exc))

    return state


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
    # None means "use whatever the captions step already decided" (see
    # POST /review/{job_id}/captions) - captions are their own step now,
    # not a synthesize-time toggle. Pass true/false to override explicitly.
    burn_captions: Optional[bool] = None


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
    print(f"Voice      : (matched to the original speaker)")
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
    except ValueError as exc:
        # The pipeline raises ValueError for rejected settings (an unknown
        # voice, a voice that doesn't match the job's language, an unknown
        # preset) - those are bad requests, not server faults.
        print("SYNTHESIZE REJECTED:", exc)
        raise HTTPException(status_code=400, detail=str(exc))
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
            "source_clip": state.get("source_clip"),
        })

    return jobs


def _trash_meta_path(trashed_dir: Path) -> Path:
    return trashed_dir / "_trash_meta.json"


def _purge_expired_trash() -> None:
    """Permanently removes anything that's been in the trash longer than
    TRASH_RETENTION_DAYS. Called opportunistically from the trash-related
    endpoints rather than on a scheduler - this app has no background
    worker process to run one in."""

    cutoff = datetime.now(timezone.utc) - timedelta(days=TRASH_RETENTION_DAYS)

    for trashed_dir in TRASH_DIR.iterdir():
        if not trashed_dir.is_dir():
            continue

        meta_path = _trash_meta_path(trashed_dir)

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            deleted_at = datetime.fromisoformat(meta["deleted_at"])
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            continue  # malformed entry - leave it rather than guess

        if deleted_at < cutoff:
            shutil.rmtree(trashed_dir, ignore_errors=True)


@app.delete("/jobs/{job_id}")
def delete_job(job_id: str):
    """Moves a job's output directory to Trash instead of deleting it -
    recoverable via POST /jobs/{job_id}/restore until it's purged after
    TRASH_RETENTION_DAYS. The original upload under data/inputs/ is left
    alone - other jobs may still reference it."""

    job_dir = _job_dir(job_id)
    trashed_dir = TRASH_DIR / job_id

    if trashed_dir.exists():
        raise HTTPException(status_code=409, detail="A trashed job with this id already exists")

    shutil.move(str(job_dir), str(trashed_dir))
    _trash_meta_path(trashed_dir).write_text(
        json.dumps({"deleted_at": datetime.now(timezone.utc).isoformat()}), encoding="utf-8",
    )

    return {"status": "trashed", "job_id": job_id, "retention_days": TRASH_RETENTION_DAYS}


@app.get("/jobs/trash")
def list_trash():
    _purge_expired_trash()

    jobs = []

    for trashed_dir in sorted(TRASH_DIR.iterdir(), reverse=True):
        state_path = trashed_dir / "state.json"

        if not trashed_dir.is_dir() or not state_path.exists():
            continue

        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            meta = json.loads(_trash_meta_path(trashed_dir).read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, KeyError):
            continue

        deleted_at = datetime.fromisoformat(meta["deleted_at"])
        days_left = TRASH_RETENTION_DAYS - (datetime.now(timezone.utc) - deleted_at).days
        video_path = state.get("video_path") or ""

        jobs.append({
            "job_id": trashed_dir.name,
            "video_filename": Path(video_path).name if video_path else None,
            "target_language_code": state.get("target_language_code"),
            "target_language_name": state.get("target_language_name"),
            "deleted_at": meta["deleted_at"],
            "days_left": max(0, days_left),
        })

    return jobs


@app.post("/jobs/{job_id}/restore")
def restore_job(job_id: str):
    trashed_dir = TRASH_DIR / job_id

    if not trashed_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"No trashed job found: {job_id}")

    restored_dir = OUTPUT_DIR / job_id

    if restored_dir.exists():
        raise HTTPException(status_code=409, detail="A job with this id already exists outside the trash")

    _trash_meta_path(trashed_dir).unlink(missing_ok=True)
    shutil.move(str(trashed_dir), str(restored_dir))

    return {"status": "restored", "job_id": job_id}


@app.delete("/jobs/trash/{job_id}")
def delete_trash_permanently(job_id: str):
    trashed_dir = TRASH_DIR / job_id

    if not trashed_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"No trashed job found: {job_id}")

    shutil.rmtree(trashed_dir)

    return {"status": "deleted", "job_id": job_id}


@app.get("/review", response_class=HTMLResponse)
def review_index():
    """Home dashboard: sidebar + Create card + Recent Projects grid,
    populated client-side from /jobs."""
    return HTMLResponse((STATIC_DIR / "dashboard.html").read_text(encoding="utf-8"))


@app.get("/trash", response_class=HTMLResponse)
def trash_page():
    """Recently Deleted: trashed jobs, restorable until they're purged
    after TRASH_RETENTION_DAYS. Populated client-side from /jobs/trash."""
    return HTMLResponse((STATIC_DIR / "trash.html").read_text(encoding="utf-8"))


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

    return FileResponse(video_path, media_type=_media_type_for(video_path))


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