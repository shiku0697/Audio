"""
Picks which preset voice a job is dubbed with by listening to the original
speaker, instead of asking the user to choose one.

The signal is the speaker's median fundamental frequency (pitch) across the
parts of the track where the transcript says someone is actually speaking.
Adult speech splits cleanly enough around ~165 Hz to choose between the
male and female Piper voice each language ships (see VOICES in
tts_service) - that is the only decision made here, deliberately: Piper
presets aren't a spectrum to land anywhere on, they're a short list to pick
from.

Two things matter for the estimate to be trustworthy:

  * Only voiced speech frames count. pyin marks unvoiced/silent frames, and
    including them drags the median toward noise.
  * Music has to be out of the way. On a mixed track with a music bed, pitch
    tracking locks onto the bass line instead of the voice (measured: 85 Hz
    on tracks whose isolated vocals read 220-240 Hz), so the demucs vocals
    stem is used whenever source separation has already run for this job,
    and a mixed track is only a fallback.
"""

from pathlib import Path
from typing import Optional

import librosa
import numpy as np

from app.services.tts_service import VOICES, VOICE_NAMES


# Pitch tracking runs on mono 16 kHz - speech fundamentals live far below
# that Nyquist limit, and downsampling keeps the analysis quick.
ANALYSIS_SAMPLE_RATE = 16000

# Wide enough to cover a deep male voice through a high female one without
# giving the tracker room to lock onto a harmonic instead of the fundamental.
MIN_PITCH_HZ = 60.0
MAX_PITCH_HZ = 400.0

# Speech is sampled, not exhaustively analyzed: the median is stable long
# before the clip ends, and this caps the cost on a long video.
MAX_ANALYSIS_SECONDS = 40.0

# Below this many voiced frames the median is noise, not a speaker.
MIN_VOICED_FRAMES = 100

# The male/female split point for adult speech. Sits between the usual male
# (85-180 Hz) and female (165-255 Hz) ranges.
GENDER_SPLIT_HZ = 165.0


def estimate_speaker_pitch_hz(
    audio_path: Path,
    speech_spans: Optional[list[tuple[float, float]]] = None,
) -> Optional[float]:
    """Median pitch of the speaking voice in audio_path, or None when the
    track holds too little voiced speech to judge (silence, music only, a
    clip that's all noise).

    speech_spans are (start, end) second pairs from the transcript. Passing
    them keeps the analysis inside the parts where someone is actually
    talking, which matters most on a mixed track - the gaps between lines
    are exactly where music-only audio would otherwise be measured.
    """

    audio_path = Path(audio_path)
    samples, sample_rate = librosa.load(str(audio_path), sr=ANALYSIS_SAMPLE_RATE, mono=True)

    speech = _speech_only(samples, sample_rate, speech_spans)

    if speech.size < sample_rate // 2:
        return None

    f0, voiced_flag, _ = librosa.pyin(
        speech,
        fmin=MIN_PITCH_HZ,
        fmax=MAX_PITCH_HZ,
        sr=sample_rate,
        frame_length=1024,
    )

    voiced = f0[np.isfinite(f0) & voiced_flag]

    if voiced.size < MIN_VOICED_FRAMES:
        return None

    return float(np.median(voiced))


def _speech_only(samples: np.ndarray, sample_rate: int, speech_spans) -> np.ndarray:
    """Concatenate just the transcript's speech spans, up to
    MAX_ANALYSIS_SECONDS. Without spans, the head of the track is used."""

    head = samples[: int(MAX_ANALYSIS_SECONDS * sample_rate)]

    if not speech_spans:
        return head

    track_duration = len(samples) / sample_rate
    chunks = []
    collected = 0.0

    for start, end in speech_spans:
        start = max(0.0, start)
        end = min(end, track_duration)

        # Sub-300ms fragments carry too few frames to be worth the seek.
        if end - start < 0.3:
            continue

        chunks.append(samples[int(start * sample_rate): int(end * sample_rate)])
        collected += end - start

        if collected >= MAX_ANALYSIS_SECONDS:
            break

    return np.concatenate(chunks) if chunks else head


def pick_voice_name(language_code: str, pitch_hz: Optional[float]) -> str:
    """The voice this language should be dubbed with for a speaker at
    pitch_hz. Falls back to the language's default voice when the pitch is
    unknown, or when that language has no voice of the matching gender (only
    one voice published, or one whose gender isn't documented)."""

    default = VOICE_NAMES[language_code]

    if pitch_hz is None:
        return default

    wanted = "female" if pitch_hz >= GENDER_SPLIT_HZ else "male"

    for name, _, gender in VOICES.get(language_code, []):
        if gender == wanted:
            return name

    return default


def describe_pitch(pitch_hz: Optional[float]) -> str:
    """One-line summary for the synthesis log."""

    if pitch_hz is None:
        return "speaker pitch unknown (too little voiced speech)"

    side = "female" if pitch_hz >= GENDER_SPLIT_HZ else "male"
    return f"speaker pitch {pitch_hz:.0f} Hz -> {side} range"
