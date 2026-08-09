"""
Independent timing/pacing engine for the dubbing pipeline.

Given original transcript segments (start/end) and a TTS-generated duration
per segment, decides how much to speed up/slow down that audio so it lands
inside its original time slot without overlapping the next segment.

Does not call any TTS engine or generate audio - pure arithmetic. Callers
pass tts_duration_seconds in after running their own TTS step.
"""

from dataclasses import dataclass
from typing import Optional


# ============================================================
# CONFIG
# ============================================================

@dataclass
class TimingConfig:
    min_speed_factor: float = 0.85   # never slow audio down more than this
    max_speed_factor: float = 1.25   # never speed audio up more than this
    epsilon_seconds: float = 0.01    # tolerance for float comparisons


# ============================================================
# INPUT / OUTPUT SHAPES
# ============================================================

@dataclass
class TranscriptSegment:
    index: int
    start: float
    end: float
    text: str = ""

    @property
    def target_duration(self) -> float:
        return self.end - self.start


@dataclass
class SegmentTimingResult:
    index: int
    start: float
    end: float
    text: str

    target_duration: float        # original slot length (end - start)
    available_duration: float     # hard ceiling before next segment starts
    tts_duration: float           # TTS output duration at normal (1.0x) speed

    required_speed_factor: float  # tts_duration / target_duration
    applied_speed_factor: float   # required, clamped to config limits
    adjusted_duration: float      # tts_duration / applied_speed_factor

    fits: bool                    # adjusted_duration <= available_duration
    overflow_seconds: float       # max(0, adjusted_duration - available_duration)
    clamped: bool                 # True if required_speed_factor hit a limit


# ============================================================
# CORE
# ============================================================

def build_segments(segments_data: list[dict]) -> list[TranscriptSegment]:
    return [
        TranscriptSegment(
            index=i,
            start=s["start"],
            end=s["end"],
            text=s.get("text", ""),
        )
        for i, s in enumerate(segments_data)
    ]


def calculate_available_duration(
    segment: TranscriptSegment,
    next_segment: Optional[TranscriptSegment],
    video_duration: Optional[float] = None,
) -> float:
    """
    Hard ceiling this segment's dubbed audio may occupy, measured from this
    segment's own start time.

    If there is a next segment, audio may never run past that segment's
    start - that is the overlap this module exists to prevent. The last
    segment falls back to video_duration if known, otherwise its own
    original duration.
    """
    if next_segment is not None:
        return next_segment.start - segment.start

    if video_duration is not None:
        return video_duration - segment.start

    return segment.target_duration


def calculate_segment_timing(
    segment: TranscriptSegment,
    tts_duration: float,
    next_segment: Optional[TranscriptSegment],
    config: TimingConfig,
    video_duration: Optional[float] = None,
) -> SegmentTimingResult:

    target_duration = segment.target_duration
    available_duration = calculate_available_duration(segment, next_segment, video_duration)

    required_speed_factor = (
        tts_duration / target_duration
        if target_duration > 0
        else config.max_speed_factor
    )

    applied_speed_factor = min(
        max(required_speed_factor, config.min_speed_factor),
        config.max_speed_factor,
    )

    adjusted_duration = tts_duration / applied_speed_factor

    fits = adjusted_duration <= available_duration + config.epsilon_seconds
    overflow_seconds = max(0.0, adjusted_duration - available_duration)

    return SegmentTimingResult(
        index=segment.index,
        start=segment.start,
        end=segment.end,
        text=segment.text,
        target_duration=target_duration,
        available_duration=available_duration,
        tts_duration=tts_duration,
        required_speed_factor=required_speed_factor,
        applied_speed_factor=applied_speed_factor,
        adjusted_duration=adjusted_duration,
        fits=fits,
        overflow_seconds=overflow_seconds,
        clamped=abs(applied_speed_factor - required_speed_factor) > config.epsilon_seconds,
    )


def calculate_batch_timing(
    segments_data: list[dict],
    tts_durations: list[float],
    config: Optional[TimingConfig] = None,
    video_duration: Optional[float] = None,
) -> list[SegmentTimingResult]:

    if len(segments_data) != len(tts_durations):
        raise ValueError("segments_data and tts_durations must be the same length")

    config = config or TimingConfig()
    segments = build_segments(segments_data)

    results = []

    for i, segment in enumerate(segments):
        next_segment = segments[i + 1] if i + 1 < len(segments) else None

        results.append(
            calculate_segment_timing(
                segment=segment,
                tts_duration=tts_durations[i],
                next_segment=next_segment,
                config=config,
                video_duration=video_duration,
            )
        )

    return results
