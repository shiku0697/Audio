"""
Local text-to-speech using Piper (already installed: piper-tts + onnxruntime),
reusing the voice models already present under voices/.

Synthesizes one segment's translated text into a WAV file and reports its
actual rendered duration, which is what timing_service needs as input.
"""

import wave
from pathlib import Path
from typing import Optional

from piper import PiperVoice
from piper.config import SynthesisConfig


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
VOICES_DIR = PROJECT_ROOT / "voices"

# language code -> the Piper voices available for it (file stems under
# voices/), best-supported first. The first entry is that language's
# default, deliberately kept as the single voice each language shipped with
# before multiple voices existed, so old jobs re-synthesize identically.
#
# Each entry is (voice name, label, gender). The gender is what
# voice_match_service matches against the original speaker's pitch when it
# picks a job's voice - it's only set where the Piper voice is documented
# as such, and None where it isn't, rather than guessed from the name.
# Bengali has exactly one Piper voice published, so it has no alternative
# to match to either way.
VOICES = {
    "en": [
        ("en_US-lessac-medium", "Lessac - US, female", "female"),
        ("en_US-ryan-medium", "Ryan - US, male", "male"),
    ],
    "hi": [
        ("hi_IN-priyamvada-medium", "Priyamvada - female", "female"),
        ("hi_IN-rohan-medium", "Rohan - male", "male"),
    ],
    "ru": [
        ("ru_RU-irina-medium", "Irina - female", "female"),
        ("ru_RU-dmitri-medium", "Dmitri - male", "male"),
    ],
    "es": [
        ("es_ES-davefx-medium", "DaveFX - Spain, male", "male"),
        ("es_AR-daniela-high", "Daniela - Argentina, female", "female"),
    ],
    "fr": [
        ("fr_FR-siwis-medium", "Siwis - female", "female"),
        ("fr_FR-tom-medium", "Tom - male", "male"),
    ],
    "de": [
        ("de_DE-thorsten-medium", "Thorsten - male", "male"),
        ("de_DE-kerstin-low", "Kerstin - female", "female"),
    ],
    # Only one Chinese voice: the other published zh_CN voices (chaowen,
    # xiao_ya) declare phoneme_type "pinyin", which Piper can only render
    # via the optional g2pw package - not installed here, so they raise
    # "No module named 'g2pw'" at synthesis. Huayan uses the bundled espeak
    # backend and works. Install g2pw to unlock the others.
    "zh": [
        ("zh_CN-huayan-medium", "Huayan - female", "female"),
    ],
    "bn": [
        ("bn_BD-google-medium", "Google - Bangladesh", None),
    ],
}

# language code -> that language's default voice. Kept as its own mapping
# because callers across main.py use it both to look the default up and as
# the authoritative "do we support dubbing into this language at all?" set.
VOICE_NAMES = {code: entries[0][0] for code, entries in VOICES.items()}

DEFAULT_LANGUAGE_CODE = "ru"

# "Modulation" preset -> multiplier applied to the voice's own default
# noise_scale/noise_w_scale (Piper's real expressiveness controls: noise_scale
# adds pitch/energy variation, noise_w_scale adds phoneme-duration/rhythm
# variation). 1.0 = the voice's normal default.
MODULATION_PRESETS = {
    "flat": (0.5, 0.5),
    "natural": (1.0, 1.0),
    "expressive": (1.4, 1.3),
}
DEFAULT_MODULATION_PRESET = "natural"

def list_voices(language_code: str) -> list[dict]:
    """The voices a language can be dubbed with, as {name, label, gender}
    dicts, default first. The UI no longer picks between them (the voice is
    matched to the original speaker automatically) - it uses this to show
    the label of the voice that was matched."""

    return [
        {"name": name, "label": label, "gender": gender}
        for name, label, gender in VOICES.get(language_code, [])
    ]


def resolve_voice_name(language_code: str, voice_name: Optional[str] = None) -> str:
    """Validate a requested voice against the language that job is dubbing
    into, falling back to that language's default when none is requested.
    Rejecting a mismatch here (rather than letting it load) matters because
    a voice only speaks its own language - handing Hindi text to a Russian
    voice produces confident-sounding gibberish rather than any error."""

    if language_code not in VOICES:
        raise ValueError(
            f"No Piper voice configured for language code '{language_code}'. "
            f"Available: {list(VOICES)}"
        )

    if voice_name is None:
        return VOICE_NAMES[language_code]

    valid = [name for name, _, _ in VOICES[language_code]]

    if voice_name not in valid:
        raise ValueError(
            f"Voice '{voice_name}' isn't available for language "
            f"'{language_code}'. Available: {valid}"
        )

    return voice_name


# Keyed by voice name, not language code: several voices now exist per
# language, and keying by language would hand back whichever one happened
# to load first for that language.
_voices: dict[str, PiperVoice] = {}


def get_voice(language_code: str = DEFAULT_LANGUAGE_CODE, voice_name: Optional[str] = None) -> PiperVoice:
    voice_name = resolve_voice_name(language_code, voice_name)

    if voice_name not in _voices:
        model_path = VOICES_DIR / f"{voice_name}.onnx"
        config_path = VOICES_DIR / f"{voice_name}.onnx.json"

        if not model_path.exists():
            raise ValueError(
                f"Voice '{voice_name}' is configured but not downloaded. "
                f"Fetch it with: python -m piper.download_voices "
                f"--download-dir voices {voice_name}"
            )

        print("Loading Piper voice...")
        print(f"Model  : {model_path.name}")

        _voices[voice_name] = PiperVoice.load(str(model_path), str(config_path))

    return _voices[voice_name]


def resolve_modulation(voice: PiperVoice, preset: str = DEFAULT_MODULATION_PRESET) -> SynthesisConfig:
    """Turn a modulation preset name into a Piper SynthesisConfig, scaled
    off this voice's own default noise_scale/noise_w_scale."""

    if preset not in MODULATION_PRESETS:
        raise ValueError(
            f"Unknown modulation preset '{preset}'. Available: {list(MODULATION_PRESETS)}"
        )

    noise_scale_mult, noise_w_mult = MODULATION_PRESETS[preset]

    return SynthesisConfig(
        noise_scale=voice.config.noise_scale * noise_scale_mult,
        noise_w_scale=voice.config.noise_w_scale * noise_w_mult,
    )


def synthesize_to_wav(
    text: str,
    out_path: Path,
    voice: PiperVoice = None,
    syn_config: SynthesisConfig = None,
) -> Path:
    """
    Synthesize text at the voice's normal (1.0x) speed and write it as a WAV
    file. Returns out_path. syn_config (from resolve_modulation) controls
    expressiveness; omit for the voice's own defaults.
    """

    voice = voice or get_voice()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    chunks = list(voice.synthesize(text, syn_config=syn_config))

    if not chunks:
        raise RuntimeError(f"Piper produced no audio for text: {text!r}")

    sample_rate = chunks[0].sample_rate
    sample_width = chunks[0].sample_width
    sample_channels = chunks[0].sample_channels

    with wave.open(str(out_path), "wb") as wav_file:
        wav_file.setnchannels(sample_channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(sample_rate)

        for chunk in chunks:
            wav_file.writeframes(chunk.audio_int16_bytes)

    return out_path


def get_wav_duration_seconds(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wav_file:
        frames = wav_file.getnframes()
        rate = wav_file.getframerate()
        return frames / float(rate)
