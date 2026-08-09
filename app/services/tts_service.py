"""
Local text-to-speech using Piper (already installed: piper-tts + onnxruntime),
reusing the voice models already present under voices/.

Synthesizes one segment's translated text into a WAV file and reports its
actual rendered duration, which is what timing_service needs as input.
"""

import wave
from pathlib import Path

from piper import PiperVoice
from piper.config import SynthesisConfig


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
VOICES_DIR = PROJECT_ROOT / "voices"

# language code -> Piper voice name (file stem under voices/)
VOICE_NAMES = {
    "en": "en_US-lessac-medium",
    "hi": "hi_IN-priyamvada-medium",
    "ru": "ru_RU-irina-medium",
    "es": "es_ES-davefx-medium",
    "fr": "fr_FR-siwis-medium",
    "de": "de_DE-thorsten-medium",
    "bn": "bn_BD-google-medium",
}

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

_voices: dict[str, PiperVoice] = {}


def get_voice(language_code: str = DEFAULT_LANGUAGE_CODE) -> PiperVoice:
    if language_code not in _voices:
        voice_name = VOICE_NAMES.get(language_code)

        if voice_name is None:
            raise ValueError(
                f"No Piper voice configured for language code '{language_code}'. "
                f"Available: {list(VOICE_NAMES)}"
            )

        model_path = VOICES_DIR / f"{voice_name}.onnx"
        config_path = VOICES_DIR / f"{voice_name}.onnx.json"

        print("Loading Piper voice...")
        print(f"Model  : {model_path.name}")

        _voices[language_code] = PiperVoice.load(str(model_path), str(config_path))

    return _voices[language_code]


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
