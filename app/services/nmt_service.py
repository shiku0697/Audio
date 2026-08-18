"""
Dedicated neural machine translation, replacing the general-purpose chat LLM
for the actual translating.

Why a separate engine at all: the Ollama path (translation_service.py) asks
a general instruction-tuned model to translate as one of many skills, and on
short subtitle lines it invents words - "Fluffy." came back as a coined
non-word that read as "Whirlwind", identically across repeated runs and
regardless of how much context the prompt carried. That is a limit of the
model, not the prompt. A purpose-built translation model has no such failure
mode because generating fluent-but-unrelated text is not something it can do.

Runs on CTranslate2 rather than torch, for two reasons specific to this
machine: the installed torch is CPU-only (torch.cuda.is_available() is
False), while CTranslate2 already drives Whisper on the GPU, and its int8
quantisation puts a 600M-parameter model in roughly 600MB - which matters on
a 4GB card that also has to hold Whisper.

Ollama is still used, but only as the judge: back-translating a line to
check meaning is exactly the kind of open-ended language work a chat model is
good at.
"""

from pathlib import Path
from typing import Optional

from app.utils.cuda import setup_cuda_dlls

# CTranslate2 needs the CUDA/cuDNN DLLs on the search path before it can see
# the GPU, the same way the transcription service does.
setup_cuda_dlls()

import ctranslate2
import transformers


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

# Converted models, best first - whichever is present on disk gets used.
#
# 1.3B is preferred on measured quality, not on parameter count: on the same
# 10-line Hindi job it produced the better line 5 times to 600M's 1, with 4
# ties. The difference that matters most is that it recognises a brand name
# as a name ("Feastables" stayed "Feastables", where 600M rendered it as the
# word for "festival"). At int8 it is 1.3GB against 600M's 636MB and showed
# no speed penalty on this GPU.
#
# 600M is kept as the fallback so a checkout without the larger model still
# translates rather than failing.
NLLB_MODELS = [
    ("facebook/nllb-200-distilled-1.3B", MODELS_DIR / "nllb-200-distilled-1.3B-ct2"),
    ("facebook/nllb-200-distilled-600M", MODELS_DIR / "nllb-200-distilled-600M-ct2"),
]


def _resolve_model() -> tuple[Optional[str], Optional[Path]]:
    """The best converted model actually present, or (None, None)."""

    for model_id, directory in NLLB_MODELS:
        if (directory / "model.bin").exists():
            return model_id, directory

    return None, None

# App language code -> NLLB's FLORES-200 code (language + script). NLLB
# needs the script spelled out because several of its languages are written
# in more than one.
#
# The first block is the languages this app can *dub* into - one entry per
# Piper voice. The second is caption-only: NLLB translates all 200 of its
# languages equally well whether or not a text-to-speech voice exists for
# them, and a caption track needs no voice. Adding one here is all it takes
# to offer subtitles in it.
NLLB_LANGUAGE_CODES = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "ru": "rus_Cyrl",
    "zh": "zho_Hans",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "bn": "ben_Beng",

    # Caption-only (no TTS voice shipped for these).
    "ar": "arb_Arab",
    "pt": "por_Latn",
    "it": "ita_Latn",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "tr": "tur_Latn",
    "id": "ind_Latn",
    "vi": "vie_Latn",
    "nl": "nld_Latn",
    "pl": "pol_Latn",
    "uk": "ukr_Cyrl",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "mr": "mar_Deva",
    "gu": "guj_Gujr",
    "pa": "pan_Guru",
    "ur": "urd_Arab",
    "ml": "mal_Mlym",
}

DEFAULT_SOURCE_LANGUAGE = "en"

# Beam search rather than greedy: on one-line subtitles the first-choice
# token is often a transliteration of the source word, and another beam
# frequently carries the real target-language term instead. Widened from 4
# to 8 after 8 produced the better rendering of "Look at that".
BEAM_SIZE = 8

# How many candidates to keep for reranking (see translate_batch). Must not
# exceed BEAM_SIZE.
NUM_HYPOTHESES = 4

_translator: Optional["ctranslate2.Translator"] = None
# One tokenizer per source language: NLLB encodes the source language as a
# tag on the input, so a tokenizer built for English mislabels Hindi text
# and the model translates from the wrong language.
_tokenizers: dict[str, object] = {}
_device: Optional[str] = None
_compute_type: Optional[str] = None


def is_available() -> bool:
    """Whether a converted model is actually on disk. Callers use this to
    fall back to the LLM path rather than failing a job outright."""

    return _resolve_model()[1] is not None


def supported_languages() -> list[str]:
    return [code for code in NLLB_LANGUAGE_CODES if code != "en"]


def _load(source_language_code: str = DEFAULT_SOURCE_LANGUAGE):
    """Loaded once and kept, because loading costs far more than translating
    - the model is read from disk and uploaded to the GPU each time."""

    global _translator, _device, _compute_type

    source_tag = NLLB_LANGUAGE_CODES.get(source_language_code)

    if source_tag is None:
        raise ValueError(
            f"NLLB has no configured code for source language "
            f"'{source_language_code}'. Available: {sorted(NLLB_LANGUAGE_CODES)}"
        )

    if _translator is not None:
        return _translator, _tokenizer_for(source_tag)

    model_id, model_dir = _resolve_model()

    if model_dir is None:
        wanted_id, wanted_dir = NLLB_MODELS[0]
        raise RuntimeError(
            f"No converted NLLB model found under {MODELS_DIR}. Convert one with:\n"
            f"  python -m ctranslate2.converters.transformers "
            f"--model {wanted_id} --output_dir {wanted_dir} --quantization int8"
        )

    # The tokenizer is read from beside the converted model rather than from
    # the HuggingFace cache. Reading it from the cache made translation
    # depend on a directory outside the project that the user is free to
    # clear, and on having a network connection the first time - neither of
    # which should be true of a tool whose point is running locally.
    vendored_tokenizer = model_dir / "tokenizer"
    _tokenizer_source = str(vendored_tokenizer) if vendored_tokenizer.exists() else model_id
    globals()["_TOKENIZER_SOURCE"] = _tokenizer_source

    # float16 preferred over the smaller int8: int8 measurably degraded
    # output (it turned "let's make" into a broken "in order to make" that
    # fp16 got right), and fp16 still leaves headroom next to Whisper -
    # both resident peaked at 3886MB of this card's 4096MB. int8 remains
    # the fallback if that headroom ever isn't there.
    if ctranslate2.get_cuda_device_count() > 0:
        attempts = [("cuda", "float16"), ("cuda", "int8_float16")]
    else:
        attempts = [("cpu", "int8")]

    last_error = None

    for device, compute_type in attempts:
        try:
            print(f"Loading translation model {model_dir.name} ({device}, {compute_type})...")
            _translator = ctranslate2.Translator(str(model_dir), device=device, compute_type=compute_type)
            _device, _compute_type = device, compute_type
            break
        except Exception as exc:  # out of memory, unsupported type
            print(f"  {compute_type} unavailable ({exc}); trying the next option")
            last_error = exc
    else:
        raise RuntimeError(f"Could not load the translation model: {last_error}")

    return _translator, _tokenizer_for(source_tag)


def _tokenizer_for(source_tag: str):
    """A tokenizer tagged with this source language, built once per language."""

    if source_tag not in _tokenizers:
        _tokenizers[source_tag] = transformers.AutoTokenizer.from_pretrained(
            globals()["_TOKENIZER_SOURCE"], src_lang=source_tag
        )

    return _tokenizers[source_tag]


def unload() -> None:
    """Release the model's GPU memory. Called once a job's translating is
    done, for the same reason the Ollama model is unloaded there: Whisper
    and this model together do not comfortably fit in 4GB."""

    global _translator, _device, _compute_type

    _translator = None
    _tokenizers.clear()
    _device = None
    _compute_type = None


def _decode(tokenizer, hypothesis) -> str:
    # The first token is the target-language tag forced as the prefix; it is
    # not part of the sentence.
    return tokenizer.decode(
        tokenizer.convert_tokens_to_ids(hypothesis[1:]), skip_special_tokens=True
    ).strip()


def _raw_translate(texts: list[str], source_language_code: str, target_tag: str, num_hypotheses: int):
    translator, tokenizer = _load(source_language_code)
    tokenized = [tokenizer.convert_ids_to_tokens(tokenizer.encode(t.strip())) for t in texts]

    results = translator.translate_batch(
        tokenized,
        target_prefix=[[target_tag]] * len(tokenized),
        beam_size=BEAM_SIZE,
        num_hypotheses=num_hypotheses,
        max_batch_size=8,
    )

    return results, tokenizer


def translate_batch(
    texts: list[str],
    target_language_code: str,
    source_language_code: str = DEFAULT_SOURCE_LANGUAGE,
    rerank: bool = True,
) -> list[dict]:
    """Translate lines into target_language_code, preserving order and length
    so results can be zipped straight back onto their segments.

    Returns one {"text", "back_translation"} dict per input. Empty lines are
    passed through untouched rather than sent to the model, which would
    otherwise emit something for them.

    With rerank on, the model is asked for several candidates and each is
    translated back to the source language *by this same model*, keeping
    whichever candidate survives the round trip closest to the original.
    Beam search ranks by the model's own probability, which is not the same
    as being right: "Fluffy." scored a coinage that came back as "The furry
    one" above a candidate that came back as "Fluffy." Doing the round trip
    here rather than through the LLM keeps it fast enough to run on every
    line - it is one more batched GPU call, not a per-line network round
    trip.
    """

    target_tag = NLLB_LANGUAGE_CODES.get(target_language_code)
    source_tag = NLLB_LANGUAGE_CODES.get(source_language_code)

    if target_tag is None or source_tag is None:
        unknown = target_language_code if target_tag is None else source_language_code
        raise ValueError(
            f"NLLB has no configured code for language '{unknown}'. "
            f"Available: {sorted(NLLB_LANGUAGE_CODES)}"
        )

    output: list[dict] = [{"text": text, "back_translation": None} for text in texts]

    # Index-tracked so blanks can be restored in place afterwards.
    indexed = [(i, text) for i, text in enumerate(texts) if text and text.strip()]

    if not indexed:
        return output

    n = NUM_HYPOTHESES if rerank else 1
    results, tokenizer = _raw_translate([t for _, t in indexed], source_language_code, target_tag, n)

    if not rerank:
        for (index, _), result in zip(indexed, results):
            output[index]["text"] = _decode(tokenizer, result.hypotheses[0])
        return output

    # Flatten every candidate into one batch for the return trip, so the
    # whole job costs two GPU calls rather than two per line.
    candidates: list[str] = []
    owners: list[int] = []

    for position, result in enumerate(results):
        for hypothesis in result.hypotheses:
            candidates.append(_decode(tokenizer, hypothesis))
            owners.append(position)

    back_results, back_tokenizer = _raw_translate(candidates, target_language_code, source_tag, 1)
    backs = [_decode(back_tokenizer, r.hypotheses[0]) for r in back_results]

    # Scored against the source line the same way flagged translations are,
    # so "closest to the original" means one thing across the codebase.
    from app.services.translation_service import _semantic_overlap_ratio

    for position, (index, source_text) in enumerate(indexed):
        options = [
            (candidates[j], backs[j])
            for j in range(len(candidates))
            if owners[j] == position
        ]
        # max() keeps the first on a tie, which is the model's own top
        # choice - only a strictly better round trip displaces it.
        best_text, best_back = max(
            options, key=lambda pair: _semantic_overlap_ratio(source_text, pair[1])
        )
        output[index] = {"text": best_text, "back_translation": best_back}

    return output


def translate_one(
    text: str,
    target_language_code: str,
    source_language_code: str = DEFAULT_SOURCE_LANGUAGE,
) -> str:
    return translate_batch([text], target_language_code, source_language_code)[0]["text"]


# ============================================================
# PROTECTING NAMES
#
# The LLM path can simply be told to leave a name alone. This engine takes
# no instructions, and does translate them - it rendered "Feastables" as the
# Hindi word for "festival". Names are therefore swapped out for a
# placeholder before translating and swapped back afterwards.
#
# "@0@" was picked by testing candidates through the model: "NAME0" came
# back translated ("नाम0"), while "@0@" survived intact, as did "<0>" and
# "%0".
# ============================================================

def _placeholder(position: int) -> str:
    return f"@{position}@"


def mask_terms(text: str, terms: list[str]) -> tuple[str, dict[str, str]]:
    """Replace each protected term with a placeholder the model won't
    translate. Returns the masked text and the placeholder -> term mapping
    needed to undo it.

    Longest terms are masked first so that a name containing another name
    ("Team Water" before "Team") is matched whole rather than being broken
    apart by the shorter one."""

    mapping: dict[str, str] = {}
    masked = text

    for term in sorted(terms, key=len, reverse=True):
        if term not in masked:
            continue

        token = _placeholder(len(mapping))
        masked = masked.replace(term, token)
        mapping[token] = term

    return masked, mapping


def restore_terms(text: str, mapping: dict[str, str], replacements: Optional[dict[str, str]] = None) -> str:
    """Put the names back. replacements optionally supplies a target-script
    form for a name (a transliteration), which is what a native speaker
    would actually read - falling back to the original spelling when none
    is available.

    A placeholder the model dropped or mangled simply doesn't match, and the
    name is then absent from the line; that is caught downstream by the
    same word-count and meaning checks as any other omission."""

    replacements = replacements or {}
    restored = text

    for token, term in mapping.items():
        restored = restored.replace(token, replacements.get(term, term))

    return restored
