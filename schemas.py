"""Input/output schemas and validation for the Qwen3-TTS RunPod worker."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from exceptions import (
    InvalidBase64Error,
    InvalidLanguageError,
    InvalidModeError,
    InvalidParameterError,
    MissingInstructError,
    MissingRefAudioError,
    MissingSpeakerError,
    MissingTextField,
)

# ── Constants ────────────────────────────────────────────────────────────────

VALID_MODES = ("voice_clone", "custom_voice", "voice_design")

VALID_LANGUAGES = (
    "Auto",
    "English",
    "Chinese",
    "Japanese",
    "Korean",
    "French",
    "German",
    "Spanish",
    "Italian",
    "Portuguese",
    "Dutch",
    "Russian",
    "Arabic",
    "Hindi",
)

VALID_RESPONSE_FORMATS = ("opus", "pcm", "wav", "base64_wav")

DEFAULT_CHUNK_SIZE = 12          # ~1 second of audio per chunk
DEFAULT_TEMPERATURE = 0.9
DEFAULT_TOP_K = 50
DEFAULT_TOP_P = 1.0
DEFAULT_REPETITION_PENALTY = 1.05
DEFAULT_MAX_NEW_TOKENS = 2048


# ── Request schema ───────────────────────────────────────────────────────────

@dataclass
class TTSRequest:
    """Validated TTS request."""

    # Required
    text: str
    language: str = "Auto"
    mode: str = "custom_voice"

    # voice_clone fields
    ref_audio: Optional[str] = None  # base64, data:..., or https://...
    ref_text: Optional[str] = None
    xvec_only: bool = True
    append_silence: bool = True

    # custom_voice fields
    speaker: Optional[str] = None

    # voice_design fields
    instruct: Optional[str] = None

    # Streaming
    streaming: bool = True
    chunk_size: int = DEFAULT_CHUNK_SIZE

    # Output
    response_format: str = "opus"

    # Sampling
    temperature: float = DEFAULT_TEMPERATURE
    top_k: int = DEFAULT_TOP_K
    top_p: float = DEFAULT_TOP_P
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    do_sample: bool = True


@dataclass
class AudioChunk:
    """A single streamed audio chunk."""

    data: Any          # numpy float32 array
    sample_rate: int   # always 12000
    timing: dict = field(default_factory=dict)
    is_final: bool = False


@dataclass
class TTSResult:
    """Final (non-streaming) TTS result."""

    data: Any          # numpy float32 array
    sample_rate: int
    timing: dict = field(default_factory=dict)


# ── WebSocket message schemas ────────────────────────────────────────────────

def make_error_message(code: str, message: str, details: str = "") -> dict:
    msg = {"type": "error", "code": code, "message": message}
    if details:
        msg["details"] = details
    return msg


def make_chunk_message(chunk_index: int, sample_rate: int, timing: dict) -> dict:
    return {
        "type": "audio_chunk",
        "chunk_index": chunk_index,
        "sample_rate": sample_rate,
        "timing": timing,
    }


def make_completed_message(
    total_chunks: int,
    total_samples: int,
    sample_rate: int,
    timing_summary: dict,
    logs: list[str],
) -> dict:
    return {
        "type": "completed",
        "total_chunks": total_chunks,
        "total_samples": total_samples,
        "sample_rate": sample_rate,
        "timing": timing_summary,
        "logs": logs,
    }


# ── Validation ───────────────────────────────────────────────────────────────

def _classify_ref_audio(value: str) -> str:
    """Return the input type of a ref_audio value: 'url', 'data_url', or 'base64'."""
    if value.startswith("http://") or value.startswith("https://"):
        return "url"
    if value.startswith("data:"):
        return "data_url"
    return "base64"


def _check_ref_audio(value: str) -> None:
    """Validate ref_audio field syntax. Raises InvalidBase64Error for bad base64."""
    import base64

    kind = _classify_ref_audio(value)
    if kind == "base64":
        try:
            base64.b64decode(value, validate=True)
        except Exception:
            raise InvalidBase64Error("ref_audio")


def validate_request(data: dict) -> TTSRequest:
    """Parse and validate raw JSON dict into a TTSRequest.

    Raises a subclass of ValidationError on any problem.
    """
    # --- text ---
    text = data.get("text", "")
    if not isinstance(text, str) or not text.strip():
        raise MissingTextField()

    # --- mode ---
    mode = data.get("mode", "custom_voice")
    if mode not in VALID_MODES:
        raise InvalidModeError(mode, VALID_MODES)

    # --- language ---
    language = data.get("language", "Auto")
    if language not in VALID_LANGUAGES:
        raise InvalidLanguageError(language, VALID_LANGUAGES)

    # --- mode-specific required fields ---
    # Accept ref_audio (new name) with fallback to legacy ref_audio_base64
    ref_audio = data.get("ref_audio") or data.get("ref_audio_base64")
    ref_text = data.get("ref_text")
    speaker = data.get("speaker")
    instruct = data.get("instruct")

    if mode == "voice_clone":
        if not ref_audio or not ref_text:
            raise MissingRefAudioError()
        _check_ref_audio(ref_audio)

    elif mode == "custom_voice":
        if not speaker:
            raise MissingSpeakerError()

    elif mode == "voice_design":
        if not instruct:
            raise MissingInstructError()

    # --- chunk_size ---
    chunk_size = int(data.get("chunk_size", DEFAULT_CHUNK_SIZE))
    if not (1 <= chunk_size <= 100):
        raise InvalidParameterError("chunk_size", chunk_size, "Must be between 1 and 100.")

    # --- response_format ---
    response_format = data.get("response_format", "opus")
    if response_format not in VALID_RESPONSE_FORMATS:
        raise InvalidParameterError(
            "response_format",
            response_format,
            f"Valid formats: {', '.join(VALID_RESPONSE_FORMATS)}",
        )

    # --- sampling params ---
    temperature = float(data.get("temperature", DEFAULT_TEMPERATURE))
    if not (0.0 <= temperature <= 2.0):
        raise InvalidParameterError("temperature", temperature, "Must be between 0.0 and 2.0.")

    top_k = int(data.get("top_k", DEFAULT_TOP_K))
    if not (1 <= top_k <= 1000):
        raise InvalidParameterError("top_k", top_k, "Must be between 1 and 1000.")

    top_p = float(data.get("top_p", DEFAULT_TOP_P))
    if not (0.0 < top_p <= 1.0):
        raise InvalidParameterError("top_p", top_p, "Must be between 0.0 (exclusive) and 1.0.")

    rep_penalty = float(data.get("repetition_penalty", DEFAULT_REPETITION_PENALTY))
    if not (1.0 <= rep_penalty <= 2.0):
        raise InvalidParameterError(
            "repetition_penalty", rep_penalty, "Must be between 1.0 and 2.0."
        )

    max_new_tokens = int(data.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS))
    if not (1 <= max_new_tokens <= 8192):
        raise InvalidParameterError(
            "max_new_tokens", max_new_tokens, "Must be between 1 and 8192."
        )

    return TTSRequest(
        text=text.strip(),
        language=language,
        mode=mode,
        ref_audio=ref_audio,
        ref_text=ref_text,
        xvec_only=bool(data.get("xvec_only", True)),
        append_silence=bool(data.get("append_silence", True)),
        speaker=speaker,
        instruct=instruct,
        streaming=bool(data.get("streaming", True)),
        chunk_size=chunk_size,
        response_format=response_format,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=rep_penalty,
        max_new_tokens=max_new_tokens,
        do_sample=bool(data.get("do_sample", True)),
    )
