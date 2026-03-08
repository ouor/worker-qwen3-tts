"""Custom exception hierarchy for the Qwen3-TTS RunPod worker."""

from __future__ import annotations


class TTSError(Exception):
    """Base exception for all TTS worker errors."""

    code: str = "TTS_ERROR"
    http_status: int = 500
    recoverable: bool = True

    def __init__(self, message: str, details: str = ""):
        super().__init__(message)
        self.message = message
        self.details = details

    def to_dict(self) -> dict:
        d = {"code": self.code, "message": self.message}
        if self.details:
            d["details"] = self.details
        return d


# ── Validation errors (client-side, 400) ────────────────────────────────────

class ValidationError(TTSError):
    code = "VALIDATION_ERROR"
    http_status = 400
    recoverable = False


class MissingTextField(ValidationError):
    code = "MISSING_TEXT"

    def __init__(self):
        super().__init__("'text' field is required and must be non-empty.")


class InvalidModeError(ValidationError):
    code = "INVALID_MODE"

    def __init__(self, mode: str, valid: tuple[str, ...]):
        super().__init__(
            f"Invalid mode '{mode}'.",
            f"Valid modes: {', '.join(valid)}",
        )


class InvalidLanguageError(ValidationError):
    code = "INVALID_LANGUAGE"

    def __init__(self, lang: str, valid: tuple[str, ...]):
        super().__init__(
            f"Invalid language '{lang}'.",
            f"Valid languages: {', '.join(valid)}",
        )


class MissingSpeakerError(ValidationError):
    code = "MISSING_SPEAKER"

    def __init__(self):
        super().__init__("'speaker' is required for 'custom_voice' mode.")


class MissingRefAudioError(ValidationError):
    code = "MISSING_REF_AUDIO"

    def __init__(self):
        super().__init__("'ref_audio' and 'ref_text' are required for 'voice_clone' mode.")


class MissingInstructError(ValidationError):
    code = "MISSING_INSTRUCT"

    def __init__(self):
        super().__init__("'instruct' is required for 'voice_design' mode.")


class InvalidParameterError(ValidationError):
    code = "INVALID_PARAMETER"

    def __init__(self, param: str, value, reason: str):
        super().__init__(
            f"Invalid value for '{param}': {value!r}.",
            reason,
        )


class InvalidBase64Error(ValidationError):
    code = "INVALID_BASE64"

    def __init__(self, field: str):
        super().__init__(
            f"'{field}' is not valid base64-encoded data.",
        )


# ── Model errors (server-side, 500) ─────────────────────────────────────────

class ModelLoadError(TTSError):
    code = "MODEL_LOAD_ERROR"
    http_status = 500
    recoverable = False

    def __init__(self, model_name: str, reason: str):
        super().__init__(
            f"Failed to load model '{model_name}'.",
            reason,
        )


# ── Inference errors (server-side, 500) ─────────────────────────────────────

class InferenceError(TTSError):
    code = "INFERENCE_ERROR"
    http_status = 500
    recoverable = True

    def __init__(self, reason: str):
        super().__init__("TTS inference failed.", reason)


class CUDAOutOfMemoryError(TTSError):
    code = "CUDA_OOM"
    http_status = 500
    recoverable = False

    def __init__(self):
        super().__init__(
            "CUDA out of memory. The requested text may be too long.",
            "Reduce max_new_tokens or shorten the input text.",
        )


# ── Audio errors ─────────────────────────────────────────────────────────────

class AudioEncodingError(TTSError):
    code = "AUDIO_ENCODING_ERROR"
    http_status = 500
    recoverable = True

    def __init__(self, reason: str):
        super().__init__("Failed to encode audio output.", reason)


class InvalidRefAudioError(TTSError):
    code = "INVALID_REF_AUDIO"
    http_status = 422
    recoverable = False

    def __init__(self, reason: str):
        super().__init__("Reference audio could not be decoded.", reason)


class RefAudioDownloadError(TTSError):
    code = "REF_AUDIO_DOWNLOAD_ERROR"
    http_status = 502
    recoverable = True

    def __init__(self, url: str, reason: str):
        super().__init__(
            f"Failed to download reference audio from URL.",
            f"URL: {url} — {reason}",
        )
