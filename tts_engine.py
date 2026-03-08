"""FasterQwen3TTS wrapper for the RunPod serverless worker."""

from __future__ import annotations

import base64
import logging
import os
import tempfile
import time
from contextlib import contextmanager
from typing import Iterator, Optional

import numpy as np
import torch

from exceptions import (
    AudioEncodingError,
    CUDAOutOfMemoryError,
    InferenceError,
    InvalidRefAudioError,
    ModelLoadError,
    RefAudioDownloadError,
)
from schemas import AudioChunk, TTSRequest, TTSResult

logger = logging.getLogger("tts_worker")


# ── Timer ────────────────────────────────────────────────────────────────────

class Timer:
    elapsed: float = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed = time.perf_counter() - self._start


# ── Engine ───────────────────────────────────────────────────────────────────

class TTSEngine:
    """Thin wrapper around FasterQwen3TTS with RunPod-friendly error handling."""

    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        dtype: str = "bfloat16",
        max_seq_len: int = 2048,
    ):
        self.model_name = model_name
        self.device = device
        self.dtype = getattr(torch, dtype)
        self.max_seq_len = max_seq_len
        self._model = None

    # ── Loading ──────────────────────────────────────────────────────────────

    def load(self) -> None:
        """Load the model. Raises ModelLoadError on failure."""
        logger.info(f"Loading model: {self.model_name}")

        try:
            from faster_qwen3_tts import FasterQwen3TTS

            with Timer() as t:
                self._model = FasterQwen3TTS.from_pretrained(
                    self.model_name,
                    device=self.device,
                    dtype=self.dtype,
                    max_seq_len=self.max_seq_len,
                )

            logger.info(f"Model loaded in {t.elapsed:.1f}s")

            # Trigger CUDA graph warmup with a short dummy synthesis
            self._warmup()

        except ImportError as e:
            raise ModelLoadError(self.model_name, f"faster_qwen3_tts not installed: {e}") from e
        except Exception as e:
            raise ModelLoadError(self.model_name, str(e)) from e

    def _warmup(self) -> None:
        """Run a short synthesis to capture CUDA graphs (one-time cost ~10-30s)."""
        logger.info("Warming up CUDA graphs (this may take 10-30 seconds)...")
        try:
            with Timer() as t:
                # Detect model type from name and run minimal warmup
                model_name_lower = self.model_name.lower()
                if "customvoice" in model_name_lower or "custom" in model_name_lower:
                    # CustomVoice warmup — pick any valid speaker name
                    list(self._model.generate_custom_voice_streaming(
                        text="Hi.",
                        speaker=self._get_default_speaker(),
                        language="English",
                        chunk_size=4,
                        max_new_tokens=32,
                    ))
                elif "voicedesign" in model_name_lower or "design" in model_name_lower:
                    list(self._model.generate_voice_design_streaming(
                        text="Hi.",
                        instruct="Natural voice.",
                        language="English",
                        chunk_size=4,
                        max_new_tokens=32,
                    ))
                else:
                    # Base model warmup is done on first real request to avoid
                    # requiring a reference audio file at startup.
                    logger.info("Base model: CUDA graphs will be captured on first request.")
                    return
            logger.info(f"CUDA graph warmup done in {t.elapsed:.1f}s")
        except Exception as e:
            # Non-fatal: warmup failure only means the first real request will be slower
            logger.warning(f"CUDA warmup failed (non-fatal): {e}")

    def _get_default_speaker(self) -> str:
        """Return the first available speaker for CustomVoice warmup."""
        try:
            speakers = self._model.list_speakers()
            if speakers:
                return speakers[0]
        except Exception:
            pass
        return "aiden"

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    # ── GPU metrics ──────────────────────────────────────────────────────────

    def gpu_info(self) -> dict:
        if not torch.cuda.is_available():
            return {}
        return {
            "gpu_model": torch.cuda.get_device_name(0),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 1),
            "reserved_vram_mb": round(torch.cuda.max_memory_reserved(0) / (1024 ** 2), 1),
        }

    def reset_peak_vram(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    # ── Ref-audio helper ─────────────────────────────────────────────────────

    @contextmanager
    def _ref_audio_tempfile(self, ref_audio: str):
        """Resolve ref_audio to a temporary file path and clean up on exit.

        Accepted input formats:
          - ``https://...`` / ``http://...``  — downloaded from URL
          - ``data:<mime>;base64,<data>``      — decoded from data URL
          - ``<raw base64>``                   — decoded directly
        """
        raw = self._resolve_ref_audio(ref_audio)

        # Detect file extension from first bytes (WAV: RIFF, OGG: OggS, MP3: ID3/\xff)
        suffix = _detect_audio_suffix(raw)
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        try:
            tmp.write(raw)
            tmp.flush()
            tmp.close()
            yield tmp.name
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass

    @staticmethod
    def _resolve_ref_audio(ref_audio: str) -> bytes:
        """Return raw audio bytes from a URL, data URL, or base64 string."""
        import urllib.request
        import urllib.error

        if ref_audio.startswith("http://") or ref_audio.startswith("https://"):
            logger.debug(f"Downloading ref_audio from URL: {ref_audio[:80]}...")
            try:
                with urllib.request.urlopen(ref_audio, timeout=30) as resp:
                    return resp.read()
            except urllib.error.URLError as e:
                raise RefAudioDownloadError(ref_audio, str(e)) from e
            except Exception as e:
                raise RefAudioDownloadError(ref_audio, str(e)) from e

        if ref_audio.startswith("data:"):
            # data:<mime>;base64,<data>
            try:
                _, rest = ref_audio.split(",", 1)
                return base64.b64decode(rest)
            except Exception as e:
                raise InvalidRefAudioError(f"data URL decoding failed: {e}") from e

        # Plain base64
        try:
            return base64.b64decode(ref_audio)
        except Exception as e:
            raise InvalidRefAudioError(f"Base64 decoding failed: {e}") from e

    # ── Streaming generation ─────────────────────────────────────────────────

    def generate_streaming(self, request: TTSRequest) -> Iterator[AudioChunk]:
        """Yield AudioChunk objects as audio is generated.

        Raises InferenceError or CUDAOutOfMemoryError on failure.
        """
        assert self._model is not None, "Engine not loaded"

        kwargs = dict(
            text=request.text,
            language=request.language,
            chunk_size=request.chunk_size,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            do_sample=request.do_sample,
            repetition_penalty=request.repetition_penalty,
            max_new_tokens=request.max_new_tokens,
        )

        try:
            if request.mode == "custom_voice":
                gen = self._model.generate_custom_voice_streaming(
                    speaker=request.speaker,
                    **kwargs,
                )

            elif request.mode == "voice_design":
                gen = self._model.generate_voice_design_streaming(
                    instruct=request.instruct,
                    **kwargs,
                )

            elif request.mode == "voice_clone":
                with self._ref_audio_tempfile(request.ref_audio) as ref_path:
                    yield from self._stream_voice_clone(request, ref_path, kwargs)
                    return  # ref_path cleaned up by context manager

            # custom_voice / voice_design path
            yield from self._consume_stream(gen)

        except (InferenceError, CUDAOutOfMemoryError):
            raise
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                raise CUDAOutOfMemoryError() from e
            raise InferenceError(str(e)) from e
        except Exception as e:
            raise InferenceError(str(e)) from e

    def _stream_voice_clone(
        self, request: TTSRequest, ref_path: str, kwargs: dict
    ) -> Iterator[AudioChunk]:
        gen = self._model.generate_voice_clone_streaming(
            ref_audio=ref_path,
            ref_text=request.ref_text,
            xvec_only=request.xvec_only,
            append_silence=request.append_silence,
            **kwargs,
        )
        yield from self._consume_stream(gen)

    @staticmethod
    def _consume_stream(gen) -> Iterator[AudioChunk]:
        """Wrap raw (audio_chunk, sr, timing) tuples into AudioChunk dataclass."""
        for audio_array, sample_rate, timing in gen:
            is_final = timing.get("is_final", False)
            yield AudioChunk(
                data=audio_array,
                sample_rate=sample_rate,
                timing=timing,
                is_final=is_final,
            )

    # ── Non-streaming generation ─────────────────────────────────────────────

    @torch.inference_mode()
    def generate(self, request: TTSRequest) -> TTSResult:
        """Return all audio at once. Suitable for short texts."""
        assert self._model is not None, "Engine not loaded"

        kwargs = dict(
            text=request.text,
            language=request.language,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            do_sample=request.do_sample,
            repetition_penalty=request.repetition_penalty,
            max_new_tokens=request.max_new_tokens,
        )

        try:
            if request.mode == "custom_voice":
                arrays, sr = self._model.generate_custom_voice(
                    speaker=request.speaker, **kwargs
                )
            elif request.mode == "voice_design":
                arrays, sr = self._model.generate_voice_design(
                    instruct=request.instruct, **kwargs
                )
            elif request.mode == "voice_clone":
                with self._ref_audio_tempfile(request.ref_audio) as ref_path:
                    arrays, sr = self._model.generate_voice_clone(
                        ref_audio=ref_path,
                        ref_text=request.ref_text,
                        xvec_only=request.xvec_only,
                        append_silence=request.append_silence,
                        **kwargs,
                    )
            else:
                raise InferenceError(f"Unknown mode: {request.mode}")

            audio = arrays[0] if isinstance(arrays, list) else arrays
            return TTSResult(data=audio, sample_rate=sr, timing={})

        except (InferenceError, CUDAOutOfMemoryError):
            raise
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                raise CUDAOutOfMemoryError() from e
            raise InferenceError(str(e)) from e
        except Exception as e:
            raise InferenceError(str(e)) from e


# ── Audio file helpers ───────────────────────────────────────────────────────

def _detect_audio_suffix(raw: bytes) -> str:
    """Return a file suffix based on the magic bytes of raw audio data."""
    if raw[:4] == b"RIFF":
        return ".wav"
    if raw[:4] == b"OggS":
        return ".ogg"
    if raw[:3] == b"ID3" or (len(raw) >= 2 and raw[0] == 0xFF and raw[1] & 0xE0 == 0xE0):
        return ".mp3"
    if raw[:4] == b"fLaC":
        return ".flac"
    return ".wav"  # fallback


# ── Audio conversion utilities ───────────────────────────────────────────────

def audio_to_pcm_bytes(audio: np.ndarray) -> bytes:
    """Convert float32 numpy array → int16 PCM bytes."""
    pcm = np.clip(audio, -1.0, 1.0)
    return (pcm * 32767).astype(np.int16).tobytes()


def audio_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """Convert float32 numpy array → WAV file bytes."""
    import io
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def audio_to_opus_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """Convert float32 numpy array → Opus audio in OGG container via ffmpeg.

    ffmpeg reads raw f32le PCM from stdin and writes an OGG/Opus file to stdout.
    Bitrate is fixed at 64 kbps, which is transparent quality for speech at 12 kHz.
    """
    import subprocess

    pcm_bytes = (np.clip(audio, -1.0, 1.0)).astype(np.float32).tobytes()

    cmd = [
        "ffmpeg",
        "-loglevel", "error",
        "-f", "f32le",
        "-ar", str(sample_rate),
        "-ac", "1",
        "-i", "pipe:0",
        "-c:a", "libopus",
        "-b:a", "64k",
        "-f", "ogg",
        "pipe:1",
    ]
    result = subprocess.run(cmd, input=pcm_bytes, capture_output=True)
    if result.returncode != 0:
        raise AudioEncodingError(result.stderr.decode(errors="replace"))
    return result.stdout


def audio_to_base64_wav(audio: np.ndarray, sample_rate: int) -> str:
    """Convert float32 numpy array → base64-encoded WAV string."""
    return base64.b64encode(audio_to_wav_bytes(audio, sample_rate)).decode()


def encode_audio(
    audio: np.ndarray,
    sample_rate: int,
    response_format: str,
) -> bytes | str:
    """Encode audio according to the requested format."""
    if response_format == "opus":
        return audio_to_opus_bytes(audio, sample_rate)
    elif response_format == "pcm":
        return audio_to_pcm_bytes(audio)
    elif response_format == "wav":
        return audio_to_wav_bytes(audio, sample_rate)
    elif response_format == "base64_wav":
        return audio_to_base64_wav(audio, sample_rate)
    else:
        raise ValueError(f"Unknown response_format: {response_format}")
