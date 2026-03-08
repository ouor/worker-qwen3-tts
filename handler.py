"""RunPod serverless handler with WebSocket streaming for Qwen3-TTS."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from typing import List

import runpod
import websockets
from websockets.server import WebSocketServerProtocol

from exceptions import TTSError, ValidationError
from schemas import (
    make_chunk_message,
    make_completed_message,
    make_error_message,
    validate_request,
)
from tts_engine import TTSEngine, Timer, encode_audio

# ── Logging setup ────────────────────────────────────────────────────────────

LOG_FORMAT = "[%(asctime)s] %(levelname)s | %(message)s"
LOG_DATEFMT = "%H:%M:%S"


class ListLogHandler(logging.Handler):
    """Captures formatted log records into an in-memory list."""

    def __init__(self):
        super().__init__()
        self.logs: List[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.logs.append(self.format(record))
        except Exception:
            pass

    def reset(self) -> None:
        self.logs.clear()

    def snapshot(self) -> List[str]:
        return list(self.logs)


_list_handler = ListLogHandler()
_list_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT))

_console_handler = logging.StreamHandler(sys.stdout)
_console_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT))

logger = logging.getLogger("tts_worker")
logger.setLevel(logging.DEBUG)
logger.addHandler(_list_handler)
logger.addHandler(_console_handler)
logger.propagate = False

# ── Configuration from environment ──────────────────────────────────────────

MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
DEVICE = os.environ.get("DEVICE", "cuda")
DTYPE = os.environ.get("DTYPE", "bfloat16")
MAX_SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", "2048"))
WSS_PORT = int(os.environ.get("WSS_PORT", "8765"))

# ── Global state ─────────────────────────────────────────────────────────────

_engine: TTSEngine | None = None
_shutdown_event: asyncio.Event | None = None

# ── Initialization ────────────────────────────────────────────────────────────

def initialize() -> None:
    """Load the TTS model once at container startup."""
    global _engine
    logger.info(f"Initializing TTSEngine — model={MODEL_NAME} device={DEVICE} dtype={DTYPE}")
    _engine = TTSEngine(
        model_name=MODEL_NAME,
        device=DEVICE,
        dtype=DTYPE,
        max_seq_len=MAX_SEQ_LEN,
    )
    _engine.load()
    logger.info("TTSEngine ready.")


# ── WebSocket connection handler ─────────────────────────────────────────────

async def handle_connection(websocket: WebSocketServerProtocol) -> None:
    """Handle a single WebSocket client connection."""
    client_id = f"{websocket.remote_address[0]}:{websocket.remote_address[1]}"
    logger.info(f"Client connected: {client_id}")

    try:
        async for raw_message in websocket:
            # --- Control messages ---
            if isinstance(raw_message, str):
                if raw_message.strip().lower() == "shutdown":
                    logger.info(f"Shutdown requested by {client_id}")
                    await websocket.send(json.dumps({"type": "shutdown_ack"}))
                    if _shutdown_event is not None:
                        _shutdown_event.set()
                    return

                await _handle_tts_request(websocket, raw_message)

            else:
                await websocket.send(
                    json.dumps(make_error_message("UNEXPECTED_BINARY", "Expected JSON text message."))
                )
    except websockets.exceptions.ConnectionClosed:
        logger.info(f"Client disconnected: {client_id}")
    except Exception as e:
        logger.error(f"Unhandled error for {client_id}: {e}", exc_info=True)


async def _handle_tts_request(
    websocket: WebSocketServerProtocol, raw_message: str
) -> None:
    """Parse, validate, and process a single TTS request over WebSocket."""
    _list_handler.reset()
    _engine.reset_peak_vram()

    started_at = time.perf_counter()
    total_samples = 0
    chunk_index = 0
    last_timing: dict = {}

    # --- Parse JSON ---
    try:
        data = json.loads(raw_message)
    except json.JSONDecodeError as e:
        await websocket.send(
            json.dumps(make_error_message("INVALID_JSON", f"Could not parse JSON: {e}"))
        )
        return

    # --- Validate request ---
    try:
        request = validate_request(data)
    except ValidationError as e:
        await websocket.send(json.dumps(make_error_message(e.code, e.message, e.details)))
        return

    logger.info(
        f"TTS request — mode={request.mode} lang={request.language} "
        f"streaming={request.streaming} len(text)={len(request.text)}"
    )

    # --- Streaming path ---
    if request.streaming:
        try:
            with Timer() as total_timer:
                for chunk in _engine.generate_streaming(request):
                    encoded = encode_audio(chunk.data, chunk.sample_rate, request.response_format)
                    last_timing = chunk.timing

                    # Send metadata header for this chunk
                    meta = make_chunk_message(chunk_index, chunk.sample_rate, chunk.timing)
                    await websocket.send(json.dumps(meta))

                    # Send raw audio bytes (or base64 string for base64_wav)
                    if isinstance(encoded, bytes):
                        await websocket.send(encoded)
                    else:
                        await websocket.send(encoded)

                    total_samples += len(chunk.data)
                    chunk_index += 1

        except TTSError as e:
            logger.error(f"TTSError: {e.code} — {e.message}")
            await websocket.send(json.dumps(make_error_message(e.code, e.message, e.details)))
            return
        except Exception as e:
            logger.error(f"Unexpected inference error: {e}", exc_info=True)
            await websocket.send(
                json.dumps(make_error_message("INFERENCE_ERROR", "Unexpected error during TTS.", str(e)))
            )
            return

    # --- Non-streaming path ---
    else:
        try:
            with Timer() as total_timer:
                result = _engine.generate(request)
            encoded = encode_audio(result.data, result.sample_rate, request.response_format)
            last_timing = result.timing
            total_samples = len(result.data)
            chunk_index = 1

            meta = make_chunk_message(0, result.sample_rate, result.timing)
            await websocket.send(json.dumps(meta))
            if isinstance(encoded, bytes):
                await websocket.send(encoded)
            else:
                await websocket.send(encoded)

        except TTSError as e:
            logger.error(f"TTSError: {e.code} — {e.message}")
            await websocket.send(json.dumps(make_error_message(e.code, e.message, e.details)))
            return
        except Exception as e:
            logger.error(f"Unexpected error: {e}", exc_info=True)
            await websocket.send(
                json.dumps(make_error_message("INFERENCE_ERROR", "Unexpected error during TTS.", str(e)))
            )
            return

    # --- Completion summary ---
    timing_summary = {
        **last_timing,
        "total_wall_ms": round(total_timer.elapsed * 1000, 1),
        "total_samples": total_samples,
        "duration_s": round(total_samples / 12000, 3) if total_samples else 0,
    }
    timing_summary.update(_engine.gpu_info())

    completed_msg = make_completed_message(
        total_chunks=chunk_index,
        total_samples=total_samples,
        sample_rate=12000,
        timing_summary=timing_summary,
        logs=_list_handler.snapshot(),
    )
    await websocket.send(json.dumps(completed_msg))
    logger.info(
        f"Request complete — chunks={chunk_index} samples={total_samples} "
        f"wall={total_timer.elapsed:.2f}s"
    )


# ── WebSocket server ──────────────────────────────────────────────────────────

async def run_websocket_server() -> None:
    """Run the WebSocket server until the shutdown event is set."""
    global _shutdown_event
    _shutdown_event = asyncio.Event()

    logger.info(f"Starting WebSocket server on 0.0.0.0:{WSS_PORT}")
    async with websockets.serve(handle_connection, "0.0.0.0", WSS_PORT):
        await _shutdown_event.wait()
    logger.info("WebSocket server stopped.")


# ── RunPod handler ────────────────────────────────────────────────────────────

def handler(event: dict) -> dict:
    """RunPod job handler — starts the WebSocket server and waits for shutdown."""
    public_ip = os.environ.get("RUNPOD_PUBLIC_IP", "localhost")
    tcp_port = int(os.environ.get(f"RUNPOD_TCP_PORT_{WSS_PORT}", str(WSS_PORT)))

    connection_info = f"{public_ip}:{tcp_port}"
    logger.info(f"RunPod job started — WebSocket available at ws://{connection_info}")

    # Notify client of the WebSocket endpoint via progress update
    runpod.serverless.progress_update(event, connection_info)

    # Run the WebSocket server (blocks until shutdown is requested)
    asyncio.run(run_websocket_server())

    return {
        "status": "completed",
        "public_ip": public_ip,
        "tcp_port": tcp_port,
    }


# ── Entrypoint ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    initialize()
    runpod.serverless.start({"handler": handler})
