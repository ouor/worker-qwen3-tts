# ── Base image ────────────────────────────────────────────────────────────────
# CUDA 12.8 + cuDNN 9 runtime
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

WORKDIR /app

# ── System dependencies ───────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-dev python3.11-venv python3-pip \
    build-essential cmake \
    ffmpeg libsndfile1 \
    git \
    && rm -rf /var/lib/apt/lists/*

# ── Python environment ────────────────────────────────────────────────────────
# Use uv for fast installs
RUN pip install --no-cache-dir uv

RUN uv venv --python 3.11 /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV VIRTUAL_ENV="/opt/venv"

# Main dependencies
COPY requirements.txt /app/requirements.txt
RUN uv pip install --no-cache -r /app/requirements.txt

# ── Worker source ─────────────────────────────────────────────────────────────
COPY handler.py tts_engine.py schemas.py exceptions.py /app/

# ── Model pre-download ────────────────────────────────────────────────────────
# Download the model weights during image build so cold starts are fast.
# Set MODEL_NAME build arg to override the default.
ARG MODEL_NAME=Qwen/Qwen3-TTS-12Hz-1.7B-Base
ENV MODEL_NAME=${MODEL_NAME}

# Pull model via huggingface_hub (no CUDA needed for download)
RUN python3 -c "\
from huggingface_hub import snapshot_download; \
snapshot_download('${MODEL_NAME}', ignore_patterns=['*.msgpack','*.h5','flax_model*','tf_model*'])"

# ── Runtime environment ───────────────────────────────────────────────────────
ENV PYTHONUNBUFFERED=1
ENV DEVICE=cuda
ENV DTYPE=bfloat16
ENV MAX_SEQ_LEN=2048
ENV WSS_PORT=8765

# HuggingFace cache dirs (keep in /tmp to avoid permission issues on RunPod)
ENV HF_HOME=/tmp/hf_home
ENV TRANSFORMERS_CACHE=/tmp/transformers_cache

# Expose WebSocket port — must also be declared in RunPod Serverless Settings
# under Docker Configuration → Expose TCP Ports: 8765
EXPOSE 8765

# ── Entry point ───────────────────────────────────────────────────────────────
CMD ["python3", "-u", "/app/handler.py"]
