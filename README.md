# worker-qwen3-tts

Alibaba의 [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) 모델을 [faster-qwen3-tts](https://github.com/exdysa/faster-qwen3-tts)로 가속하여 RunPod Serverless 위에서 WebSocket 스트리밍으로 제공하는 워커입니다.

- CUDA graph 캡처로 기준 대비 **5~10배 빠른 추론**
- 첫 오디오 청크를 **150~600 ms** 안에 전달 (GPU 사양에 따라 다름)
- 한 연결에서 여러 요청을 연속으로 처리 가능
- `voice_clone` / `custom_voice` / `voice_design` 세 가지 모드 지원

---

## 목차

1. [코드 목적](#1-코드-목적)
2. [모델별 배포 방법](#2-모델별-배포-방법)
3. [호출 시 내부 작동 순서](#3-호출-시-내부-작동-순서)
4. [요청 파라미터 레퍼런스](#4-요청-파라미터-레퍼런스)
5. [호출 예제 코드](#5-호출-예제-코드)

---

## 1. 코드 목적

### 왜 WebSocket인가

RunPod Serverless의 일반적인 REST 폴링(`/run` → `/status`) 방식은 오디오 스트리밍에 적합하지 않습니다. TTS는 생성이 끝나기 전에 앞부분 오디오를 먼저 재생해야 사용자 체감 지연이 줄어들기 때문입니다.

이 워커는 RunPod의 **TCP 포트 노출** 기능을 활용해 클라이언트와 직접 WebSocket 연결을 맺고, 코덱 디코딩이 완료된 오디오 청크를 즉시 전달합니다.

```
클라이언트                         RunPod Worker
    │                                   │
    │── POST /run ──────────────────────▶│  (잡 시작 + 워커 wakeup)
    │◀─ { job_id } ─────────────────────│
    │                                   │  [모델 이미 로딩된 상태]
    │── GET /status/{job_id} ───────────▶│
    │◀─ IN_PROGRESS: "1.2.3.4:8765" ───│  (progress_update로 IP:port 전달)
    │                                   │
    │══ WebSocket ws://1.2.3.4:8765 ════│  (직접 연결)
    │◀─ { type: "audio_chunk", ... } ──│  ┐
    │◀─ [binary PCM bytes] ────────────│  │ chunk 0 (~1초)
    │◀─ { type: "audio_chunk", ... } ──│  │
    │◀─ [binary PCM bytes] ────────────│  │ chunk 1 (~1초)
    │         ...                       │  │ (생성 중 계속 스트리밍)
    │◀─ { type: "completed", ... } ────│  ┘ (타이밍/로그 포함 완료 메시지)
    │                                   │
    │── "shutdown" ────────────────────▶│  (워커 종료)
```

### 파일 구성

| 파일 | 역할 |
|------|------|
| `handler.py` | RunPod 핸들러 + asyncio WebSocket 서버 진입점 |
| `tts_engine.py` | `FasterQwen3TTS` 래퍼 — 모델 로딩, CUDA warmup, 스트리밍 추론 |
| `schemas.py` | 요청 파싱·검증, WebSocket 메시지 빌더 |
| `exceptions.py` | `TTSError` 기반 예외 계층 |
| `Dockerfile` | CUDA 12.4 + PyTorch + 모델 가중치 사전 다운로드 |
| `.env.example` | 환경변수 목록 및 설명 |

---

## 2. 모델별 배포 방법

### 사용 가능한 모델

| 모델 ID | 크기 | 지원 모드 | VRAM (bfloat16) |
|---------|------|-----------|-----------------|
| `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | 0.6B | voice_clone | ~4 GB |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | 1.7B | voice_clone | ~8 GB |
| `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | 0.6B | custom_voice | ~4 GB |
| `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | 1.7B | custom_voice | ~8 GB |
| `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | 1.7B | voice_design | ~8 GB |

> **Note:** 각 모델은 특정 모드 전용입니다. 예를 들어 CustomVoice 모델에 `voice_clone` 요청을 보내면 에러가 발생합니다.

### Docker 이미지 빌드

```bash
# 기본 모델 (1.7B CustomVoice)
docker build -t your-repo/worker-qwen3-tts:customvoice-1.7b .

# 다른 모델로 빌드 (ARG로 지정)
docker build \
  --build-arg MODEL_NAME=Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  -t your-repo/worker-qwen3-tts:base-1.7b .

docker build \
  --build-arg MODEL_NAME=Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  -t your-repo/worker-qwen3-tts:customvoice-0.6b .

docker build \
  --build-arg MODEL_NAME=Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
  -t your-repo/worker-qwen3-tts:voicedesign-1.7b .
```

빌드 시 `huggingface_hub.snapshot_download`으로 모델 가중치를 이미지 안에 포함시키므로, 컨테이너 기동 시 다운로드 없이 바로 시작됩니다.

### RunPod Serverless 엔드포인트 설정

1. **Container Image** — 빌드한 이미지 주소 입력
2. **Container Disk** — 최소 20 GB (모델 가중치 포함)
3. **GPU** — RTX 4090 / A100 권장 (1.7B 모델 기준 8 GB VRAM 필요)
4. **Docker Configuration → Expose TCP Ports** — `8765` 입력 (필수)
5. **Environment Variables** — 필요 시 아래 변수 추가

| 변수 | 기본값 | 설명 |
|------|--------|------|
| `MODEL_NAME` | (빌드 시 지정) | 런타임에 override 가능 |
| `DTYPE` | `bfloat16` | `float16` 또는 `float32`로 변경 가능 |
| `MAX_SEQ_LEN` | `2048` | 긴 텍스트가 필요한 경우 증가 |
| `WSS_PORT` | `8765` | Expose TCP Ports와 반드시 일치 |

---

## 3. 호출 시 내부 작동 순서

### 컨테이너 시작 시 (1회)

```
python handler.py 실행
    │
    ├─ initialize()
    │     ├─ TTSEngine 생성
    │     ├─ FasterQwen3TTS.from_pretrained()
    │     │     ├─ HuggingFace에서 가중치 로드 (이미지에 포함되어 즉시)
    │     │     ├─ Talker (28 transformer layers) GPU 배치
    │     │     ├─ Code Predictor (5 layers) GPU 배치
    │     │     └─ StaticCache 초기화 (max_seq_len 크기)
    │     │
    │     └─ _warmup()
    │           └─ 짧은 더미 문장으로 CUDA 그래프 캡처 (10~30초)
    │                 ├─ TalkerGraph: 단일 토큰 디코드 스텝 캡처
    │                 └─ PredictorGraph: 15-step 코드북 예측 루프 캡처
    │
    └─ runpod.serverless.start({"handler": handler})
         └─ RunPod 런타임 대기 상태
```

### 잡 요청 수신 시

```
RunPod → handler(event) 호출
    │
    ├─ RUNPOD_PUBLIC_IP, RUNPOD_TCP_PORT_8765 환경변수 읽기
    ├─ runpod.serverless.progress_update(event, "1.2.3.4:8765")
    │     └─ 클라이언트가 /status 폴링으로 이 값을 수신
    │
    └─ asyncio.run(run_websocket_server())
          └─ websockets.serve(handle_connection, "0.0.0.0", 8765) 시작
               └─ _shutdown_event 대기
```

### WebSocket 연결 및 TTS 요청 처리

```
클라이언트 WebSocket 연결
    │
    └─ handle_connection(websocket)
          │
          └─ 메시지 수신 루프
                │
                ├─ "shutdown" 수신 → _shutdown_event.set() → 서버 종료
                │
                └─ JSON 메시지 수신 → _handle_tts_request()
                      │
                      ├─ [1] 로그 초기화 + VRAM 피크 카운터 리셋
                      │
                      ├─ [2] JSON 파싱
                      │
                      ├─ [3] validate_request()
                      │     ├─ text 존재 여부 확인
                      │     ├─ mode 유효성 확인
                      │     ├─ language 유효성 확인
                      │     ├─ 모드별 필수 필드 확인
                      │     │     voice_clone  → ref_audio (URL/data URL/base64) + ref_text
                      │     │     custom_voice → speaker
                      │     │     voice_design → instruct
                      │     └─ 수치 파라미터 범위 확인
                      │           오류 시 → { type: "error", code, message } 전송 후 return
                      │
                      └─ [4] 추론 (streaming=true 기준)
                            │
                            └─ TTSEngine.generate_streaming(request)
                                  │
                                  ├─ voice_clone 모드
                                  │     ├─ ref_audio 해석 (URL 다운로드 / data URL 디코딩 / base64 디코딩)
                                  │     ├─ → 임시 오디오 파일 기록
                                  │     └─ model.generate_voice_clone_streaming()
                                  │           ├─ [Prefill] 참조 오디오 x-vector 추출
                                  │           ├─ [Prefill] 텍스트 임베딩 구성
                                  │           └─ [Decode loop] ↓
                                  │
                                  ├─ custom_voice 모드
                                  │     └─ model.generate_custom_voice_streaming()
                                  │           ├─ [Prefill] 화자 임베딩 조회
                                  │           └─ [Decode loop] ↓
                                  │
                                  └─ voice_design 모드
                                        └─ model.generate_voice_design_streaming()
                                              ├─ [Prefill] 지시문 임베딩 구성
                                              └─ [Decode loop] ↓

                            [Decode loop — chunk_size(기본 12) 스텝마다 반복]
                                  │
                                  ├─ TalkerGraph 실행 (CUDA graph replay)
                                  │     └─ 코덱 첫 번째 코드북 토큰 생성
                                  │
                                  ├─ PredictorGraph 실행 (CUDA graph replay)
                                  │     └─ 나머지 15개 코드북 토큰 생성
                                  │
                                  ├─ chunk_size 스텝 누적 완료 시
                                  │     └─ speech_tokenizer.decode([N, 16]) → float32 오디오 배열
                                  │
                                  └─ AudioChunk yield → _handle_tts_request로 반환
                                        │
                                        ├─ encode_audio()
                                        │     opus       → OGG/Opus 바이너리 (기본)
                                        │     pcm        → int16 바이너리
                                        │     wav        → WAV 파일 바이너리
                                        │     base64_wav → base64 문자열
                                        │
                                        ├─ WebSocket 전송 1: { type: "audio_chunk", chunk_index, sample_rate, timing }
                                        └─ WebSocket 전송 2: [오디오 바이너리]

                            모든 청크 완료 후
                                  └─ WebSocket 전송: {
                                          type: "completed",
                                          total_chunks, total_samples, sample_rate,
                                          timing: { total_wall_ms, duration_s, peak_vram_mb, ... },
                                          logs: ["[12:00:01] INFO | TTS request — ..."]
                                        }
```

### WebSocket 메시지 프로토콜 상세

각 청크는 **항상 두 메시지의 쌍**으로 전달됩니다.

```
메시지 #1 (text) — 청크 메타데이터
{
  "type": "audio_chunk",
  "chunk_index": 0,           // 0부터 시작하는 청크 번호
  "sample_rate": 12000,       // 항상 12000 Hz
  "timing": {
    "chunk_index": 0,
    "chunk_steps": 12,        // 이 청크의 코덱 스텝 수
    "prefill_ms": 210.5,      // 첫 청크에만 존재 (prefill 소요 시간)
    "decode_ms": 38.2,        // 이 청크의 디코드 소요 시간
    "total_steps_so_far": 12,
    "is_final": false
  }
}

메시지 #2 (binary) — 오디오 데이터
<raw bytes: OGG/Opus (기본) or int16 PCM or WAV / base64 string>
```

최종 완료 메시지:
```
{
  "type": "completed",
  "total_chunks": 5,
  "total_samples": 72000,       // 6초 분량 (72000 / 12000 Hz)
  "sample_rate": 12000,
  "timing": {
    "total_wall_ms": 1840.0,
    "duration_s": 6.0,
    "gpu_model": "NVIDIA RTX 4090",
    "peak_vram_mb": 7821.4,
    "reserved_vram_mb": 8192.0
  },
  "logs": [
    "[12:00:01] INFO | TTS request — mode=custom_voice ...",
    "[12:00:01] INFO | Request complete — chunks=5 ..."
  ]
}
```

오류 메시지:
```
{
  "type": "error",
  "code": "MISSING_SPEAKER",
  "message": "'speaker' is required for 'custom_voice' mode.",
  "details": ""           // 선택적 상세 정보
}
```

---

## 4. 요청 파라미터 레퍼런스

### 공통 파라미터

| 파라미터 | 타입 | 기본값 | 설명 |
|----------|------|--------|------|
| `text` | string | **필수** | 합성할 텍스트 |
| `language` | string | `"Auto"` | 언어 지정. `Auto` 권장. 선택지: `Auto` `English` `Korean` `Japanese` `Chinese` `French` `German` `Spanish` `Italian` `Portuguese` `Dutch` `Russian` `Arabic` `Hindi` |
| `mode` | string | `"custom_voice"` | 합성 모드. `voice_clone` / `custom_voice` / `voice_design` |
| `streaming` | bool | `true` | `true`이면 청크 단위 스트리밍, `false`이면 전체 완성 후 전달 |
| `chunk_size` | int | `12` | 스트리밍 시 청크당 코덱 스텝 수. `12` ≈ 1초. 범위: 1~100 |
| `response_format` | string | `"opus"` | `opus` (OGG/Opus 바이너리, 기본) / `pcm` (int16 바이너리) / `wav` (WAV 파일 바이너리) / `base64_wav` (base64 문자열) |
| `temperature` | float | `0.9` | 샘플링 온도. 범위: 0.0~2.0 |
| `top_k` | int | `50` | 상위 k 토큰만 샘플링. 범위: 1~1000 |
| `top_p` | float | `1.0` | 누클리어스 샘플링. 범위: 0.0초과~1.0 |
| `repetition_penalty` | float | `1.05` | 반복 패널티. 범위: 1.0~2.0 |
| `max_new_tokens` | int | `2048` | 최대 코덱 스텝 수. 범위: 1~8192 |
| `do_sample` | bool | `true` | `false`이면 greedy 디코딩 |

### voice_clone 전용 파라미터

| 파라미터 | 타입 | 기본값 | 설명 |
|----------|------|--------|------|
| `ref_audio` | string | **필수** | 참조 오디오. 세 가지 형식 지원: **URL** (`https://...`) / **data URL** (`data:audio/wav;base64,...`) / **raw base64** |
| `ref_text` | string | **필수** | 참조 오디오의 전사(transcript) |
| `xvec_only` | bool | `true` | `true`: x-vector 임베딩만 사용 (빠름, 다국어 전환 용이). `false`: 전체 ICL 모드 (음색 일치도 높음) |
| `append_silence` | bool | `true` | 참조 오디오 끝에 0.5초 무음 추가 (음소 번짐 방지) |

### custom_voice 전용 파라미터

| 파라미터 | 타입 | 기본값 | 설명 |
|----------|------|--------|------|
| `speaker` | string | **필수** | 사전 정의된 화자 이름. 예: `"aiden"`, `"serena"` |

### voice_design 전용 파라미터

| 파라미터 | 타입 | 기본값 | 설명 |
|----------|------|--------|------|
| `instruct` | string | **필수** | 음성 스타일 지시문. 예: `"Warm, confident British accent"` |

---

## 5. 호출 예제 코드

아래 예제들은 모두 동일한 클라이언트 헬퍼 함수를 공유합니다.

```python
# client_utils.py
import asyncio
import base64
import io
import json
import subprocess
import time

import numpy as np
import requests
import soundfile as sf
import websockets

RUNPOD_API_KEY = "YOUR_RUNPOD_API_KEY"
SAMPLE_RATE = 12000


def opus_to_float32(opus_bytes: bytes) -> np.ndarray:
    """OGG/Opus 바이너리 → float32 numpy 배열 (ffmpeg 사용)."""
    cmd = [
        "ffmpeg", "-loglevel", "error",
        "-i", "pipe:0",
        "-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "1",
        "pipe:1",
    ]
    result = subprocess.run(cmd, input=opus_bytes, capture_output=True)
    return np.frombuffer(result.stdout, dtype=np.float32)


def start_job(endpoint_id: str, payload: dict) -> str:
    """RunPod에 잡을 제출하고 job_id를 반환합니다."""
    url = f"https://api.runpod.ai/v2/{endpoint_id}/run"
    headers = {
        "Authorization": f"Bearer {RUNPOD_API_KEY}",
        "Content-Type": "application/json",
    }
    resp = requests.post(url, headers=headers, json=payload)
    resp.raise_for_status()
    return resp.json()["id"]


def wait_for_websocket_address(endpoint_id: str, job_id: str, timeout: int = 60) -> str:
    """progress_update로 전달된 WebSocket 주소(IP:port)를 폴링하여 반환합니다."""
    url = f"https://api.runpod.ai/v2/{endpoint_id}/status/{job_id}"
    headers = {"Authorization": f"Bearer {RUNPOD_API_KEY}"}
    deadline = time.time() + timeout

    while time.time() < deadline:
        resp = requests.get(url, headers=headers)
        data = resp.json()

        if data.get("status") == "IN_PROGRESS":
            updates = data.get("output", {}).get("progress_updates", [])
            if updates:
                return updates[-1]  # "1.2.3.4:8765"

        time.sleep(0.5)

    raise TimeoutError(f"WebSocket 주소를 {timeout}초 내에 받지 못했습니다.")


async def stream_tts(ws_address: str, request: dict, output_path: str) -> dict:
    """WebSocket으로 TTS 요청을 보내고 오디오를 WAV 파일로 저장합니다.

    Returns:
        completed 메시지의 timing + logs 딕셔너리
    """
    uri = f"ws://{ws_address}"
    audio_chunks = []

    async with websockets.connect(uri) as ws:
        await ws.send(json.dumps(request))

        expecting_audio = False

        async for message in ws:
            if isinstance(message, str):
                data = json.loads(message)
                msg_type = data.get("type")

                if msg_type == "error":
                    raise RuntimeError(f"[{data['code']}] {data['message']}")

                elif msg_type == "audio_chunk":
                    expecting_audio = True
                    chunk_idx = data["chunk_index"]
                    timing = data.get("timing", {})
                    if chunk_idx == 0 and "prefill_ms" in timing:
                        print(f"  첫 청크 도착 (TTFA): prefill={timing['prefill_ms']:.0f}ms")

                elif msg_type == "completed":
                    t = data["timing"]
                    print(f"  완료 — {data['total_chunks']}개 청크 / "
                          f"{t.get('duration_s', 0):.2f}초 / "
                          f"wall={t.get('total_wall_ms', 0):.0f}ms / "
                          f"VRAM={t.get('peak_vram_mb', 0):.0f}MB")
                    break

            elif isinstance(message, bytes) and expecting_audio:
                # OGG/Opus → float32 via ffmpeg
                pcm = opus_to_float32(message)
                audio_chunks.append(pcm)
                expecting_audio = False

        # 종료 신호
        await ws.send("shutdown")

    if audio_chunks:
        audio = np.concatenate(audio_chunks)
        sf.write(output_path, audio, SAMPLE_RATE)
        print(f"  저장: {output_path}")

    return data  # completed 메시지
```

---

### 예제 1: CustomVoice — 사전 정의 화자

`Qwen3-TTS-12Hz-1.7B-CustomVoice` 엔드포인트 사용.

```python
# example_custom_voice.py
import asyncio
from client_utils import start_job, wait_for_websocket_address, stream_tts

ENDPOINT_ID = "your-customvoice-endpoint-id"

async def main():
    request = {
        "text": "안녕하세요. 저는 Qwen3 TTS 워커입니다. 반갑습니다!",
        "language": "Korean",
        "mode": "custom_voice",
        "speaker": "aiden",
        "streaming": True,
        "chunk_size": 12,       # ~1초 단위 스트리밍
        "response_format": "opus",
    }

    print("잡 제출 중...")
    job_id = start_job(ENDPOINT_ID, {"input": request})
    print(f"job_id: {job_id}")

    print("WebSocket 주소 대기 중...")
    ws_address = wait_for_websocket_address(ENDPOINT_ID, job_id)
    print(f"연결: ws://{ws_address}")

    await stream_tts(ws_address, request, "output_custom.wav")

asyncio.run(main())
```

---

### 예제 2: Voice Clone — 참조 오디오로 화자 복제

`Qwen3-TTS-12Hz-1.7B-Base` 엔드포인트 사용.

```python
# example_voice_clone.py
import asyncio
import base64
from client_utils import start_job, wait_for_websocket_address, stream_tts

ENDPOINT_ID = "your-base-endpoint-id"

async def main():
    # ref_audio는 세 가지 형식 모두 사용 가능:

    # 1) URL (가장 간편)
    ref_audio_value = "https://example.com/my_voice_sample.wav"

    # 2) data URL
    # with open("my_voice_sample.wav", "rb") as f:
    #     b64 = base64.b64encode(f.read()).decode()
    # ref_audio_value = f"data:audio/wav;base64,{b64}"

    # 3) raw base64
    # with open("my_voice_sample.wav", "rb") as f:
    #     ref_audio_value = base64.b64encode(f.read()).decode()

    request = {
        "text": "Hello, this is a cloned voice speaking. How does it sound?",
        "language": "English",
        "mode": "voice_clone",
        "ref_audio": ref_audio_value,
        "ref_text": "This is the reference transcript of the sample audio.",
        "xvec_only": True,          # True: 빠름 / False: 음색 일치도 높음
        "append_silence": True,     # 음소 번짐 방지
        "streaming": True,
        "chunk_size": 8,            # ~0.67초 단위 (더 짧은 지연 원할 때)
        "response_format": "opus",
        "temperature": 0.9,
    }

    print("잡 제출 중...")
    job_id = start_job(ENDPOINT_ID, {"input": request})

    print("WebSocket 주소 대기 중...")
    ws_address = wait_for_websocket_address(ENDPOINT_ID, job_id)

    await stream_tts(ws_address, request, "output_clone.wav")

asyncio.run(main())
```

---

### 예제 3: VoiceDesign — 텍스트 지시문으로 음성 디자인

`Qwen3-TTS-12Hz-1.7B-VoiceDesign` 엔드포인트 사용.

```python
# example_voice_design.py
import asyncio
from client_utils import start_job, wait_for_websocket_address, stream_tts

ENDPOINT_ID = "your-voicedesign-endpoint-id"

VOICE_STYLES = [
    ("warm_narrator",   "Warm, confident narrator with a slight British accent"),
    ("energetic_host",  "Energetic, upbeat podcast host"),
    ("calm_assistant",  "Calm and clear virtual assistant voice"),
]

async def main():
    for name, instruct in VOICE_STYLES:
        print(f"\n[{name}] instruct: {instruct}")

        request = {
            "text": "Welcome to the demonstration of voice design. "
                    "Each style produces a unique voice character.",
            "language": "English",
            "mode": "voice_design",
            "instruct": instruct,
            "streaming": True,
            "chunk_size": 12,
            "response_format": "opus",
        }

        job_id = start_job(ENDPOINT_ID, {"input": request})
        ws_address = wait_for_websocket_address(ENDPOINT_ID, job_id)
        await stream_tts(ws_address, request, f"output_{name}.wav")

asyncio.run(main())
```

---

### 예제 4: WAV 포맷으로 받기 (스트리밍 없이)

```python
# example_nonstreaming_wav.py
import asyncio
import json
import requests
import websockets
from client_utils import start_job, wait_for_websocket_address

ENDPOINT_ID = "your-customvoice-endpoint-id"

async def main():
    request = {
        "text": "스트리밍 없이 WAV 파일 한 번에 받기 예제입니다.",
        "language": "Korean",
        "mode": "custom_voice",
        "speaker": "serena",
        "streaming": False,         # 전체 오디오 완성 후 한 번에 수신
        "response_format": "wav",   # WAV 바이너리로 수신
    }

    job_id = start_job(ENDPOINT_ID, {"input": request})
    ws_address = wait_for_websocket_address(ENDPOINT_ID, job_id)

    uri = f"ws://{ws_address}"
    async with websockets.connect(uri) as ws:
        await ws.send(json.dumps(request))

        wav_bytes = None
        async for message in ws:
            if isinstance(message, str):
                data = json.loads(message)
                if data["type"] == "completed":
                    print(f"완료 — {data['total_samples']} samples")
                    break
                elif data["type"] == "error":
                    raise RuntimeError(data["message"])
            elif isinstance(message, bytes):
                wav_bytes = message  # 완전한 WAV 파일

        await ws.send("shutdown")

    if wav_bytes:
        with open("output_nonstreaming.wav", "wb") as f:
            f.write(wav_bytes)
        print("저장: output_nonstreaming.wav")

asyncio.run(main())
```

---

### 예제 5: 한 연결에서 여러 요청 연속 처리

WebSocket 연결 1개로 여러 텍스트를 순서대로 합성합니다. 연결 재수립 오버헤드가 없습니다.

```python
# example_multi_request.py
import asyncio
import json
import numpy as np
import soundfile as sf
import websockets
from client_utils import start_job, wait_for_websocket_address

ENDPOINT_ID = "your-customvoice-endpoint-id"

TEXTS = [
    "첫 번째 문장입니다.",
    "두 번째 문장입니다.",
    "세 번째이자 마지막 문장입니다.",
]


async def synthesize_one(ws, text: str, index: int) -> np.ndarray:
    """단일 요청을 보내고 오디오 배열을 반환합니다."""
    request = {
        "text": text,
        "language": "Korean",
        "mode": "custom_voice",
        "speaker": "aiden",
        "streaming": True,
        "response_format": "opus",
    }
    await ws.send(json.dumps(request))

    audio_chunks = []
    expecting_audio = False

    async for message in ws:
        if isinstance(message, str):
            data = json.loads(message)
            if data["type"] == "completed":
                print(f"  [{index}] 완료 — {data['total_samples']} samples")
                break
            elif data["type"] == "error":
                raise RuntimeError(data["message"])
            elif data["type"] == "audio_chunk":
                expecting_audio = True
        elif isinstance(message, bytes) and expecting_audio:
            pcm = opus_to_float32(message)
            audio_chunks.append(pcm)
            expecting_audio = False

    return np.concatenate(audio_chunks) if audio_chunks else np.array([])


async def main():
    job_id = start_job(ENDPOINT_ID, {"input": {"text": TEXTS[0], "mode": "custom_voice", "speaker": "aiden", "language": "Korean"}})
    ws_address = wait_for_websocket_address(ENDPOINT_ID, job_id)

    uri = f"ws://{ws_address}"
    all_audio = []

    async with websockets.connect(uri) as ws:
        for i, text in enumerate(TEXTS):
            print(f"[{i}] 합성: {text}")
            audio = await synthesize_one(ws, text, i)
            all_audio.append(audio)

        await ws.send("shutdown")

    # 모든 오디오 이어붙이기
    combined = np.concatenate(all_audio)
    sf.write("output_combined.wav", combined, 12000)
    print(f"\n최종 파일: output_combined.wav ({len(combined)/12000:.2f}초)")

asyncio.run(main())
```

---

## 오류 코드 목록

| code | 원인 | 해결 방법 |
|------|------|-----------|
| `INVALID_JSON` | 요청이 유효한 JSON이 아님 | JSON 형식 확인 |
| `MISSING_TEXT` | `text` 필드 누락 또는 빈 값 | `text` 필드 추가 |
| `INVALID_MODE` | 지원하지 않는 mode | `voice_clone` / `custom_voice` / `voice_design` 중 선택 |
| `INVALID_LANGUAGE` | 지원하지 않는 language | 레퍼런스 표의 언어 목록 참조 |
| `MISSING_SPEAKER` | custom_voice 모드에서 `speaker` 누락 | `speaker` 필드 추가 |
| `MISSING_REF_AUDIO` | voice_clone 모드에서 `ref_audio` 또는 `ref_text` 누락 | 두 필드 모두 추가 |
| `MISSING_INSTRUCT` | voice_design 모드에서 `instruct` 누락 | `instruct` 필드 추가 |
| `INVALID_BASE64` | `ref_audio`가 유효한 base64가 아님 | 인코딩 방식 확인 |
| `INVALID_PARAMETER` | 수치 파라미터 범위 초과 | 레퍼런스 표의 범위 내로 조정 |
| `INVALID_REF_AUDIO` | data URL 또는 base64 디코딩 실패 | 인코딩 형식 확인 |
| `REF_AUDIO_DOWNLOAD_ERROR` | URL에서 참조 오디오 다운로드 실패 | URL 접근 가능 여부 확인 (재시도 가능) |
| `MODEL_LOAD_ERROR` | 모델 로딩 실패 | 컨테이너 로그 확인 |
| `INFERENCE_ERROR` | 추론 중 예기치 않은 오류 | `details` 필드 및 `logs` 확인 |
| `CUDA_OOM` | GPU 메모리 부족 | `max_new_tokens` 줄이기 또는 텍스트 단축 |
| `UNEXPECTED_BINARY` | 텍스트 대신 바이너리 메시지 전송됨 | JSON 텍스트 메시지로 전송 |
