# FunASR-API Deployment Guide

Quick deployment guide for FunASR-API speech recognition service, supporting both CPU/macOS and NVIDIA GPU runtime environments.

If you are continuing to validate the recent CUDA official vLLM migration, please also refer to:

- [PENDING_CUDA_VLLM_HANDOFF.md](./TODO/PENDING_CUDA_VLLM_HANDOFF.md)

Dependency installation now defaults to GPU at the repository root, with CPU as a specialized environment:

| Mode | Command | Description |
|------|------|------|
| GPU | `uv sync` | Linux/NVIDIA runtime, locks CUDA `torch/torchaudio/torchvision` + `vllm[audio]==0.19.0` |
| CPU | `./scripts/sync_cpu_env.sh` | Linux/CPU runtime |

## Quick Deployment

### GPU Version Deployment (Recommended)

Suitable for production environments, providing faster inference:

**Prerequisites:**
- NVIDIA GPU (CUDA 12.6+)
- NVIDIA Container Toolkit installed
- 12GB+ VRAM (16GB+ recommended to support Qwen3-ASR 1.7B)

```bash
# Using docker run (with model mounts)
docker run -d --name funasr-api \
  --gpus all \
  -p 17003:8000 \
  -v ./models/modelscope:/root/.cache/modelscope \
  -v ./models/huggingface:/root/.cache/huggingface \
  -v ./logs:/app/logs \
  -v ./temp:/app/temp \
  -e DEVICE=auto \
  quantatrisk/funasr-api:gpu-latest

# Or use docker-compose (recommended)
docker-compose up -d
```

### Multi-GPU Auto-Parallel Deployment (Recommended)

Suitable for high-concurrency scenarios. This solution is automatically handled by the container entrypoint:
- Spawns multiple ASR instances based on `CUDA_VISIBLE_DEVICES` (1 instance per GPU)
- Automatically generates Nginx upstream and load balances across instances within the container
- Exposes only a single service port externally (default `8000`)

You do not need to manually maintain multiple `docker-compose` service blocks or manually maintain nginx upstream configurations.

```bash
# 4-GPU example: GPU0,1,2,3 each start 1 instance
CUDA_VISIBLE_DEVICES=0,1,2,3 docker-compose up -d
```

Common configurations:
- Single GPU (keep default): `CUDA_VISIBLE_DEVICES=0`
- Dual GPU: `CUDA_VISIBLE_DEVICES=0,1`
- Quad GPU: `CUDA_VISIBLE_DEVICES=0,1,2,3`

**Service Access URLs:**
- API Service: `http://localhost:17003`
- API Docs: `http://localhost:17003/docs`

### CPU Version Deployment

Suitable for development/testing or GPU-less environments:

```bash
docker run -d --name funasr-api \
  -p 17003:8000 \
  -v ./models/modelscope:/root/.cache/modelscope \
  -v ./logs:/app/logs \
  -v ./temp:/app/temp \
  -e DEVICE=cpu \
  quantatrisk/funasr-api:cpu-latest
```

**Note:** The CPU version does not use the GPU/vLLM path.
The current CPU image has integrated QwenASR Rust backend and will automatically select `qwen3-asr-0.6b`.
The CPU image currently uses `RUSTFLAGS="-C target-cpu=native"` during the `amd64/x86_64` build phase to compile the Rust backend; on `arm64`
it maintains a conservative build to avoid introducing non-portable optional instructions in CI/buildx environments. The image defaults to limiting
`OPENBLAS_NUM_THREADS=1` / `OMP_NUM_THREADS=1` / `GOTO_NUM_THREADS=1` to reduce thread contention when multiple runtimes run concurrently.
Under both CUDA vLLM and CPU Rust paths, `word_timestamps=true` will automatically invoke the forced aligner to return word-level timestamps.
Current runtime/device default values are based on the main README:

- `README.md`
- `docs/README_zh.md`

Design background and implementation ideas can be found in:

- Current Qwen3 backend: `CUDA -> vLLM`, `CPU/macOS -> vendored QwenASR Rust`
- Reference project [QwenASR](https://github.com/huanglizhuo/QwenASR)

### macOS / Apple Silicon Local Deployment

Suitable for local Qwen3-ASR inference on M1/M2/M3/M4 machines. macOS now uniformly uses the vendored QwenASR Rust CPU backend.

```bash
./scripts/sync_cpu_env.sh
source .venv/bin/activate
python start.py
```

### Verify Deployment

```bash
# Health check
curl http://localhost:17003/stream/v1/asr/health

# View available models
curl http://localhost:17003/stream/v1/asr/models

# Test speech recognition (Alibaba Cloud protocol)
curl -X POST "http://localhost:17003/stream/v1/asr" \
  -H "Content-Type: application/octet-stream" \
  --data-binary @test.wav

# Test OpenAI compatible interface
curl -X POST "http://localhost:17003/v1/audio/transcriptions" \
  -H "Authorization: Bearer any" \
  -F "file=@test.wav" \
  -F "model=qwen3-asr-1.7b"
```

## Building Images from Source

### Using the Build Script

The project provides a thinner `build.sh` wrapper layer to unify `docker buildx` parameters:

```bash
# Build all versions (CPU + GPU)
./build.sh

# Build GPU version only
./build.sh -t gpu

# Build specified version and push
./build.sh -t all -v 1.0.0 -p

# View help
./build.sh -h
```

**Build Script Parameters:**

| Parameter | Description | Default |
|------|------|------|
| `-a, --arch` | Target architecture: `amd64`, `arm64`, `multi` | `amd64` |
| `-t, --type` | Build type: `cpu`, `gpu`, `all` | `all` |
| `-v, --version` | Version tag | `latest` |
| `-p, --push` | Push to Docker Hub after build | No |
| `-e, --export` | Export single-architecture image as tar.gz | No |
| `-o, --output` | Export directory | `.` |
| `-r, --registry` | Image registry | `quantatrisk` |
| `-n, --no-cache` | Disable Docker build cache | No |

### Manual Build

```bash
# Build CPU version
docker build -t funasr-api:cpu-latest -f Dockerfile.cpu .

# Build GPU version
docker build -t funasr-api:gpu-latest -f Dockerfile.gpu .
```

### Model Description

The service supports the following ASR models:

| Model | Description | Use Cases |
|------|------|------|
| Qwen3-ASR-1.7B ⭐ | Multilingual ASR (52 languages + dialects, word-level timestamps) | CUDA |
| Qwen3-ASR-0.6B | Lightweight multilingual ASR | CUDA / CPU Rust / macOS |
| Paraformer Large | WebSocket realtime recognition capability | CPU/GPU both supported |

**Runtime Model Selection:**

The system automatically selects the appropriate Qwen3-ASR model based on machine resources:
- **VRAM >= 32GB**: Automatically loads `qwen3-asr-1.7b`
- **VRAM < 32GB**: Automatically loads `qwen3-asr-0.6b`
- **No CUDA**: Automatically loads vendored Rust-based `qwen3-asr-0.6b`
- **macOS / Apple Silicon**: Regardless of memory size, always defaults to loading `qwen3-asr-0.6b`; only uses `qwen3-asr-1.7b` when the caller explicitly specifies it

The `paraformer-large` realtime capability is always prepared for WebSocket streaming recognition.

### Model Download

The current default is `HF_HUB_LOCAL_FILES_ONLY=1` enabled. It is recommended to prepare the model cache before startup.
Recommended approach:

```bash
# Interactively export models required by the current runtime plan
./scripts/prepare-models.sh

# Or use the project CLI directly
uv run python -m app.utils.download_models
uv run python -m app.utils.download_models --export-dir ./models
```

For offline deployment, the recommended directory structure is:

```text
./models/
  modelscope/
  huggingface/
```

Then keep the mounts consistent with the compose file:

```yaml
volumes:
  - ./models/modelscope:/root/.cache/modelscope
  - ./models/huggingface:/root/.cache/huggingface
```

## Environment Variable Configuration

### Basic Configuration

| Environment Variable | Default | Description |
|----------|--------|------|
| `HOST` | `0.0.0.0` | Service bind address |
| `PORT` | `8000` | Service port |
| `DEBUG` | `false` | Debug mode (enables /docs access) |
| `LOG_LEVEL` | `INFO` | Log level: DEBUG, INFO, WARNING, ERROR |
| `WORKERS` | `1` | Worker process count (multiprocessing duplicates models, VRAM increases exponentially) |
| `MAX_AUDIO_SIZE` | `2048` | Maximum audio file size (MB, supports units like 2GB) |
| `API_KEY` | - | Unified server authentication key |

### Device Configuration

| Environment Variable | Default | Description |
|----------|--------|------|
| `DEVICE` | `auto` | Device selection: `auto`, `cpu`, `cuda:0` |
| `CUDA_VISIBLE_DEVICES` | `0` | Visible GPU devices, controls instance startup count |

### Built-in Nginx and Rate Limit Configuration

| Environment Variable | Default | Description |
|----------|--------|------|
| `NGINX_RATE_LIMIT_RPS` | `0` | Global requests per second limit, `0` means disabled |
| `NGINX_RATE_LIMIT_BURST` | `0` | Global burst request count, `0` automatically takes `NGINX_RATE_LIMIT_RPS` |

### ASR Model Configuration

| Environment Variable | Default | Description |
|----------|--------|------|
| `ASR_ENABLE_REALTIME_PUNC` | `true` | Whether to enable realtime punctuation model |

### Performance Optimization Configuration

| Environment Variable | Default | Description |
|----------|--------|------|
| `ASR_BATCH_SIZE` | `4` | ASR batch processing size for long audio segments |
| `INFERENCE_THREAD_POOL_SIZE` | Auto | Inference thread pool size; defaults to auto-set by CPU core count |
| `MAX_SEGMENT_SEC` | `30` | Maximum audio segment duration (seconds) |
| `WS_MAX_BUFFER_SIZE` | `160000` | WebSocket audio buffer size (samples) |
| `QWEN_RUST_CPU_WORKERS` | `4` | CPU Rust backend worker count. Rust ASR / forced align default to this count for parallel execution |
| `QWEN_RUST_ASR_CONCURRENCY` | `0` | Rust ASR stage intra-batch concurrency. `0` means follow `QWEN_RUST_CPU_WORKERS` |
| `QWEN_RUST_ALIGN_CONCURRENCY` | `0` | Rust forced align stage intra-batch concurrency. `0` means follow `QWEN_RUST_CPU_WORKERS` |
| `QWENASR_LIBRARY_PATH` | Auto-detect | Override vendored Rust dynamic library path |

### Far-field Filter Configuration

Streaming ASR far-field sound filtering feature, automatically filters far-field sounds and ambient noise:

| Environment Variable | Default | Description |
|----------|--------|------|
| `ASR_ENABLE_NEARFIELD_FILTER` | `true` | Enable far-field sound filtering |
| `ASR_NEARFIELD_RMS_THRESHOLD` | `0.01` | RMS energy threshold |
| `LOG_LEVEL=DEBUG` | - | Enable debug logs when you need to observe filtering details |

Tuning suggestions:

- `ASR_NEARFIELD_RMS_THRESHOLD=0.01` is the current default and recommended starting point
- Increase appropriately in noisy environments to enhance background speech filtering
- Decrease appropriately in quiet environments if soft speech is being dropped
- Temporarily set `LOG_LEVEL=DEBUG` when you need to observe filtering behavior

### Authentication Configuration

| Environment Variable | Default | Description |
|----------|--------|------|
| `API_KEY` | - | Unified server authentication key; compatible with both `Authorization: Bearer` and `X-NLS-Token` |

**Usage Examples:**

```bash
# Using Token
curl -H "X-NLS-Token: your_token" http://localhost:8000/stream/v1/asr/health

# Using Bearer Token (OpenAI compatible)
curl -H "Authorization: Bearer your_token" http://localhost:8000/v1/models
```

### Logging Configuration

| Environment Variable | Default | Description |
|----------|--------|------|
| `LOG_LEVEL` | `INFO` | Log level: `DEBUG`, `INFO`, `WARNING` |
| `LOG_FILE` | `logs/funasr-api.log` | Log file path |
| `LOG_MAX_BYTES` | `20971520` | Maximum size per log file (20MB) |
| `LOG_BACKUP_COUNT` | `50` | Log backup file count |

## Docker Compose Configuration

### Basic Configuration (GPU)

```yaml
services:
  funasr-api:
    image: quantatrisk/funasr-api:gpu-latest
    container_name: funasr-api
    ports:
      - "17003:8000"
    volumes:
      - ./models/modelscope:/root/.cache/modelscope
      - ./models/huggingface:/root/.cache/huggingface
      - ./temp:/app/temp
      - ./logs:/app/logs
    environment:
      - DEBUG=false
      - LOG_LEVEL=INFO
      - DEVICE=auto
      - ASR_BATCH_SIZE=4
      - WORKERS=1
      - INFERENCE_THREAD_POOL_SIZE=4
    restart: unless-stopped
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

### CPU Version Configuration

```yaml
services:
  funasr-api:
    image: quantatrisk/funasr-api:cpu-latest
    container_name: funasr-api
    ports:
      - "17003:8000"
    volumes:
      - ./models/modelscope:/root/.cache/modelscope
      - ./temp:/app/temp
      - ./logs:/app/logs
    environment:
      - DEBUG=false
      - LOG_LEVEL=INFO
      - DEVICE=cpu
      - WORKERS=1
      - INFERENCE_THREAD_POOL_SIZE=1
    restart: unless-stopped
```

### Production Environment Configuration (Built-in Nginx, Recommended)

```yaml
services:
  funasr-api:
    image: quantatrisk/funasr-api:gpu-latest
    container_name: funasr-api
    ports:
      - "17003:8000"
    volumes:
      - ./models/modelscope:/root/.cache/modelscope
      - ./models/huggingface:/root/.cache/huggingface
      - ./temp:/app/temp
      - ./data:/app/data
      - ./logs:/app/logs
    environment:
      - DEBUG=false
      - LOG_LEVEL=INFO
      - DEVICE=auto
      - CUDA_VISIBLE_DEVICES=0,1
      - NGINX_RATE_LIMIT_RPS=20
      - NGINX_RATE_LIMIT_BURST=40
      - WORKERS=1
      - INFERENCE_THREAD_POOL_SIZE=4
      - ASR_BATCH_SIZE=4
    restart: unless-stopped
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

## Service Monitoring

### Health Check

```bash
curl http://localhost:17003/stream/v1/asr/health
```

### Log Monitoring

```bash
# View logs in real-time
docker logs -f funasr-api

# View error logs
docker logs funasr-api 2>&1 | grep -i error
```

### Resource Monitoring

```bash
# Container resource usage
docker stats funasr-api

# GPU usage
docker exec -it funasr-api nvidia-smi
```

## Resource Requirements

### Minimum Configuration (CPU Version)

- CPU: 4 cores
- Memory: 8GB
- Disk: 10GB

### Recommended Configuration (GPU Version)

- CPU: 8 cores
- Memory: 16GB
- GPU: NVIDIA GPU (12GB+ VRAM, including speaker diarization model)
- Disk: 25GB

## Troubleshooting

### Common Issues

| Issue | Symptoms | Solution |
|------|------|----------|
| Insufficient GPU memory | CUDA OOM error | Set `DEVICE=cpu` or use a GPU with larger VRAM |
| Model loading failure / slow | Local model cache missing | First run `./scripts/prepare-models.sh` or `uv run python -m app.utils.download_models` to pre-prepare models |
| Port occupied | Port conflict error | Modify port mapping: `"8080:8000"` |
| Speaker diarization failed | CAM++ model error | Check if models are fully downloaded, check if VRAM is sufficient |

### Debug Mode

```bash
# Enable debug mode
docker run -e DEBUG=true -e LOG_LEVEL=DEBUG ...

# Enter container for debugging
docker exec -it funasr-api /bin/bash
```

## Updating the Service

```bash
# Pull latest image (GPU version)
docker pull quantatrisk/funasr-api:gpu-latest

# Pull latest image (CPU version)
docker pull quantatrisk/funasr-api:cpu-latest

# Restart service
docker-compose down && docker-compose up -d
```
