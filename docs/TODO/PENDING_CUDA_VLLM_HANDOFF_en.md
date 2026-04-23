# CUDA Qwen3-ASR Official vLLM Migration Handoff

## Purpose

This document records the progress of the current **CUDA Qwen3-ASR -> Official vLLM** migration.

The current goal is not to claim that the migration has been validated on NVIDIA servers, but rather to:

- Record the code changes implemented in this round
- Clarify the current scope pending validation
- Provide a checklist for subsequent joint debugging and performance testing on NVIDIA servers

## Completed in This Round

### 1. CUDA Qwen Adaptation Layer Switched to Official vLLM

New file:

- [app/services/asr/qwen3_vllm.py](../../app/services/asr/qwen3_vllm.py)

Responsibilities:

- Uses official `vllm` for offline Qwen3-ASR inference
- Uses official `vllm` for forced aligner `encode(..., pooling_task="token_classify")`
- Retains a thin streaming state adapter within the project

Currently covered:

- `transcribe_text(...)`
- `transcribe_raw(...)`
- `transcribe_batch(...)`
- `align_transcript(...)`
- `init_streaming_state(...)`
- `feed_stream(...)`
- `finish_stream(...)`

### 2. Qwen3 CUDA Engine Switched to New Adaptation Layer

File:

- [app/services/asr/qwen3_engine.py](../../app/services/asr/qwen3_engine.py)

Current backend semantics:

- `CUDA -> official vLLM`
- `macOS -> CPU Rust`
- `CPU -> vendored QwenASR Rust`

This remove the direct dependency on `qwen-asr[vllm]` under CUDA.

### 3. CUDA Path Changed from "Exclusive Serial" to "Shared Runtime + Capacity Control"

File:

- [app/services/asr/runtime/router.py](../../app/services/asr/runtime/router.py)

Current behavior:

- `QWEN_VLLM` no longer uses `LocalEnginePool(size=1)` exclusive lease
- Changed to a single shared engine
- Capacity control via `asyncio.Semaphore`

Current capacity limit is hardcoded:

- `8`

This means:

- CUDA offline requests no longer queue serially at the service layer
- CUDA Qwen WebSocket connections no longer monopolize the only engine
- vLLM now has the opportunity to perform request scheduling within the shared runtime

### 4. Dependencies and Documentation Synchronized

Files:

- [pyproject.toml](../../pyproject.toml)
- [README.md](../../README.md)
- [docs/README_zh.md](../README_zh.md)
- [docs/deployment.md](../deployment.md)
- [app/api/v1/asr.py](../../app/api/v1/asr.py)

Current documentation updated to state:

- CUDA uses official `vLLM` nightly
- `word_timestamps=true` automatically invokes the forced aligner under both CUDA vLLM and CPU Rust

## Static Validation Completed in This Round

Re-validated on the current workspace on 2026-04-19:

```bash
python -m compileall app
uvx pyright
```

Results:

- `compileall` passed
- `uvx pyright` failed

The current failure is not due to syntax errors in the CUDA vLLM migration code itself, but because the current repository environment cannot reproduce the type-checking prerequisites from the original documentation:

- `pyrightconfig.json` still points to a non-existent virtual environment `.venv-fastapi-test`
- The current workspace only has `.venv`
- The current `.venv` also lacks complete type-checking dependencies (e.g., `torch`)

Therefore, the conclusion "`pyright` has passed" cannot currently be retained as a reproducible validation result; to complete validation, `pyrightconfig.json` needs to be corrected or the corresponding virtual environment needs to be set up.

Supplement:

- The current workspace has corrected `pyrightconfig.json` to point to `.venv`
- After equipping the current `.venv` with CUDA / vLLM dependencies, `uvx pyright` has been re-validated and passed

## Actual CUDA Validation Completed in This Round

Additional joint debugging was performed on the current NVIDIA machine on 2026-04-20, with the following environment characteristics:

- GPU0: `NVIDIA GeForce RTX 4090`, 24GB VRAM
- driver / CUDA: `580.76.05 / 13.0`
- Python: `3.12`
- `torch`: `2.11.0+cu130`
- `vllm`: `0.19.2rc1.dev11+g45232a454`

Successfully validated in this round:

- `/stream/v1/asr/health`
- `/stream/v1/asr?enable_speaker_diarization=false`
- `/stream/v1/asr?enable_speaker_diarization=false&word_timestamps=true`

Actual validation results:

- Health check returns `healthy`
- `qwen3-asr-0.6b` successfully loaded on the CUDA official vLLM path
- Forced aligner successfully loaded as a second official vLLM engine on the same GPU
- `word_timestamps=true` returns word-level timestamps

This round used locally synthesized English speech samples. The recognized text大意 is correct, but there are deviations in proper nouns, for example:

- `Qwen three ASR` was recognized as `QWERTY and three Acer`

This indicates:

- The CUDA offline path is genuinely functional
- The CUDA forced align path is genuinely functional
- However, recognition accuracy still needs to be evaluated with formal English/Chinese samples

This round also confirmed two practical issues:

### 1. Forced Aligner Default VRAM Strategy Causes Startup Failure

Original issue:

- The forced aligner's second vLLM engine defaults to `gpu_memory_utilization=0.9`
- When there's already a main ASR engine on the same GPU, it fails directly due to VRAM budget errors

Current fix:

- [app/services/asr/qwen3_vllm.py](../../app/services/asr/qwen3_vllm.py)

Current strategy:

- Allows explicit override via `QWEN_FORCE_ALIGNER_GPU_MEMORY_UTILIZATION` environment variable
- Default dynamically calculates forced aligner's `gpu_memory_utilization` based on main engine configuration and current free VRAM

### 2. Current GPU Installation Path Has Additional Python Environment Requirements

Two environment issues were also handled during this round of joint debugging:

- The root directory's default GPU environment now directly locks `cu126` wheels, `uv sync` no longer requires manual CUDA `torch` override
- After `numpy` was upgraded to `2.4.x`, the `numba` / `librosa` / CAM++ audio path fails; `numpy<=2.2.x` is actually required

## Validation Still Pending

The following **has not yet been validated on actual NVIDIA servers**:

### 1. Official vLLM 0.19.0 Dependency Installability

To be confirmed:

- Python / CUDA / torch / driver versions on the server
- Whether `vllm[audio]==0.19.0` can be stably installed
- Whether additional pinning of more granular CUDA / Python dependency versions is still needed

### 2. CUDA Offline Inference Availability

To be confirmed:

- `qwen3-asr-1.7b`

Validated:

- `qwen3-asr-0.6b`
- `/stream/v1/asr`

Still pending validation:

- `/v1/audio/transcriptions`
- `qwen3-asr-1.7b`

### 3. CUDA Forced Align Availability

To be confirmed:

- `Qwen/Qwen3-ForcedAligner-0.6B`

Validated:

- `word_timestamps=true`
- English audio samples can return word-level timestamps

Still requires focused validation:

- Chinese audio
- Whether word-level timestamps fall within reasonable ranges

### 4. CUDA Realtime Streaming Availability

WebSocket currently still depends on:

- [app/api/v1/websocket_asr.py](../../app/api/v1/websocket_asr.py)
- [app/services/asr/qwen3_engine.py](../../app/services/asr/qwen3_engine.py)
- [app/services/asr/qwen3_vllm.py](../../app/services/asr/qwen3_vllm.py)

To be confirmed:

- `/ws/v1/asr/qwen`
- Full chain `start -> bytes -> stop`
- Whether partial / final semantics are stable
- Whether shared runtime causes mutual contamination under long-lived connections

### 5. Whether CUDA Concurrency Benefits Actually Hold

Although the service layer has been changed to shared runtime, benefits still need to be measured.

To be confirmed:

- Single-request latency
- 2-way concurrency
- 4-way concurrency
- 8-way concurrency
- Offline REST
- Qwen websocket realtime

## NVIDIA Server Validation Checklist

It is recommended to validate in this order:

### Step 1: Environment and Dependencies

```bash
python -c "import torch; print(torch.__version__)"
python -c "import vllm; print(vllm.__version__)"
nvidia-smi
```

Confirm:

- CUDA is available
- `vllm` can be imported
- GPU VRAM size matches expectations

### Step 2: Service Startup

Recommended to start with a single GPU first:

```bash
DEVICE=cuda:0 python start.py
```

Observe whether the logs show:

- `Loading Qwen3-ASR (official vLLM)`

### Step 3: Offline Recognition

Validate:

- `/stream/v1/asr`
- `/v1/audio/transcriptions`

Key checks:

- English audio
- Chinese audio
- Long audio
- `word_timestamps=false`
- `word_timestamps=true`

### Step 4: Qwen WebSocket Realtime

Validate:

- `/ws/v1/asr/qwen`

Key checks:

- Whether partial text accumulates stably
- Whether final text is correct
- Whether multiple simultaneous connections cross-talk

### Step 5: Concurrency Benchmark

Recommended to test at least:

- 1 / 2 / 4 / 8 concurrent paths
- Long audio
- Offline path
- WebSocket path

Key observations:

- Total time
- Per-request time
- GPU utilization
- VRAM usage
- Whether OOM / CUDA graph / scheduler anomalies occur

## Expected Most Likely Issues

### 1. vLLM Nightly Version Drift

This is the biggest external risk currently.

If the server experiences:

- Installation failures
- Runtime behavior changes
- multimodal/audio API changes

Priority strategy:

- Pin to a working nightly commit
- Stop relying on "always latest"

### 2. Streaming Behavior Not Fully Consistent with `qwen-asr[vllm]`

We brought streaming semantics back into the project this round.

Risk points:

- Partial text rollback strategy
- Context/hotwords生效方式
- Language field parsing

If discrepancies appear, prioritize fixing:

- [app/services/asr/qwen3_vllm.py](../../app/services/asr/qwen3_vllm.py)

### 3. Shared Runtime Concurrency Limit May Not Equal 8

The current `8` is just a conservative starting point, not a validated optimal value.

If server VRAM is smaller or requests are longer, it may be necessary to:

- Lower to `4`
- Or make it a formal configuration option

## Recommended Subsequent Handling Order

If NVIDIA server validation passes, it is recommended to continue in this order:

1. Pin a working `vllm` nightly version
2. Run a CUDA offline benchmark round
3. Run a CUDA websocket benchmark round
4. Decide whether to change shared runtime capacity from hardcoded to configurable based on results
5. Finally clean up potentially stale wording / compatibility comments in the CUDA path

## Current Conclusion

The current status can be understood as:

- **Code modifications completed, and a round of actual CUDA joint debugging has been performed**
- **`compileall` / `pyright` have both been re-validated and passed in the current workspace**
- **CUDA offline REST and forced align validated**
- **However, websocket realtime, 1.7B, Chinese samples, and benchmarks remain incomplete**

Therefore this migration should currently be considered:

- **pending handoff**
- Not "production validation completed"
