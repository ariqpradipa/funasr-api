# FunASR-API Concurrent Performance Testing Scripts

Test the performance of ASR/TTS WebSocket services under different concurrency levels.

## Dependencies

```bash
./scripts/sync_cpu_env.sh
```

## Quick Start

### 1. Start the Service

```bash
# In the project root directory
source .venv/bin/activate
python start.py
```

### 2. Run Tests

```bash
# Full test (ASR + TTS)
.venv/bin/python -m scripts.benchmark.run --audio-file /path/to/audio.wav

# TTS only (no audio file needed)
.venv/bin/python -m scripts.benchmark.run --test-type tts

# ASR only
.venv/bin/python -m scripts.benchmark.run --audio-file /path/to/audio.wav --test-type asr

# Qwen Rust CPU fixed configuration test (fixed VAD segmentation)
.venv/bin/python -m scripts.benchmark.qwen_rust_sensitivity \
  --audio-file /path/to/audio.wav
```

## Command Line Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--host` | localhost | Server hostname |
| `--port` | 8000 | Server port |
| `--audio-file` | - | ASR test audio file path (required when testing ASR) |
| `--test-type` | both | Test type: `asr` / `tts` / `both` |
| `--concurrency` | 5 10 20 50 | Concurrency level list |
| `--output` | ./benchmark_results | Report output directory |
| `--timeout` | 120 | Request timeout (seconds) |
| `--voice` | 中文女 | TTS test voice |

## Qwen Rust CPU Fixed Configuration Test

Used for end-to-end comparison of the vendored Rust backend with fixed workload:

- Same set of VAD segments
- Rust ASR
- Rust forced align
- Run with the Rust concurrency configuration specified by current environment variables

Example:

```bash
# Run with current configuration directly
.venv/bin/python -m scripts.benchmark.qwen_rust_sensitivity \
  --audio-file temp/podcast_demo_10min_16k.wav \
  --json-out temp/qwen_rust_runtime_config.json

# Switch to different concurrency configuration via environment variables, then run
QWEN_RUST_CPU_WORKERS=8 \
QWEN_RUST_ASR_CONCURRENCY=8 \
QWEN_RUST_ALIGN_CONCURRENCY=4 \
.venv/bin/python -m scripts.benchmark.qwen_rust_sensitivity \
  --audio-file temp/podcast_demo_10min_16k.wav \
  --json-out temp/qwen_rust_runtime_config.json
```

Notes:

- The script runs only one set of configurations at a time
- Concurrency is controlled by `QWEN_RUST_CPU_WORKERS`, `QWEN_RUST_ASR_CONCURRENCY`, `QWEN_RUST_ALIGN_CONCURRENCY`
- After completion, a progress log will be output and written to `--json-out`
- If `--json-out` is provided, the script will also automatically generate a `.md` Chinese comparison report with the same name
- You can also explicitly specify the Markdown path:

```bash
.venv/bin/python -m scripts.benchmark.qwen_rust_sensitivity \
  --audio-file temp/podcast_demo_10min_16k.wav \
  --json-out temp/qwen_rust_runtime_config.json \
  --markdown-out temp/qwen_rust_runtime_config_report.md
```

### TTS Streaming Simulation Configuration (config.py)

TTS testing simulates LLM streaming output scenarios, splitting text by punctuation marks (commas, periods, enumeration commas, etc.) and sending gradually:

| Configuration | Default | Description |
|---------------|---------|-------------|
| `tts_chunk_interval` | 0.05 | Sending interval in seconds (simulates LLM generation speed) |

## Usage Examples

```bash
# Custom concurrency levels
.venv/bin/python -m scripts.benchmark.run \
  --audio-file test.wav \
  --concurrency 5 10 20 50 100

# Connect to remote server
.venv/bin/python -m scripts.benchmark.run \
  --host 192.168.1.100 \
  --port 8000 \
  --test-type tts

# Test TTS with different voice
.venv/bin/python -m scripts.benchmark.run \
  --test-type tts \
  --voice 中文男
```

## Test Metrics

### ASR Metrics
- **First Response Latency**: Time from start to receiving the first recognition result
- **Total Processing Time**: Total time from start to recognition completion
- **RTF**: Processing time / audio duration (less than 1.0 means faster than real-time)

### TTS Metrics
- **First Packet Latency**: Time from sending text to receiving the first audio chunk
- **Total Synthesis Time**: Total time from start to synthesis completion
- **RTF**: Synthesis time / generated audio duration

### Statistical Dimensions
Each metric calculates: Average (Avg), P50, P95, P99, Maximum (Max)

## Output Files

Generated in the output directory after test completion:

```
benchmark_results/
├── benchmark_report_20241202_143000.md   # Markdown report
├── first_latency_20241202_143000.png     # First response latency chart
├── rtf_20241202_143000.png               # RTF comparison chart
├── throughput_20241202_143000.png        # Throughput chart
└── total_time_20241202_143000.png        # Total time chart
```

## Report Example

```markdown
## ASR Performance Test Results

### Latency Metrics (milliseconds)

| Concurrency | First Response (Avg) | First Response (P95) | Total Time (Avg) | Total Time (P95) |
|-------------|---------------------|---------------------|------------------|------------------|
| 5           | 245.3               | 312.5               | 62345.2          | 63521.4          |
| 10          | 289.7               | 425.3               | 63245.8          | 65123.6          |

### RTF and Throughput

| Concurrency | RTF (Avg) | RTF (P95) | Throughput (req/s) | Success Rate |
|-------------|-----------|-----------|-------------------|--------------|
| 5           | 1.04      | 1.06      | 0.08              | 100%         |
| 10          | 1.05      | 1.08      | 0.16              | 100%         |
```

## Directory Structure

```
scripts/benchmark/
├── run.py              # Main entry script
├── config.py           # Test configuration
├── clients/
│   ├── base_client.py  # WebSocket client base class
│   ├── asr_client.py   # ASR test client
│   └── tts_client.py   # TTS test client
├── metrics/
│   ├── models.py       # Metric data classes
│   └── statistics.py   # Statistical calculations
├── reporters/
│   ├── markdown_reporter.py  # Markdown report generation
│   └── chart_generator.py    # Chart generation
└── utils/
    ├── audio_utils.py  # Audio file processing
    └── text_generator.py  # Test text generation
```

## Notes

1. **ASR testing requires an audio file**: Recommended to use audio around 1 minute, supports common formats like wav/mp3
2. **TTS testing auto-generates text**: Uses built-in Chinese random sentence generator, no additional preparation needed
3. **TTS simulates streaming input**: Test splits text by punctuation marks (commas, periods, enumeration commas, etc.) and sends gradually, simulating LLM streaming output scenarios
4. **Concurrency testing consumes resources**: Ensure server has sufficient resources during high concurrency tests
5. **RTF Interpretation**:
   - RTF < 1.0: Processing speed faster than real-time, good performance
   - RTF ≈ 1.0: Just real-time processing
   - RTF > 1.0: Processing speed slower than real-time, latency accumulation may occur
