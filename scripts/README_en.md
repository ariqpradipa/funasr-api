# Script Documentation

## RMS Audio Analysis Tool

Analyzes RMS energy time series of audio files to help determine the optimal threshold for far-field sound filtering.

## Features

- ✅ Supports multiple audio formats (WAV, MP3, FLAC, etc.)
- ✅ Supports stereo, left channel, and right channel selection
- ✅ Generates RMS time series plots and distribution histograms
- ✅ Provides detailed statistical analysis and threshold recommendations
- ✅ Customizable chunk size (default 240ms, consistent with streaming ASR)

## Installing Dependencies

```bash
./scripts/sync_cpu_env.sh
```

## Usage

### Basic Usage

```bash
# Analyze stereo audio (default)
.venv/bin/python scripts/analyze_audio_rms.py audio.wav

# Analyze left channel only
.venv/bin/python scripts/analyze_audio_rms.py audio.wav --channel left

# Analyze right channel only
.venv/bin/python scripts/analyze_audio_rms.py audio.wav --channel right
```

### Advanced Usage

```bash
# Custom threshold
.venv/bin/python scripts/analyze_audio_rms.py audio.wav --threshold 0.015

# Custom chunk size (e.g., 160ms)
.venv/bin/python scripts/analyze_audio_rms.py audio.wav --chunk-size 160

# Save plot to file
.venv/bin/python scripts/analyze_audio_rms.py audio.wav --output analysis.png

# Output statistics only, without showing plots
.venv/bin/python scripts/analyze_audio_rms.py audio.wav --no-plot
```

### Complete Example

```bash
# Analyze right channel with 0.015 threshold, save plot
.venv/bin/python scripts/analyze_audio_rms.py recording.wav \
  --channel right \
  --threshold 0.015 \
  --output rms_analysis.png
```

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `audio_file` | Required | - | Path to the audio file |
| `--channel` | Optional | `stereo` | Channel selection: `stereo`, `left`, `right` |
| `--threshold` | Optional | `0.01` | RMS energy threshold |
| `--chunk-size` | Optional | `240` | Chunk size in milliseconds |
| `--output` | Optional | - | Path to save the plot |
| `--no-plot` | Flag | - | Do not show plots, output statistics only |

## Output Description

### Statistics

The script outputs the following statistics:

1. **Basic Statistics**
   - Minimum, maximum, mean, median, standard deviation

2. **Percentiles**
   - P10, P25, P50, P75, P90, P95, P99

3. **Threshold Analysis**
   - Number and percentage of frames above/below threshold

4. **Recommended Thresholds**
   - Conservative mode (high sensitivity): P10
   - Relaxed mode (recommended): P25
   - Strict mode (low false triggers): 50% of mean

### Visualizations

Two plots are generated:

1. **RMS Time Series Plot**
   - Shows RMS energy changes throughout the audio
   - Green areas: near-field audio (>= threshold)
   - Red areas: far-field audio (< threshold)
   - Red dashed line: current threshold

2. **RMS Distribution Histogram**
   - Shows the distribution of RMS values
   - Red dashed line: current threshold
   - Orange dashed line: mean
   - Green dashed line: median

## Use Cases

### 1. Determine Initial Threshold

Record a test audio containing both near-field speech and far-field ambient sounds, then:

```bash
.venv/bin/python scripts/analyze_audio_rms.py test_audio.wav
```

Review the **recommended thresholds** and select an appropriate mode.

### 2. Compare Different Channels

If using a stereo microphone, compare left and right channels:

```bash
.venv/bin/python scripts/analyze_audio_rms.py audio.wav --channel left --output left.png
.venv/bin/python scripts/analyze_audio_rms.py audio.wav --channel right --output right.png
```

### 3. Verify Threshold Effectiveness

Use custom thresholds to evaluate filtering performance:

```bash
# Test relaxed mode
.venv/bin/python scripts/analyze_audio_rms.py audio.wav --threshold 0.01

# Test strict mode
.venv/bin/python scripts/analyze_audio_rms.py audio.wav --threshold 0.015

# Test conservative mode
.venv/bin/python scripts/analyze_audio_rms.py audio.wav --threshold 0.005
```

### 4. Batch Analysis

To analyze multiple files in batch, use a simple loop:

```bash
#!/bin/bash
for file in recordings/*.wav; do
    echo "Analyzing: $file"
    .venv/bin/python scripts/analyze_audio_rms.py "$file" \
      --threshold 0.01 \
      --no-plot \
      --output "analysis/$(basename "$file" .wav).png"
done
```

## Output Example

```
==============================================================
Audio RMS Time Series Analysis Tool
==============================================================

📁 File: test_audio.wav
🎚️  Channel: stereo
📊 Chunk size: 240ms
🎯 Threshold: 0.010000

Loading audio...
✓ Using stereo (dual-channel average)
✓ Sample rate: 16000 Hz
✓ Duration: 30.50 seconds
✓ Number of samples: 488000

Analyzing RMS time series (chunk size: 240ms)...
✓ Analyzed 127 audio chunks

==============================================================
RMS Statistical Analysis
==============================================================

📊 Basic Statistics:
  - Minimum: 0.000234
  - Maximum: 0.085432
  - Mean: 0.012567
  - Median: 0.009234
  - Standard Deviation: 0.015678

📈 Percentiles:
  - P10: 0.002345
  - P25: 0.005678
  - P50: 0.009234
  - P75: 0.015432
  - P90: 0.035678
  - P95: 0.045678
  - P99: 0.075432

🎯 Threshold Analysis (current threshold: 0.010000):
  - Frames above threshold: 65 (51.2%)
  - Frames below threshold: 62 (48.8%)

💡 Recommended Threshold Range:
  - Conservative Mode (High Sensitivity): 0.002345 (P10)
  - Relaxed Mode (Recommended):     0.005678 (P25)
  - Strict Mode (Low False Triggers):   0.006284 (50% of mean)
==============================================================
```

## Tuning Recommendations

1. **Record Test Audio**
   - Include normal speech (near-field)
   - Include distant speech or TV sounds (far-field)
   - Include quiet moments (ambient sound)

2. **Analyze and Select Threshold**
   - Review the time series plot to observe RMS differences between near-field and far-field
   - Review the distribution histogram to find clear separation points
   - Reference the recommended threshold range

3. **Verify Effectiveness**
   - Test the selected threshold in actual application
   - If there are too many false triggers, increase the threshold
   - If normal speech is being filtered out, decrease the threshold

4. **Fine-Tuning**
   - Relaxed mode (0.01) is suitable for most scenarios
   - Use strict mode (0.015) in noisy environments
   - Use conservative mode (0.005) in quiet environments

## Troubleshooting

### Problem: Unable to load audio file

```bash
# Install required libraries
./scripts/sync_cpu_env.sh

# For MP3 files, you may also need
./scripts/sync_cpu_env.sh
```

### Problem: Garbled Chinese characters

The script is configured with Chinese fonts. If characters still appear garbled:

1. macOS: Will automatically use 'Arial Unicode MS'
2. Windows: Will automatically use 'SimHei'
3. Linux: Need to install Chinese fonts

### Problem: Plot does not display

```bash
# Use when running in background or via SSH connection
python scripts/analyze_audio_rms.py audio.wav --no-plot --output analysis.png
```

## Relationship with Far-Field Filtering Feature

This tool uses the same RMS calculation method as `app/utils/audio_filter.py`, ensuring that analysis results are consistent with actual runtime behavior.

After determining the threshold, set it in the configuration file:

```bash
# docker-compose.yml
environment:
  - ASR_NEARFIELD_RMS_THRESHOLD=0.01  # Use the threshold determined from analysis
```

Or in the `.env` file:

```bash
ASR_NEARFIELD_RMS_THRESHOLD=0.01
```

## Related Documentation

- [Far-Field Filtering Feature Documentation](../docs/nearfield_filter.md)
- [Deployment Configuration Guide](../docs/deployment.md)
