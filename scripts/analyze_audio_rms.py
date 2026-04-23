#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Audio RMS Timeline Analysis Tool

Analyzes RMS energy of audio files to help determine far-field filtering thresholds.
Supports stereo, left channel, and right channel selection.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from typing import Optional

# Configure Chinese display
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_audio(file_path: str, channel: str = 'stereo') -> tuple:
    """Load audio file

    Args:
        file_path: Audio file path
        channel: Channel selection ('stereo', 'left', 'right')

    Returns:
        (audio_data, sample_rate): Audio data and sample rate
    """
    file_ext = Path(file_path).suffix.lower()

    if file_ext == '.wav':
        import wave
        with wave.open(file_path, 'rb') as wav_file:
            sample_rate = wav_file.getframerate()
            n_channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            n_frames = wav_file.getnframes()

            # Read audio data
            audio_bytes = wav_file.readframes(n_frames)

            # Convert to numpy array
            if sample_width == 2:  # 16-bit
                audio_int = np.frombuffer(audio_bytes, dtype=np.int16)
            elif sample_width == 4:  # 32-bit
                audio_int = np.frombuffer(audio_bytes, dtype=np.int32)
            else:
                raise ValueError(f"Unsupported sample bit depth: {sample_width}")

            # Convert to float32 (-1.0 to 1.0)
            audio_float = audio_int.astype(np.float32) / (2 ** (8 * sample_width - 1))

            # Handle multiple channels
            if n_channels > 1:
                audio_float = audio_float.reshape(-1, n_channels)
                if channel == 'left':
                    audio_float = audio_float[:, 0]
                    print(f"  Using left channel")
                elif channel == 'right':
                    audio_float = audio_float[:, 1]
                    print(f"  Using right channel")
                else:  # stereo - average
                    audio_float = np.mean(audio_float, axis=1)
                    print(f"  Using stereo (dual channel average)")
            else:
                print(f"  Using mono channel")

            return audio_float, sample_rate

    else:
        # Try using soundfile or librosa
        try:
            import soundfile as sf
            audio_float, sample_rate = sf.read(file_path)

            if len(audio_float.shape) > 1:  # Multi-channel
                if channel == 'left':
                    audio_float = audio_float[:, 0]
                    print(f"  Using left channel")
                elif channel == 'right':
                    audio_float = audio_float[:, 1]
                    print(f"  Using right channel")
                else:
                    audio_float = np.mean(audio_float, axis=1)
                    print(f"  Using stereo (dual channel average)")
            else:
                print(f"  Using mono channel")

            return audio_float, sample_rate

        except ImportError:
            print("Error: Please run ./scripts/sync_cpu_env.sh to install soundfile dependencies")
            sys.exit(1)


def calculate_rms_energy(audio_array: np.ndarray) -> float:
    """Calculate audio RMS energy

    Args:
        audio_array: float32 audio array, range -1.0 to 1.0

    Returns:
        RMS energy value
    """
    if len(audio_array) == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio_array ** 2)))


def analyze_rms_timeline(audio_data: np.ndarray, sample_rate: int,
                         chunk_size_ms: int = 240) -> tuple:
    """Analyze audio RMS timeline

    Args:
        audio_data: Audio data
        sample_rate: Sample rate
        chunk_size_ms: Chunk size in milliseconds

    Returns:
        (time_points, rms_values): Time points and corresponding RMS values
    """
    chunk_samples = int(sample_rate * chunk_size_ms / 1000)
    n_chunks = len(audio_data) // chunk_samples

    time_points = []
    rms_values = []

    for i in range(n_chunks):
        start_idx = i * chunk_samples
        end_idx = start_idx + chunk_samples
        chunk = audio_data[start_idx:end_idx]

        rms = calculate_rms_energy(chunk)
        time_s = (start_idx + chunk_samples / 2) / sample_rate

        time_points.append(time_s)
        rms_values.append(rms)

    return np.array(time_points), np.array(rms_values)


def print_statistics(rms_values: np.ndarray, threshold: float = 0.01):
    """Print RMS statistics

    Args:
        rms_values: RMS value array
        threshold: Threshold
    """
    print("\n" + "="*60)
    print("RMS Statistical Analysis")
    print("="*60)

    print(f"\n  Basic Statistics:")
    print(f"  - Min: {np.min(rms_values):.6f}")
    print(f"  - Max: {np.max(rms_values):.6f}")
    print(f"  - Mean: {np.mean(rms_values):.6f}")
    print(f"  - Median: {np.median(rms_values):.6f}")
    print(f"  - Std Dev: {np.std(rms_values):.6f}")

    print(f"\n  Percentiles:")
    for p in [10, 25, 50, 75, 90, 95, 99]:
        value = np.percentile(rms_values, p)
        print(f"  - P{p:2d}: {value:.6f}")

    print(f"\n  Threshold Analysis (current threshold: {threshold:.6f}):")
    above_threshold = np.sum(rms_values >= threshold)
    below_threshold = np.sum(rms_values < threshold)
    total = len(rms_values)

    print(f"  - Frames above threshold: {above_threshold} ({above_threshold/total*100:.1f}%)")
    print(f"  - Frames below threshold: {below_threshold} ({below_threshold/total*100:.1f}%)")

    print(f"\n  Suggested Threshold Range:")
    # Based on non-zero RMS values
    non_zero_rms = rms_values[rms_values > 0.001]
    if len(non_zero_rms) > 0:
        p10 = np.percentile(non_zero_rms, 10)
        p25 = np.percentile(non_zero_rms, 25)
        mean = np.mean(non_zero_rms)

        print(f"  - Conservative mode (high sensitivity): {p10:.6f} (P10)")
        print(f"  - Relaxed mode (recommended):          {p25:.6f} (P25)")
        print(f"  - Strict mode (low false trigger):     {mean*0.5:.6f} (50% of mean)")

    print("="*60 + "\n")


def plot_rms_timeline(time_points: np.ndarray, rms_values: np.ndarray,
                      threshold: float = 0.01, save_path: Optional[str] = None):
    """Plot RMS timeline

    Args:
        time_points: Time points array
        rms_values: RMS values array
        threshold: Threshold line
        save_path: Save path
    """
    _, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

    # Top plot: RMS timeline
    ax1.plot(time_points, rms_values, linewidth=1, label='RMS Energy', color='steelblue')
    ax1.axhline(y=threshold, color='red', linestyle='--', linewidth=2,
                label=f'Threshold = {threshold:.6f}')

    # Mark areas above threshold
    above_threshold = rms_values >= threshold
    ax1.fill_between(time_points, 0, rms_values, where=above_threshold,
                     alpha=0.3, color='green', label='Near-field audio (>= threshold)')
    ax1.fill_between(time_points, 0, rms_values, where=~above_threshold,
                     alpha=0.3, color='red', label='Far-field audio (< threshold)')

    ax1.set_xlabel('Time (seconds)', fontsize=12)
    ax1.set_ylabel('RMS Energy', fontsize=12)
    ax1.set_title('Audio RMS Energy Timeline Analysis', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(bottom=0)

    # Bottom plot: RMS distribution histogram
    ax2.hist(rms_values, bins=100, color='steelblue', alpha=0.7, edgecolor='black')
    ax2.axvline(x=threshold, color='red', linestyle='--', linewidth=2,
                label=f'Threshold = {threshold:.6f}')
    ax2.axvline(x=np.mean(rms_values), color='orange', linestyle=':', linewidth=2,
                label=f'Mean = {np.mean(rms_values):.6f}')
    ax2.axvline(x=np.median(rms_values), color='green', linestyle=':', linewidth=2,
                label=f'Median = {np.median(rms_values):.6f}')

    ax2.set_xlabel('RMS Energy', fontsize=12)
    ax2.set_ylabel('Frame Count', fontsize=12)
    ax2.set_title('RMS Energy Distribution Histogram', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Chart saved to: {save_path}")

    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description='Audio RMS Timeline Analysis Tool - Helps determine far-field filtering threshold',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze stereo audio (default)
  python analyze_audio_rms.py audio.wav

  # Analyze left channel only
  python analyze_audio_rms.py audio.wav --channel left

  # Analyze right channel only
  python analyze_audio_rms.py audio.wav --channel right

  # Custom threshold and chunk size
  python analyze_audio_rms.py audio.wav --threshold 0.015 --chunk-size 160

  # Save chart
  python analyze_audio_rms.py audio.wav --output rms_analysis.png
        """
    )

    parser.add_argument('audio_file', type=str,
                       help='Audio file path (supports WAV, MP3, FLAC, etc.)')
    parser.add_argument('--channel', type=str, choices=['stereo', 'left', 'right'],
                       default='stereo',
                       help='Channel selection: stereo (stereo average), left (left channel), right (right channel) [default: stereo]')
    parser.add_argument('--threshold', type=float, default=0.01,
                       help='RMS energy threshold [default: 0.01]')
    parser.add_argument('--chunk-size', type=int, default=240,
                       help='Chunk size in milliseconds [default: 240ms, same as streaming ASR]')
    parser.add_argument('--output', '-o', type=str, default=None,
                       help='Path to save chart (e.g. output.png)')
    parser.add_argument('--no-plot', action='store_true',
                       help='Do not show chart, output statistics only')

    args = parser.parse_args()

    # Check if file exists
    if not Path(args.audio_file).exists():
        print(f"Error: File does not exist: {args.audio_file}")
        sys.exit(1)

    print("="*60)
    print("Audio RMS Timeline Analysis Tool")
    print("="*60)
    print(f"\n  File: {args.audio_file}")
    print(f"  Channel: {args.channel}")
    print(f"  Chunk size: {args.chunk_size}ms")
    print(f"  Threshold: {args.threshold:.6f}")
    print()

    # Load audio
    print("Loading audio...")
    audio_data, sample_rate = load_audio(args.audio_file, args.channel)
    duration = len(audio_data) / sample_rate

    print(f"  Sample rate: {sample_rate} Hz")
    print(f"  Duration: {duration:.2f} seconds")
    print(f"  Samples: {len(audio_data)}")

    # Analyze RMS timeline
    print(f"\nAnalyzing RMS timeline (chunk size: {args.chunk_size}ms)...")
    time_points, rms_values = analyze_rms_timeline(audio_data, sample_rate, args.chunk_size)
    print(f"  Analyzed {len(rms_values)} audio chunks")

    # Print statistics
    print_statistics(rms_values, args.threshold)

    # Draw chart
    if not args.no_plot:
        print("Generating chart...")
        plot_rms_timeline(time_points, rms_values, args.threshold, args.output)
    elif args.output:
        print("Saving chart...")
        plot_rms_timeline(time_points, rms_values, args.threshold, args.output)
        # Close display window
        plt.close()


if __name__ == '__main__':
    main()
