# -*- coding: utf-8 -*-
"""
Audio Splitting Module
VAD-based intelligent audio segmentation with long audio support
"""

import logging
import numpy as np
import librosa
import soundfile as sf
import tempfile
import os
from typing import List, Tuple, Optional
from dataclasses import dataclass

from ..core.config import settings
from ..core.exceptions import DefaultServerErrorException

logger = logging.getLogger(__name__)


@dataclass
class AudioSegment:
    """Audio segment information"""

    start_ms: int  # Start time (milliseconds)
    end_ms: int  # End time (milliseconds)
    audio_data: Optional[np.ndarray] = None  # Audio data
    temp_file: Optional[str] = None  # Temporary file path
    speaker_id: Optional[str] = None  # Speaker ID (multi-speaker mode)

    @property
    def start_sec(self) -> float:
        """Start time (seconds)"""
        return self.start_ms / 1000.0

    @property
    def end_sec(self) -> float:
        """End time (seconds)"""
        return self.end_ms / 1000.0

    @property
    def duration_ms(self) -> int:
        """Duration (milliseconds)"""
        return self.end_ms - self.start_ms

    @property
    def duration_sec(self) -> float:
        """Duration (seconds)"""
        return self.duration_ms / 1000.0


class AudioSplitter:
    """Audio Splitter

    Uses VAD model to detect speech boundaries, intelligently split long audio
    """

    # Default configuration
    DEFAULT_MIN_SEGMENT_SEC = 1.0  # Minimum segment duration (seconds)
    DEFAULT_SAMPLE_RATE = 16000  # Default sample rate

    def __init__(
        self,
        min_segment_sec: float = DEFAULT_MIN_SEGMENT_SEC,
        device: str = "auto",
    ):
        """Initialize audio splitter

        Args:
            min_segment_sec: Minimum segment duration (seconds)
            device: Computing device ("cuda", "cpu", "auto")
        """
        split_trigger_sec = settings.MAX_SEGMENT_SEC

        self.split_trigger_sec = split_trigger_sec
        self.min_segment_sec = min_segment_sec
        self.split_trigger_ms = int(split_trigger_sec * 1000)
        self.min_segment_ms = int(min_segment_sec * 1000)
        self.device = device

    def get_vad_segments(
        self, audio_path: str
    ) -> List[Tuple[int, int]]:
        """Get speech segments using VAD model

        Args:
            audio_path: Audio file path

        Returns:
            List of speech segments, each element is (start_ms, end_ms)
        """
        try:
            from ..services.asr.engines import get_global_vad_model

            logger.info("Starting VAD speech segment detection...")
            vad_model = get_global_vad_model(self.device)
            if vad_model is None:
                raise DefaultServerErrorException("VAD model not loaded")

            # Call VAD model
            result = vad_model.generate(input=audio_path, cache={})

            if not result or len(result) == 0:
                logger.warning("VAD detected no speech segments")
                return []

            # Parse VAD results
            # FunASR VAD return format: [[start_ms, end_ms], [start_ms, end_ms], ...]
            vad_segments = result[0].get("value", [])

            if not vad_segments:
                logger.warning("VAD result is empty")
                return []

            logger.info(f"VAD detected {len(vad_segments)} speech segments")
            logger.info(
                "Starting to re-segment by VAD boundaries "
                f"(split_trigger={self.split_trigger_sec}s, min_segment={self.min_segment_sec}s)..."
            )
            return [(int(seg[0]), int(seg[1])) for seg in vad_segments]

        except Exception as e:
            logger.error(f"VAD detection failed: {e}")
            raise DefaultServerErrorException(f"VAD detection failed: {str(e)}")

    def merge_segments_greedy(
        self, vad_segments: List[Tuple[int, int]], total_duration_ms: int
    ) -> List[Tuple[int, int]]:
        """Re-segment based on VAD results

        Strategy:
        1. Preserve VAD original boundaries by default, avoid merging continuous speech into ultra-long segments
        2. Only merge adjacent segments for short segments (< min_segment_ms)
        3. Fix overlapping segments to avoid duplicate audio

        Args:
            vad_segments: List of VAD detected speech segments [(start_ms, end_ms), ...]
            total_duration_ms: Total audio duration (milliseconds)

        Returns:
            Merged segment list [(start_ms, end_ms), ...]
        """
        if not vad_segments:
            # No VAD segments, return entire audio (split by max duration)
            return self._split_by_fixed_duration(total_duration_ms)

        # Sort by time and fix boundaries (prevent overflow, overlap)
        sorted_vad = sorted(vad_segments, key=lambda x: x[0])
        normalized: List[Tuple[int, int]] = []
        for raw_start, raw_end in sorted_vad:
            start_ms = max(0, int(raw_start))
            end_ms = min(total_duration_ms, int(raw_end))
            if end_ms <= start_ms:
                continue

            if not normalized:
                normalized.append((start_ms, end_ms))
                continue

            last_end = normalized[-1][1]
            # When overlapping, prioritize keeping boundaries to avoid duplicate sampling with previous segment
            if start_ms < last_end:
                start_ms = last_end

            if end_ms > start_ms:
                normalized.append((start_ms, end_ms))

        if not normalized:
            return self._split_by_fixed_duration(total_duration_ms)

        merged = list(normalized)

        # Only process short segments: merge with adjacent segments (not based on silence gaps)
        idx = 0
        while idx < len(merged):
            start_ms, end_ms = merged[idx]
            duration = end_ms - start_ms

            if duration >= self.min_segment_ms or len(merged) == 1:
                idx += 1
                continue

            if idx == 0:
                # First segment too short: merge with next
                next_end = merged[idx + 1][1]
                merged[idx + 1] = (start_ms, next_end)
                del merged[idx]
                continue

            if idx == len(merged) - 1:
                # Last segment too short: merge with previous
                prev_start, _ = merged[idx - 1]
                merged[idx - 1] = (prev_start, end_ms)
                del merged[idx]
                idx = max(0, idx - 1)
                continue

            # Middle short segment: prioritize merging with side with shorter duration, avoid single segment too long
            prev_start = merged[idx - 1][0]
            next_end = merged[idx + 1][1]
            merged_with_prev_duration = end_ms - prev_start
            merged_with_next_duration = next_end - start_ms

            if merged_with_prev_duration <= merged_with_next_duration:
                merged[idx - 1] = (prev_start, end_ms)
                del merged[idx]
                idx = max(0, idx - 1)
            else:
                merged[idx + 1] = (start_ms, next_end)
                del merged[idx]

        return merged

    def _split_by_fixed_duration(self, total_duration_ms: int) -> List[Tuple[int, int]]:
        """Split by fixed duration (fallback when no VAD)

        Args:
            total_duration_ms: Total audio duration (milliseconds)

        Returns:
            List of split segments
        """
        segments = []
        current = 0
        while current < total_duration_ms:
            end = min(current + self.split_trigger_ms, total_duration_ms)
            if end - current >= self.min_segment_ms:
                segments.append((current, end))
            current = end
        return segments

    def split_audio_file(
        self,
        audio_path: str,
        output_dir: Optional[str] = None,
    ) -> List[AudioSegment]:
        """Split audio file

        Args:
            audio_path: Audio file path
            output_dir: Output directory (optional, uses temporary directory by default)

        Returns:
            List of audio segments
        """
        try:
            # Load audio
            audio_data, sr = librosa.load(audio_path, sr=self.DEFAULT_SAMPLE_RATE)
            total_duration_ms = int(len(audio_data) / sr * 1000)

            logger.info(f"Total audio duration: {total_duration_ms / 1000:.2f} seconds")

            # Check if splitting needed
            if total_duration_ms <= self.split_trigger_ms:
                logger.info("Audio duration within limit, no splitting needed")
                return [
                    AudioSegment(
                        start_ms=0,
                        end_ms=total_duration_ms,
                        audio_data=audio_data,
                        temp_file=audio_path,
                    )
                ]

            # Get VAD segments
            vad_segments = self.get_vad_segments(audio_path)

            # Greedy merge
            merged_segments = self.merge_segments_greedy(vad_segments, total_duration_ms)
            logger.info(f"Re-segmentation complete: original VAD={len(vad_segments)}, output={len(merged_segments)}")

            # Split audio and save to temporary files
            logger.info("Starting to split audio and save temporary files...")
            output_dir = output_dir or settings.TEMP_DIR
            os.makedirs(output_dir, exist_ok=True)

            audio_segments = []
            for idx, (start_ms, end_ms) in enumerate(merged_segments):
                # Calculate sample point range
                start_sample = int(start_ms / 1000 * sr)
                end_sample = int(end_ms / 1000 * sr)

                # Extract audio segment
                segment_data = audio_data[start_sample:end_sample]

                # Save to temporary file
                temp_file = tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".wav",
                    dir=output_dir,
                    prefix=f"segment_{idx:03d}_",
                )
                temp_path = temp_file.name
                temp_file.close()

                sf.write(temp_path, segment_data, sr)

                segment = AudioSegment(
                    start_ms=start_ms,
                    end_ms=end_ms,
                    audio_data=segment_data,
                    temp_file=temp_path,
                )
                audio_segments.append(segment)

                logger.debug(
                    f"Segment {idx + 1}/{len(merged_segments)}: "
                    f"{start_ms / 1000:.2f}s - {end_ms / 1000:.2f}s "
                    f"(duration: {segment.duration_sec:.2f}s)"
                )

            logger.info(f"Audio splitting complete, total {len(audio_segments)} segments")
            return audio_segments

        except Exception as e:
            logger.error(f"Audio splitting failed: {e}")
            raise DefaultServerErrorException(f"Audio splitting failed: {str(e)}")

    @staticmethod
    def cleanup_segments(segments: List[AudioSegment]) -> None:
        """Clean up temporary files

        Args:
            segments: List of audio segments
        """
        for segment in segments:
            if segment.temp_file and os.path.exists(segment.temp_file):
                try:
                    os.remove(segment.temp_file)
                except Exception as e:
                    logger.warning(f"Failed to clean up temporary file: {segment.temp_file}, {e}")


def split_long_audio(
    audio_path: str,
    device: str = "auto",
) -> List[AudioSegment]:
    """Convenience function to split long audio

    Args:
        audio_path: Audio file path
        device: Computing device

    Returns:
        List of audio segments
    """
    splitter = AudioSplitter(device=device)
    return splitter.split_audio_file(audio_path)
