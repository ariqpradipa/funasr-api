# -*- coding: utf-8 -*-
"""
ASR Engine Base Module
Contains abstract base classes and dataclass definitions
"""

import os
import time
import logging
from typing import Optional, Dict, List, Any
from abc import ABC, abstractmethod
from enum import Enum
from dataclasses import dataclass

from app.core.config import settings
from app.core.exceptions import DefaultServerErrorException
from app.core.logging import log_inference_metrics
from app.utils.audio import get_audio_duration


logger = logging.getLogger(__name__)


@dataclass
class WordToken:
    """Word-level timestamp information."""

    text: str  # Word text
    start_time: float  # Start time (seconds)
    end_time: float  # End time (seconds)


@dataclass
class ASRSegmentResult:
    """ASR segment recognition result."""

    text: str  # Segment recognition text
    start_time: float  # Start time (seconds)
    end_time: float  # End time (seconds)
    speaker_id: Optional[str] = None  # Speaker ID (multi-speaker mode)
    word_tokens: Optional[List[WordToken]] = None  # Word-level timestamps (optional)


@dataclass
class ASRFullResult:
    """ASR full recognition result (supports long audio)."""

    text: str  # Full recognition text
    segments: List[ASRSegmentResult]  # Segment results
    duration: float  # Total audio duration (seconds)


@dataclass
class ASRRawResult:
    """ASR raw recognition result (includes timestamps)."""

    text: str  # Full recognition text
    segments: List[ASRSegmentResult]  # Segment results (parsed from VAD timestamps)


class ModelType(Enum):
    """Model type enumeration."""

    OFFLINE = "offline"
    REALTIME = "realtime"


class BaseASREngine(ABC):
    """Base ASR engine abstract base class."""

    # Default maximum audio duration limit (seconds)
    MAX_AUDIO_DURATION_SEC = 60.0

    @abstractmethod
    def transcribe_file(
        self,
        audio_path: str,
        hotwords: str = "",
        enable_punctuation: bool = False,
        enable_itn: bool = False,
        enable_vad: bool = False,
        sample_rate: int = 16000,
    ) -> str:
        """Transcribe audio file."""
        pass

    @abstractmethod
    def transcribe_file_with_vad(
        self,
        audio_path: str,
        hotwords: str = "",
        enable_punctuation: bool = True,
        enable_itn: bool = True,
        sample_rate: int = 16000,
        **kwargs,
    ) -> ASRRawResult:
        """Transcribe audio file with VAD, returning segmented results with timestamps."""
        pass

    def transcribe_long_audio(
        self,
        audio_path: str,
        hotwords: str = "",
        enable_punctuation: bool = False,
        enable_itn: bool = False,
        sample_rate: int = 16000,
        enable_speaker_diarization: bool = True,
        word_timestamps: bool = False,
        task_id: Optional[str] = None,
    ) -> ASRFullResult:
        """Transcribe long audio file (automatic segmentation)."""
        from app.utils.audio_splitter import AudioSplitter

        # Start performance timing
        start_time = time.time()
        model_id = getattr(self, 'model_id', 'unknown')

        task_prefix = f"[{task_id}] " if task_id else ""

        logger.info(
            f"{task_prefix}[transcribe_long_audio] Audio: {audio_path}, "
            f"speaker_diarization={enable_speaker_diarization}, word_level={word_timestamps}"
        )

        try:
            # Get audio duration
            duration = get_audio_duration(audio_path)
            logger.info(f"{task_prefix}[transcribe_long_audio] Audio duration: {duration:.2f}s")

            # Use segmentation processing uniformly
            speaker_segments = None
            audio_segments = None

            if enable_speaker_diarization:
                # Multi-speaker: use speaker diarization
                from app.utils.speaker_diarizer import SpeakerDiarizer

                logger.info(f"{task_prefix}Using speaker diarization mode")
                diarizer = SpeakerDiarizer()
                speaker_segments = diarizer.split_audio_by_speakers(audio_path)

                if not speaker_segments:
                    logger.warning(f"{task_prefix}Speaker diarization detected no segments, fallback to VAD segmentation")

            if not speaker_segments:
                # Single speaker: use VAD segmentation
                logger.info(f"{task_prefix}Using VAD segmentation mode")
                splitter = AudioSplitter(device=self.device)
                audio_segments = splitter.split_audio_file(audio_path)

            # Select segments to process
            segments_to_process = speaker_segments if speaker_segments else audio_segments
            if not segments_to_process:
                raise DefaultServerErrorException("Audio segmentation failed: no segments generated")

            logger.info(f"{task_prefix}Audio segmented into {len(segments_to_process)} segments")

            results: List[ASRSegmentResult] = []
            all_texts: List[str] = []

            # Use batch inference
            batch_size = settings.ASR_BATCH_SIZE
            logger.info(
                f"{task_prefix}Using batch inference, batch_size={batch_size}, "
                f"word_timestamps={word_timestamps}"
            )

            for batch_start in range(0, len(segments_to_process), batch_size):
                batch_end = min(batch_start + batch_size, len(segments_to_process))
                batch_segments = segments_to_process[batch_start:batch_end]

                logger.info(
                    f"{task_prefix}Inference batch "
                    f"{batch_start//batch_size + 1}/{(len(segments_to_process) + batch_size - 1)//batch_size}: "
                    f"segments {batch_start+1}-{batch_end}/{len(segments_to_process)}"
                )

                try:
                    # Batch inference with timestamp support
                    batch_results = self._transcribe_batch(
                        segments=batch_segments,
                        hotwords=hotwords,
                        enable_punctuation=enable_punctuation,
                        enable_itn=enable_itn,
                        sample_rate=sample_rate,
                        word_timestamps=word_timestamps,
                    )

                    for seg, result in zip(batch_segments, batch_results):
                        if result and result.text:
                            start_sec = float(getattr(seg, "start_sec", 0.0))
                            end_sec = float(getattr(seg, "end_sec", start_sec))
                            results.append(
                                ASRSegmentResult(
                                    text=result.text,
                                    start_time=start_sec,
                                    end_time=end_sec,
                                    speaker_id=getattr(seg, "speaker_id", None),
                                    word_tokens=result.word_tokens if word_timestamps else None,
                                )
                            )
                            all_texts.append(result.text)

                    logger.info(
                        f"{task_prefix}Batch inference completed, valid segments: "
                        f"{len([r for r in batch_results if r and r.text])}"
                    )

                except Exception as e:
                    logger.error(f"{task_prefix}Batch inference failed: {e}, skipping this batch")

            # Cleanup temporary files (independent cleanup to avoid missing conditions)
            try:
                if speaker_segments:
                    from app.utils.speaker_diarizer import SpeakerDiarizer
                    SpeakerDiarizer.cleanup_segments(speaker_segments)
                if audio_segments:
                    AudioSplitter.cleanup_segments(audio_segments)
            except Exception as e:
                logger.warning(f"Error cleaning up temporary files: {e}")

            full_text = "\n".join(all_texts)

            logger.info(
                f"Long audio recognition completed, {len(results)} valid segments, "
                f"total characters: {len(full_text)}"
            )

            # Calculate performance metrics
            total_duration_ms = (time.time() - start_time) * 1000

            # Log structured metrics
            # Apply timestamp scaling if sidecar file exists
            tsscale_path = audio_path + ".tsscale"
            if os.path.exists(tsscale_path):
                try:
                    with open(tsscale_path, "r") as f:
                        ts_scale = float(f.read().strip())
                    if ts_scale != 1.0:
                        for seg in results:
                            seg.start_time *= ts_scale
                            seg.end_time *= ts_scale
                            if seg.word_tokens:
                                for wt in seg.word_tokens:
                                    wt.start_time *= ts_scale
                                    wt.end_time *= ts_scale
                        duration *= ts_scale
                    logger.info(f"{task_prefix}Timestamp scaling applied: scale={ts_scale:.6f}")
                except Exception as e:
                    logger.warning(f"{task_prefix}Failed to apply timestamp scaling: {e}")

            log_inference_metrics(
                logger=logger,
                message="Long audio recognition completed",
                task_id=task_id,
                duration_ms=total_duration_ms,
                audio_duration_sec=duration,
                model_id=model_id,
                status="success",
                segments_count=len(results),
                batch_size=settings.ASR_BATCH_SIZE,
                enable_speaker_diarization=enable_speaker_diarization,
                word_timestamps=word_timestamps,
            )

            return ASRFullResult(
                text=full_text,
                segments=results,
                duration=duration,
            )

        except Exception as e:
            # Performance metrics on failure
            total_duration_ms = (time.time() - start_time) * 1000
            try:
                duration = get_audio_duration(audio_path)
            except Exception:
                duration = 0

            log_inference_metrics(
                logger=logger,
                message="Long audio recognition failed",
                task_id=task_id,
                duration_ms=total_duration_ms,
                audio_duration_sec=duration,
                model_id=model_id,
                status="error",
                error=str(e),
            )

            logger.error(f"Long audio recognition failed: {e}")
            raise DefaultServerErrorException(f"Long audio recognition failed: {str(e)}")

    @abstractmethod
    def is_model_loaded(self) -> bool:
        """Check if model is loaded."""
        pass

    @property
    @abstractmethod
    def device(self) -> str:
        """Get device information."""
        pass

    @property
    @abstractmethod
    def supports_realtime(self) -> bool:
        """Whether realtime recognition is supported."""
        pass

    def _transcribe_batch(
        self,
        segments: List[Any],
        hotwords: str = "",
        enable_punctuation: bool = False,
        enable_itn: bool = False,
        sample_rate: int = 16000,
        word_timestamps: bool = False,
    ) -> List[ASRSegmentResult]:
        """Batch inference multiple audio segments."""
        # Default implementation: infer one by one (subclasses can implement true batch processing)
        results = []
        for idx, seg in enumerate(segments):
            try:
                if not seg.temp_file:
                    logger.warning(f"Batch segment {idx + 1} temporary file does not exist, skipping")
                    results.append(ASRSegmentResult(text="", start_time=0.0, end_time=0.0))
                    continue

                if word_timestamps:
                    # Need timestamps: use transcribe_file_with_vad
                    raw_result = self.transcribe_file_with_vad(
                        audio_path=seg.temp_file,
                        hotwords=hotwords,
                        enable_punctuation=enable_punctuation,
                        enable_itn=enable_itn,
                        sample_rate=sample_rate,
                        word_timestamps=True,
                    )
                    if raw_result.segments:
                        result_seg = raw_result.segments[0]
                        results.append(
                            ASRSegmentResult(
                                text=result_seg.text,
                                start_time=seg.start_sec,
                                end_time=seg.end_sec,
                                speaker_id=getattr(seg, 'speaker_id', None),
                                word_tokens=result_seg.word_tokens,
                            )
                        )
                    else:
                        results.append(
                            ASRSegmentResult(
                                text=raw_result.text,
                                start_time=seg.start_sec,
                                end_time=seg.end_sec,
                                speaker_id=getattr(seg, 'speaker_id', None),
                            )
                        )
                else:
                    # No timestamps needed: use transcribe_file
                    text = self.transcribe_file(
                        audio_path=seg.temp_file,
                        hotwords=hotwords,
                        enable_punctuation=enable_punctuation,
                        enable_itn=enable_itn,
                        enable_vad=False,
                        sample_rate=sample_rate,
                    )
                    results.append(
                        ASRSegmentResult(
                            text=text or "",
                            start_time=seg.start_sec,
                            end_time=seg.end_sec,
                            speaker_id=getattr(seg, 'speaker_id', None),
                        )
                    )
            except Exception as e:
                logger.error(f"Batch segment {idx + 1} inference failed: {e}")
                results.append(
                    ASRSegmentResult(
                        text="",
                        start_time=getattr(seg, 'start_sec', 0.0),
                        end_time=getattr(seg, 'end_sec', 0.0),
                        speaker_id=getattr(seg, 'speaker_id', None),
                    )
                )

        return results

    @staticmethod
    def _detect_device(device: str = "auto") -> str:
        """Detect available device."""
        from app.core.device import detect_device

        return detect_device(device)


class RealTimeASREngine(BaseASREngine):
    """Realtime ASR engine abstract base class."""

    @property
    def supports_realtime(self) -> bool:
        """Supports realtime recognition."""
        return True

    @abstractmethod
    def transcribe_websocket(
        self,
        audio_chunk: bytes,
        cache: Optional[Dict] = None,
        is_final: bool = False,
        **kwargs,
    ) -> str:
        """WebSocket streaming speech recognition."""
        pass
