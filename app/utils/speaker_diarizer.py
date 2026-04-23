# -*- coding: utf-8 -*-
"""
Speaker Diarization Module
CAM++ based speaker diarization for multi-speaker audio segmentation
"""

from loguru import logger
import numpy as np
import librosa
import soundfile as sf
import tempfile
import os
import threading
from typing import Any, List, Mapping, Optional, Sequence, cast
from dataclasses import dataclass

import torch

from ..core.config import settings
from ..core.exceptions import DefaultServerErrorException

# Global CAM++ pipeline cache (singleton)
_global_diarization_pipeline: Any | None = None
_diarization_pipeline_lock = threading.Lock()
_diarization_inference_semaphore = threading.BoundedSemaphore(1)


@dataclass
class SpeakerSegment:
    """Speaker segment information"""

    start_ms: int
    end_ms: int
    speaker_id: str
    audio_data: Optional[np.ndarray] = None
    temp_file: Optional[str] = None

    @property
    def start_sec(self) -> float:
        return self.start_ms / 1000.0

    @property
    def end_sec(self) -> float:
        return self.end_ms / 1000.0

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms

    @property
    def duration_sec(self) -> float:
        return self.duration_ms / 1000.0


def _resolve_modelscope_device() -> str:
    """Resolve modelscope pipeline device based on configuration and hardware"""
    from ..core.device import detect_device

    return detect_device(settings.DEVICE)


def _move_pipeline_model_to_device(pipeline_instance: Any, modelscope_device: str) -> None:
    """Migrate pipeline underlying model to target device."""
    if hasattr(pipeline_instance, "device_name"):
        pipeline_instance.device_name = modelscope_device
    model = getattr(pipeline_instance, "model", None)
    if model is not None and hasattr(model, "to"):
        pipeline_instance.model = model.to(modelscope_device)


def _create_modelscope_pipeline(
    *,
    task: Any,
    model: str,
    modelscope_device: str,
    model_revision: Optional[str] = None,
) -> Any:
    """Create modelscope pipeline, migrate underlying model to target device when needed."""
    from modelscope.pipelines import pipeline

    pipeline_kwargs: dict[str, Any] = {
        "task": task,
        "model": model,
        "device": modelscope_device,
    }
    if model_revision is not None:
        pipeline_kwargs["model_revision"] = model_revision

    pipeline_instance = pipeline(**pipeline_kwargs)
    _move_pipeline_model_to_device(pipeline_instance, modelscope_device)
    return pipeline_instance


def _enable_batched_sv(
    pipeline_instance: Any,
    modelscope_device: str,
    max_batch_size: int = 32,
) -> Any:
    """
    Enable batched SV inference for speaker diarization pipeline.

    Original pipeline forward method calls sv_pipeline one by one to extract embeddings,
    here changed to concatenate all segments into one batch for one-time inference,
    greatly reducing number of GPU calls.
    Also bind sub-pipelines (sv / vad / change_locator) to specified device.

    Args:
        pipeline_instance: CAM++ diarization pipeline instance
        modelscope_device: Device name
        max_batch_size: Maximum batch size, prevent OOM
    """
    if getattr(pipeline_instance, "_batched_sv_enabled", False):
        return pipeline_instance

    from modelscope.utils.constant import Tasks

    config = getattr(pipeline_instance, "config", None)
    if not isinstance(config, Mapping):
        logger.warning("CAM++ pipeline lacks readable config, skipping batched SV optimization")
        return pipeline_instance

    sv_model = config.get("speaker_model")
    vad_model = config.get("vad_model")
    change_locator = config.get("change_locator")

    if isinstance(sv_model, str) and sv_model:
        pipeline_instance.sv_pipeline = _create_modelscope_pipeline(
            task=Tasks.speaker_verification,
            model=sv_model,
            modelscope_device=modelscope_device,
        )

    if isinstance(vad_model, str) and vad_model:
        pipeline_instance.vad_pipeline = _create_modelscope_pipeline(
            task=Tasks.voice_activity_detection,
            model=vad_model,
            modelscope_device=modelscope_device,
            model_revision="v2.0.2",
        )

    if isinstance(change_locator, str) and change_locator:
        pipeline_instance.change_locator_pipeline = _create_modelscope_pipeline(
            task=Tasks.speaker_diarization,
            model=change_locator,
            modelscope_device=modelscope_device,
        )

    def batched_forward(self: Any, segments: Sequence[Sequence[Any]]) -> np.ndarray:
        """Batch extract speaker embeddings, replace segment-by-segment serial inference"""
        sv_model_instance = getattr(getattr(self, "sv_pipeline", None), "model", None)
        emb_size = int(getattr(sv_model_instance, "emb_size", 192))

        if not segments:
            return np.empty((0, emb_size), dtype=np.float32)

        if sv_model_instance is None:
            raise RuntimeError("CAM++ sv_pipeline.model not initialized")

        all_embeddings: list[np.ndarray] = []
        total_segments = len(segments)
        start_idx = 0

        while start_idx < total_segments:
            end_idx = min(start_idx + max_batch_size, total_segments)
            batch_segments = segments[start_idx:end_idx]

            batch_items: list[np.ndarray] = []
            for segment in batch_segments:
                if len(segment) < 3:
                    continue
                batch_items.append(np.asarray(segment[2], dtype=np.float32))

            if not batch_items:
                start_idx = end_idx
                continue

            batch = np.stack(batch_items, axis=0)

            with torch.no_grad():
                embeddings = sv_model_instance(
                    cast(Any, torch).as_tensor(batch).to(modelscope_device)
                )

            if isinstance(embeddings, torch.Tensor):
                all_embeddings.append(embeddings.detach().cpu().numpy())
            else:
                all_embeddings.append(np.asarray(embeddings, dtype=np.float32))

            start_idx = end_idx

        if not all_embeddings:
            return np.empty((0, emb_size), dtype=np.float32)

        return (
            np.concatenate(all_embeddings, axis=0)
            if len(all_embeddings) > 1
            else all_embeddings[0]
        )

    import types

    pipeline_instance.forward = types.MethodType(batched_forward, pipeline_instance)
    pipeline_instance._batched_sv_enabled = True

    logger.info(
        "CAM++ speaker diarization enabled batched SV: device={}, sv_device={}, vad_device={}",
        modelscope_device,
        getattr(getattr(pipeline_instance, "sv_pipeline", None), "device_name", "unknown"),
        getattr(getattr(pipeline_instance, "vad_pipeline", None), "device_name", "unknown"),
    )
    return pipeline_instance


def get_global_diarization_pipeline() -> Any:
    """Get global speaker diarization pipeline (lazy loading singleton)"""
    global _global_diarization_pipeline

    with _diarization_pipeline_lock:
        if _global_diarization_pipeline is None:
            try:
                from modelscope.utils.constant import Tasks
                from ..infrastructure.model_utils import resolve_model_path

                model_id = 'iic/speech_campplus_speaker-diarization_common'
                model_path = resolve_model_path(model_id)
                modelscope_device = _resolve_modelscope_device()

                logger.info(
                    "Loading CAM++ speaker diarization model: {}, device={}",
                    model_path,
                    modelscope_device,
                )
                _global_diarization_pipeline = _create_modelscope_pipeline(
                    task=Tasks.speaker_diarization,
                    model=model_path,
                    modelscope_device=modelscope_device,
                )
                _global_diarization_pipeline = _enable_batched_sv(
                    _global_diarization_pipeline, modelscope_device
                )
                logger.info("CAM++ model loaded successfully (batched SV enabled)")
            except Exception as e:
                logger.error(f"CAM++ model loading failed: {e}")
                raise DefaultServerErrorException(f"Speaker diarization model loading failed: {str(e)}")

    return _global_diarization_pipeline


class SpeakerDiarizer:
    """CAM++ based Speaker Diarizer"""

    DEFAULT_MIN_SEGMENT_SEC = 1.0
    DEFAULT_SAMPLE_RATE = 16000

    def __init__(
        self,
        min_segment_sec: float = DEFAULT_MIN_SEGMENT_SEC,
    ):
        self.min_segment_sec = min_segment_sec
        self.min_segment_ms = int(min_segment_sec * 1000)

    def diarize(
        self, audio_path: str
    ) -> List[SpeakerSegment]:
        """Execute speaker diarization

        Args:
            audio_path: Audio file path

        Returns:
            Raw segment list (unmerged)
        """
        try:
            pipeline = get_global_diarization_pipeline()

            logger.info(f"Starting speaker diarization: {audio_path}")
            with _diarization_inference_semaphore:
                result = pipeline(audio_path)

            # Parse result: {'text': [[start, end, speaker_id], ...]}
            # pipeline return type uncertain, need to safely get 'text' field
            if isinstance(result, dict):
                raw_output = result.get('text', [])
            else:
                raw_output = getattr(result, 'text', []) or []

            segments = []
            for seg in raw_output:
                if isinstance(seg, list) and len(seg) == 3:
                    try:
                        start_ms = int(float(seg[0]) * 1000)
                        end_ms = int(float(seg[1]) * 1000)
                        speaker_id = f"Speaker{int(seg[2]) + 1}"
                        segments.append(SpeakerSegment(
                            start_ms=start_ms,
                            end_ms=end_ms,
                            speaker_id=speaker_id,
                        ))
                    except (ValueError, TypeError) as e:
                        logger.warning(f"Skip malformed segment: {seg}, error: {e}")

            logger.info(f"Speaker diarization complete, raw segment count: {len(segments)}")
            # Diagnostic log: print first 20 raw segments
            for i, seg in enumerate(segments[:20]):
                logger.debug(
                    f"[CAM++ Raw] #{i}: {seg.start_sec:.2f}-{seg.end_sec:.2f}s "
                    f"({seg.duration_sec:.2f}s) {seg.speaker_id}"
                )
            return segments

        except Exception as e:
            error_msg = str(e).lower()

            # Audio too short, return default single speaker segment
            if "too short" in error_msg:
                logger.warning(f"Audio duration too short, CAM++ cannot process, return single speaker segment: {e}")

                # Get audio duration
                try:
                    audio_duration_ms = int(librosa.get_duration(path=audio_path) * 1000)
                except Exception:
                    # Use default value if unable to get duration
                    audio_duration_ms = 5000

                return [
                    SpeakerSegment(
                        start_ms=0,
                        end_ms=audio_duration_ms,
                        speaker_id="Speaker1",
                    )
                ]

            # Other exceptions re-raise normally
            logger.error(f"Speaker diarization failed: {e}")
            raise DefaultServerErrorException(f"Speaker diarization failed: {str(e)}")

    def merge_consecutive_segments(
        self, segments: List[SpeakerSegment]
    ) -> List[SpeakerSegment]:
        """Merge consecutive segments of same speaker"""
        if not segments:
            return []

        # Sort by start time
        sorted_segments = sorted(segments, key=lambda x: x.start_ms)

        merged = []
        current = SpeakerSegment(
            start_ms=sorted_segments[0].start_ms,
            end_ms=sorted_segments[0].end_ms,
            speaker_id=sorted_segments[0].speaker_id,
        )

        for seg in sorted_segments[1:]:
            if seg.speaker_id == current.speaker_id:
                # Same speaker, extend end time
                current.end_ms = max(current.end_ms, seg.end_ms)
            else:
                # Different speaker, save current segment, start new segment
                logger.debug(
                    f"[Merge interrupt] Speaker switch: {current.speaker_id} → {seg.speaker_id} "
                    f"at {seg.start_sec:.2f}s, save segment {current.start_sec:.2f}-{current.end_sec:.2f}s"
                )
                merged.append(current)
                current = SpeakerSegment(
                    start_ms=seg.start_ms,
                    end_ms=seg.end_ms,
                    speaker_id=seg.speaker_id,
                )

        # Save last segment
        merged.append(current)

        logger.info(f"Merge consecutive same-speaker segments: {len(segments)} → {len(merged)}")
        # Diagnostic log: print first 20 merged segments
        for i, seg in enumerate(merged[:20]):
            logger.debug(
                f"[After merge] #{i}: {seg.start_sec:.2f}-{seg.end_sec:.2f}s "
                f"({seg.duration_sec:.2f}s) {seg.speaker_id}"
            )
        return merged

    def merge_short_segments(
        self, segments: List[SpeakerSegment]
    ) -> List[SpeakerSegment]:
        """Intelligently merge short segments

        Strategy:
        1. Layer 1: <10s segments merge backward (avoid isolated short segments)
        2. Layer 2: 60s cumulative merge (merge continuous segments)
        """
        if not segments:
            return []

        # Sort by start time
        sorted_segments = sorted(segments, key=lambda x: x.start_ms)

        # Layer 1: <10s cumulative backward merge (loop calculate until >=10s or exceed 60s)
        merged = []
        i = 0
        while i < len(sorted_segments):
            seg = sorted_segments[i]

            # If >=10s, add directly
            if seg.duration_sec >= 10.0:
                merged.append(seg)
                i += 1
                continue

            # <10s, start cumulative merge
            current_start_ms = seg.start_ms
            current_end_ms = seg.end_ms
            current_duration_sec = seg.duration_sec
            j = i + 1

            # Cumulative merge, as long as <10s and same speaker and not exceed 60s
            while j < len(sorted_segments) and current_duration_sec < 10.0:
                next_seg = sorted_segments[j]
                if next_seg.speaker_id != seg.speaker_id:
                    break
                new_duration = (next_seg.end_ms - current_start_ms) / 1000.0
                if new_duration > 60.0:  # Cannot exceed 60s upper limit
                    break
                current_end_ms = next_seg.end_ms
                current_duration_sec = new_duration
                j += 1

            # Create merged segment
            merged_seg = SpeakerSegment(
                start_ms=current_start_ms,
                end_ms=current_end_ms,
                speaker_id=seg.speaker_id,
            )
            merged.append(merged_seg)

            if j > i + 1:
                logger.debug(
                    f"[Layer 1] {seg.speaker_id}: "
                    f"Cumulative merged {j - i} segments, result {merged_seg.duration_sec:.1f}s"
                )
            i = j

        # Layer 2: 60s cumulative merge
        final_merged = []
        i = 0
        while i < len(merged):
            seg = merged[i]
            current_start_ms = seg.start_ms
            current_end_ms = seg.end_ms
            j = i + 1

            # Cumulative merge, as long as <= 60s and same speaker
            while j < len(merged):
                next_seg = merged[j]
                if next_seg.speaker_id != seg.speaker_id:
                    break
                new_duration = (next_seg.end_ms - current_start_ms) / 1000.0
                if new_duration > 60.0:
                    break
                current_end_ms = next_seg.end_ms
                j += 1

            merged_seg = SpeakerSegment(
                start_ms=current_start_ms,
                end_ms=current_end_ms,
                speaker_id=seg.speaker_id,
            )
            final_merged.append(merged_seg)

            if j > i + 1:
                logger.debug(
                    f"[Layer 2] {seg.speaker_id}: "
                    f"Merged {j - i} segments"
                )
            i = j

        return final_merged

    def split_audio_by_speakers(
        self,
        audio_path: str,
        output_dir: Optional[str] = None,
    ) -> List[SpeakerSegment]:
        """Complete speaker diarization process

        Process:
        1. Execute CAM++ speaker diarization
        2. Intelligently merge short segments (two-layer merge strategy)
           - Layer 1: <10s segment cumulative merge
           - Layer 2: 60s cumulative merge
        3. Extract audio data, save temporary files

        Args:
            audio_path: Audio file path
            output_dir: Output directory

        Returns:
            SpeakerSegment list
        """
        try:
            # 1. Execute speaker diarization
            raw_segments = self.diarize(audio_path)

            if not raw_segments:
                logger.warning("Speaker diarization detected no segments")
                return []

            # 2. Intelligently merge short segments (first <10s same-speaker segment merges backward)
            final_segments = self.merge_short_segments(raw_segments)
            logger.info(f"Intelligent merge complete: {len(raw_segments)} → {len(final_segments)} segments")

            # 4. Load audio and extract segments
            logger.info("Loading audio and extracting segments...")
            audio_data, sr = librosa.load(audio_path, sr=self.DEFAULT_SAMPLE_RATE)

            output_dir = output_dir or settings.TEMP_DIR
            os.makedirs(output_dir, exist_ok=True)

            for idx, seg in enumerate(final_segments):
                start_sample = int(seg.start_ms / 1000 * sr)
                end_sample = int(seg.end_ms / 1000 * sr)

                seg.audio_data = audio_data[start_sample:end_sample]

                # Save temporary file
                temp_file = tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".wav",
                    dir=output_dir,
                    prefix=f"{seg.speaker_id}_{idx:03d}_",
                )
                temp_path = temp_file.name
                temp_file.close()

                sf.write(temp_path, seg.audio_data, sr)
                seg.temp_file = temp_path

            # Statistics
            unique_speakers = sorted(set(seg.speaker_id for seg in final_segments))
            logger.info(
                f"Audio segmentation complete: {len(final_segments)} segments, "
                f"{len(unique_speakers)} speakers"
            )
            for spk in unique_speakers:
                spk_segs = [s for s in final_segments if s.speaker_id == spk]
                total_time = sum(s.duration_sec for s in spk_segs)
                logger.info(f"  {spk}: {len(spk_segs)} segments, {total_time:.2f}s")

            return final_segments

        except Exception as e:
            logger.error(f"Speaker diarization process failed: {e}")
            raise DefaultServerErrorException(f"Speaker diarization failed: {str(e)}")

    @staticmethod
    def cleanup_segments(segments: List[SpeakerSegment]) -> None:
        """Clean up temporary files"""
        for seg in segments:
            if seg.temp_file and os.path.exists(seg.temp_file):
                try:
                    os.remove(seg.temp_file)
                except Exception as e:
                    logger.warning(f"Failed to clean up temporary file: {seg.temp_file}, {e}")
