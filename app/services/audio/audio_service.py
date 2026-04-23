# -*- coding: utf-8 -*-
"""
Audio Processing Service

Encapsulates audio processing logic, providing unified audio download, format
conversion, normalization, and other services. The API layer should process
audio through this service layer rather than calling functions in utils/audio.py
directly.
"""

import logging
import threading
from typing import Optional, Tuple
from fastapi import Request

from ...core.config import settings
from ...core.exceptions import InvalidMessageException
from ...utils.audio import (
    cleanup_temp_file,
    download_audio_from_url,
    save_audio_to_temp_file,
    normalize_audio_for_asr,
    get_audio_duration,
    get_audio_file_suffix,
)
from ...utils.audio_validator import validate_audio_upload

logger = logging.getLogger(__name__)


class AudioProcessingService:
    """Audio Processing Service

    Provides a unified audio processing interface, including:
    1. Downloading audio from URLs
    2. Processing uploaded audio files
    3. Audio format conversion and normalization
    4. Temporary file management
    """

    async def process_from_request(
        self,
        request: Request,
        audio_address: Optional[str] = None,
        task_id: Optional[str] = None,
        sample_rate: Optional[int] = None,
    ) -> Tuple[str, float, str]:
        """Process audio from a request

        Supports two methods:
        1. Request body upload: reads binary audio/video data from the request body
        2. URL download: specifies an audio/video URL via the audio_address parameter

        When both the request body and audio_address are present, the request body
        takes priority and audio_address is ignored.

        Args:
            request: FastAPI request object
            audio_address: Audio file URL (optional)
            task_id: Task ID for logging (optional)
            sample_rate: Target sample rate (optional, defaults to 16000)

        Returns:
            Tuple[str, float, str]: (normalized_audio_path, duration_seconds, original_audio_path)

        Raises:
            InvalidMessageException: Audio data is empty or file too large
            InvalidParameterException: Invalid URL or download failed
        """
        task_id = task_id or "unknown"
        target_sr = sample_rate or 16000
        audio_path = None
        normalized_audio_path = None

        try:
            # Read the request body first; fall back to audio_address if the body is empty.
            # Note: For requests already parsed by FastAPI form/multipart handling,
            # reading the body again may raise "Stream consumed".
            try:
                uploaded_data = await request.body()
            except RuntimeError as exc:
                if "Stream consumed" in str(exc):
                    logger.info(f"[{task_id}] Request body already consumed upstream, skipping request.body() fallback")
                    uploaded_data = b""
                else:
                    raise

            if uploaded_data:
                if audio_address:
                    logger.info(f"[{task_id}] Both uploaded content and audio_address provided; audio_address ignored")

                logger.info(f"[{task_id}] Receiving uploaded audio...")

                if len(uploaded_data) > settings.MAX_AUDIO_SIZE:
                    max_size_mb = settings.MAX_AUDIO_SIZE // 1024 // 1024
                    raise InvalidMessageException(
                        f"Audio file too large, maximum supported size is {max_size_mb}MB", task_id
                    )

                logger.info(
                    f"[{task_id}] Audio received, size: {len(uploaded_data) / 1024 / 1024:.2f}MB"
                )

                file_suffix = get_audio_file_suffix(audio_data=uploaded_data)
                logger.info(f"[{task_id}] Detected file format: {file_suffix}")
                audio_path = save_audio_to_temp_file(uploaded_data, file_suffix)

            elif audio_address:
                # Method 2: Download audio from URL
                logger.info(f"[{task_id}] Downloading audio from URL: {audio_address}")
                audio_data = download_audio_from_url(audio_address)
                logger.info(
                    f"[{task_id}] Audio download complete, size: {len(audio_data) / 1024 / 1024:.2f}MB"
                )

                # Auto-detect file format from URL
                file_suffix = get_audio_file_suffix(audio_address)
                logger.info(f"[{task_id}] Detected file format: {file_suffix}")
                audio_path = save_audio_to_temp_file(audio_data, file_suffix)

            else:
                raise InvalidMessageException("Audio data is empty", task_id)

            logger.info(f"[{task_id}] Temp file saved: {audio_path}")

            # Normalize audio to ASR model format
            logger.info(f"[{task_id}] Starting audio format conversion...")
            normalized_audio_path = normalize_audio_for_asr(audio_path, target_sr)
            logger.info(f"[{task_id}] Audio format conversion complete: {normalized_audio_path}")

            # Get audio duration
            audio_duration = get_audio_duration(normalized_audio_path)
            logger.info(f"[{task_id}] Audio duration: {audio_duration:.1f}s")

            return normalized_audio_path, audio_duration, audio_path

        except Exception:
            # Clean up created temp files
            if audio_path:
                cleanup_temp_file(audio_path)
            if normalized_audio_path and normalized_audio_path != audio_path:
                cleanup_temp_file(normalized_audio_path)
            raise

    async def process_upload_file(
        self,
        audio_data: bytes,
        filename: Optional[str] = None,
        task_id: Optional[str] = None,
        sample_rate: Optional[int] = None,
    ) -> Tuple[str, float, str]:
        """Process an uploaded audio file

        Args:
            audio_data: Audio binary data
            filename: Original filename (for format detection, optional)
            task_id: Task ID for logging (optional)
            sample_rate: Target sample rate (optional, defaults to 16000)

        Returns:
            Tuple[str, float, str]: (normalized_audio_path, duration_seconds, original_audio_path)

        Raises:
            InvalidMessageException: Audio data is empty or file too large
        """
        task_id = task_id or "unknown"
        target_sr = sample_rate or 16000
        audio_path = None
        normalized_audio_path = None

        try:
            if not audio_data:
                raise InvalidMessageException("Audio data is empty", task_id)

            file_size = len(audio_data)
            logger.info(f"[{task_id}] Audio file size: {file_size / 1024 / 1024:.2f}MB")

            # Check file size
            if file_size > settings.MAX_AUDIO_SIZE:
                max_mb = settings.MAX_AUDIO_SIZE // 1024 // 1024
                raise InvalidMessageException(
                    f"Audio file too large, maximum supported size is {max_mb}MB", task_id
                )

            # Security: validate uploaded file content type and magic bytes
            is_valid, message = validate_audio_upload(
                data=audio_data,
                content_type=None,  # Content-Type available in FastAPI UploadFile, but only bytes are received here
                filename=filename,
            )
            if not is_valid:
                raise InvalidMessageException(f"Invalid audio file: {message}", task_id)
            logger.debug(f"[{task_id}] Audio file validation passed: {message}")

            # Detect audio format and save to temp file
            file_suffix = get_audio_file_suffix(
                audio_address=filename, audio_data=audio_data
            )
            audio_path = save_audio_to_temp_file(audio_data, file_suffix)
            logger.info(f"[{task_id}] Temp file: {audio_path}")

            # Normalize audio format
            normalized_audio_path = normalize_audio_for_asr(audio_path, target_sr)

            # Get audio duration
            audio_duration = get_audio_duration(normalized_audio_path)
            logger.info(f"[{task_id}] Audio duration: {audio_duration:.1f}s")

            return normalized_audio_path, audio_duration, audio_path

        except Exception:
            # Clean up created temp files
            if audio_path:
                cleanup_temp_file(audio_path)
            if normalized_audio_path and normalized_audio_path != audio_path:
                cleanup_temp_file(normalized_audio_path)
            raise

    def cleanup(
        self, audio_path: Optional[str], normalized_path: Optional[str] = None
    ) -> None:
        """Clean up temp files

        Args:
            audio_path: Original audio file path
            normalized_path: Normalized audio file path (optional)
        """
        if audio_path:
            cleanup_temp_file(audio_path)
        if normalized_path and normalized_path != audio_path:
            cleanup_temp_file(normalized_path)


# Global service instance (singleton pattern)
_audio_service: Optional[AudioProcessingService] = None
_audio_service_lock = threading.Lock()


def get_audio_service() -> AudioProcessingService:
    """Get the audio processing service instance (thread-safe singleton)

    Returns:
        AudioProcessingService: Audio processing service instance
    """
    global _audio_service
    if _audio_service is None:
        with _audio_service_lock:
            if _audio_service is None:
                _audio_service = AudioProcessingService()
    return _audio_service
