# -*- coding: utf-8 -*-
"""
Unified Audio Processing Utilities
ASR Audio Processing Functions
"""

import os
import tempfile
import requests
import librosa
import soundfile as sf
import torchaudio
import torch
import numpy as np
import subprocess
import logging
from typing import Tuple, Optional, Any, cast
from io import BytesIO

from ..core.config import settings
from ..core.exceptions import (
    InvalidParameterException,
    InvalidMessageException,
    DefaultServerErrorException,
)
from ..models.common import SampleRate, AudioFormat
from .url_validator import is_safe_url

logger = logging.getLogger(__name__)


def validate_audio_format(format_str: Optional[str]) -> bool:
    """Validate whether audio format is supported"""
    if not format_str:
        return True  # Allow if format not specified

    # Convert to lowercase for comparison
    format_lower = format_str.lower()
    supported_formats = [fmt.lower() for fmt in AudioFormat.get_enums()]

    return format_lower in supported_formats


def validate_sample_rate(sample_rate: Optional[int]) -> bool:
    """Validate whether sample rate is supported"""
    if not sample_rate:
        return True  # Allow if sample rate not specified

    return sample_rate in SampleRate.get_enums()


def download_audio_from_url(url: str, max_size: Optional[int] = None) -> bytes:
    """Download audio file from URL

    Args:
        url: Audio file URL
        max_size: Maximum file size limit

    Returns:
        Binary data of audio file

    Raises:
        InvalidParameterException: Invalid URL or download failed
        InvalidMessageException: File too large
    """
    if not url:
        raise InvalidParameterException("URL cannot be empty")

    # SSRF protection: verify URL safety (block internal network/metadata endpoints)
    if not is_safe_url(url):
        raise InvalidParameterException("URL contains unsafe destination address")

    max_file_size = max_size or settings.MAX_AUDIO_SIZE

    try:
        response = requests.get(url, timeout=30, stream=True)
        response.raise_for_status()

        # Check Content-Length header
        content_length = response.headers.get("content-length")
        if content_length and int(content_length) > max_file_size:
            max_size_mb = max_file_size // 1024 // 1024
            raise InvalidMessageException(f"Audio file too large, maximum supported {max_size_mb}MB")

        # Download in chunks and check size
        audio_data = BytesIO()
        downloaded_size = 0

        for chunk in response.iter_content(chunk_size=8192):
            downloaded_size += len(chunk)
            if downloaded_size > max_file_size:
                max_size_mb = max_file_size // 1024 // 1024
                raise InvalidMessageException(f"Audio file too large, maximum supported {max_size_mb}MB")
            audio_data.write(chunk)

        return audio_data.getvalue()

    except requests.RequestException as e:
        raise InvalidParameterException(f"Failed to download audio file: {str(e)}")


def save_audio_to_temp_file(audio_data: bytes, suffix: str = ".wav") -> str:
    """Save audio data to temporary file

    Args:
        audio_data: Audio binary data
        suffix: File suffix

    Returns:
        Temporary file path

    Raises:
        AudioProcessingException: Save failed
    """
    try:
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=suffix, dir=settings.TEMP_DIR
        ) as temp_file:
            temp_file.write(audio_data)
            return temp_file.name
    except Exception as e:
        raise DefaultServerErrorException(f"Failed to save audio file: {str(e)}")


def cleanup_temp_file(file_path: str) -> None:
    """Clean up temporary file

    Args:
        file_path: File path
    """
    try:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)
            # Clean up sidecar timestamp scale file if exists
            tsscale_path = file_path + ".tsscale"
            if os.path.exists(tsscale_path):
                os.remove(tsscale_path)
    except Exception:
        # Silently ignore cleanup errors
        pass


def load_audio_file(audio_path: str, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """Load audio file and convert to specified sample rate

    Args:
        audio_path: Audio file path
        target_sr: Target sample rate

    Returns:
        (audio_data, sample_rate): Audio data and sample rate

    Raises:
        AudioProcessingException: Loading failed
    """
    try:
        # Load audio using librosa
        audio_data, sr = librosa.load(audio_path, sr=target_sr)
        return audio_data, int(sr)
    except Exception as e:
        raise DefaultServerErrorException(f"Failed to load audio file: {str(e)}")


def get_audio_duration(audio_path: str) -> float:
    """Get audio file duration

    Args:
        audio_path: Audio file path

    Returns:
        Audio duration in seconds

    Raises:
        AudioProcessingException: Failed to get duration
    """
    try:
        # Load audio and get duration
        y, sr = librosa.load(audio_path, sr=None)
        duration = librosa.get_duration(y=y, sr=sr)
        return duration
    except Exception as e:
        raise DefaultServerErrorException(f"Failed to get audio duration: {str(e)}")


def get_container_duration(audio_path: str) -> Optional[float]:
    """Get container metadata duration via ffprobe

    For compressed formats like m4a/AAC, container duration may differ from actual decoded samples
    (common in m3u8/ts fragment merged audio). Returns None if failed.
    """
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", audio_path],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            return float(result.stdout.strip())
    except Exception as e:
        logger.debug(f"ffprobe get container duration failed: {e}")
    return None


def get_timestamp_scale(original_audio_path: str, decoded_duration: float) -> float:
    """Calculate timestamp scaling factor

    Compare container metadata duration with decoded actual duration, return scaling factor.
    Used to fix container/decoded duration inconsistency in m4a/AAC formats.

    Args:
        original_audio_path: Original audio file path (before conversion)
        decoded_duration: Actual audio duration after decoding (seconds)

    Returns:
        Scaling factor (container duration / decoded duration), returns 1.0 if no difference
    """
    container_duration = get_container_duration(original_audio_path)
    if container_duration is None or decoded_duration <= 0:
        return 1.0

    scale = container_duration / decoded_duration
    if abs(scale - 1.0) < 0.001:
        # Difference < 0.1%, ignore
        return 1.0

    logger.info(
        f"Detected container/decoded duration mismatch: container={container_duration:.3f}s, "
        f"decoded={decoded_duration:.3f}s, scale={scale:.6f}"
    )
    return scale


def resample_audio_array(
    audio_array: np.ndarray,
    original_sr: int,
    target_sr: int,
) -> np.ndarray:
    """Resample audio array

    Args:
        audio_array: Original audio data
        original_sr: Original sample rate
        target_sr: Target sample rate

    Returns:
        Resampled audio data
    """
    if original_sr == target_sr:
        return audio_array

    try:
        # Ensure 1D array for librosa resampling
        if audio_array.ndim > 1:
            # Take first channel if multi-channel
            if audio_array.shape[0] > audio_array.shape[1]:
                audio_1d = audio_array[0, :]
            else:
                audio_1d = (
                    audio_array[:, 0]
                    if audio_array.shape[1] > 1
                    else audio_array.flatten()
                )
        else:
            audio_1d = audio_array

        # Resample using librosa
        resampled = librosa.resample(audio_1d, orig_sr=original_sr, target_sr=target_sr)

        logger.info(f"Audio resampled: {original_sr}Hz -> {target_sr}Hz")
        return resampled

    except Exception as e:
        logger.warning(f"Audio resampling failed: {str(e)}, using original audio")
        return audio_array


def adjust_audio_volume(audio_array: np.ndarray, volume: int) -> np.ndarray:
    """Adjust audio volume

    Args:
        audio_array: Audio data array
        volume: Volume value, range 0~100, 50 is original volume

    Returns:
        Adjusted audio data
    """
    if int(volume) == 50:
        return audio_array

    if volume < 0 or volume > 100:
        logger.warning(f"Volume value {volume} out of range [0,100], using default 50")
        volume = 50

    # Convert volume value to multiplier (0-100 -> 0-2.0)
    volume_factor = volume / 50.0

    # Apply volume adjustment
    adjusted_audio = audio_array * volume_factor

    # Prevent clipping, normalize if value exceeds range due to high volume
    max_val = np.max(np.abs(adjusted_audio))
    if max_val > 1.0:
        adjusted_audio = adjusted_audio / max_val
        logger.info(f"Normalized after volume adjustment, max value: {max_val:.3f}")

    logger.info(f"Audio volume adjusted: {volume}/100 (multiplier: {volume_factor:.2f})")
    return adjusted_audio


def save_audio_array(
    audio_array: np.ndarray,
    output_path: str,
    sample_rate: int = 22050,
    format: str = "wav",
    original_sr: Optional[int] = None,
    volume: int = 50,
) -> str:
    """Save audio array to file

    Args:
        audio_array: Audio data array
        output_path: Output file path
        sample_rate: Target sample rate
        format: Audio format
        original_sr: Original sample rate (for resampling)
        volume: Volume value, range 0~100, default 50

    Returns:
        Saved file path

    Raises:
        AudioProcessingException: Save failed
    """
    try:
        # Resample if original sample rate specified and differs from target
        if original_sr and original_sr != sample_rate:
            audio_array = resample_audio_array(audio_array, original_sr, sample_rate)

        # Adjust audio volume
        audio_array = adjust_audio_volume(audio_array, volume)

        # Ensure audio data is float32 format
        if audio_array.dtype != np.float32:
            audio_array = audio_array.astype(np.float32)

        # Ensure audio data is in correct range
        if np.max(np.abs(audio_array)) > 1.0:
            audio_array = audio_array / np.max(np.abs(audio_array))

        # Ensure 2D tensor (channels, samples)
        if audio_array.ndim == 1:
            audio_array = audio_array[np.newaxis, :]  # Add channel dimension
        elif audio_array.ndim > 2:
            audio_array = audio_array.squeeze()
            if audio_array.ndim == 1:
                audio_array = audio_array[np.newaxis, :]

        # Choose save method based on format
        if format.lower() == "wav":
            # Save WAV format using torchaudio
            audio_tensor = cast(Any, torch).as_tensor(audio_array)
            torchaudio.save(output_path, audio_tensor, sample_rate)
        else:
            # Save other formats using soundfile
            # Ensure audio data is mono
            if audio_array.shape[0] > 1:
                audio_array = np.mean(audio_array, axis=0)

            sf.write(output_path, audio_array.T, sample_rate, format=format.upper())

        return output_path

    except Exception as e:
        raise DefaultServerErrorException(f"Failed to save audio file: {str(e)}")


def convert_audio_to_wav(
    input_path: str, output_path: Optional[str] = None, target_sr: int = 16000
) -> str:
    """Convert audio file to WAV format

    Args:
        input_path: Input file path
        output_path: Output file path (optional)
        target_sr: Target sample rate, default 16000Hz

    Returns:
        Converted file path

    Raises:
        AudioProcessingException: Conversion failed
    """
    if not output_path:
        output_path = input_path.rsplit(".", 1)[0] + ".wav"

    try:
        # Load and resample using librosa
        audio_data, _ = librosa.load(input_path, sr=target_sr)
        sf.write(output_path, audio_data, target_sr, format="WAV")
        return output_path

    except Exception as e:
        # Try conversion using ffmpeg
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-f", "s16le",
                    "-ar", str(target_sr),
                    "-ac", "1",
                    "-i", input_path,
                    "-acodec", "pcm_s16le",
                    output_path,
                    "-y",
                ],
                check=True,
                capture_output=True,
            )
            return output_path
        except (subprocess.CalledProcessError, FileNotFoundError):
            raise DefaultServerErrorException(f"Audio format conversion failed: {str(e)}")


def normalize_audio_for_asr(audio_path: str, target_sr: int = 16000) -> str:
    """Normalize audio file to format required by ASR model

    After conversion, automatically detects container/decoded duration mismatch (common in m3u8/ts merged m4a/AAC),
    if detected, writes scaling factor to sidecar file ``{normalized_path}.tsscale``,
    downstream ``transcribe_long_audio`` will automatically read and correct timestamps.

    Args:
        audio_path: Input audio file path
        target_sr: Target sample rate, default 16000Hz

    Returns:
        Normalized WAV file path
    """
    try:
        # Check file extension
        file_ext = os.path.splitext(audio_path)[1].lower()

        # If already WAV format and sample rate correct, return directly
        if file_ext == ".wav":
            # Check sample rate
            _, sr = librosa.load(audio_path, sr=None)
            if sr == target_sr:
                return audio_path

        # Convert to standard WAV format
        normalized_path = convert_audio_to_wav(audio_path, target_sr=target_sr)
        logger.debug(f"Audio file normalized: {audio_path} -> {normalized_path}")

        # Detect container/decoded duration mismatch and write sidecar
        if normalized_path != audio_path:
            decoded_duration = get_audio_duration(normalized_path)
            ts_scale = get_timestamp_scale(audio_path, decoded_duration)
            if ts_scale != 1.0:
                tsscale_path = normalized_path + ".tsscale"
                with open(tsscale_path, "w") as f:
                    f.write(str(ts_scale))

        return normalized_path

    except Exception as e:
        raise DefaultServerErrorException(f"Audio normalization failed: {str(e)}")


def generate_temp_audio_path(prefix: str = "audio", suffix: str = ".wav") -> str:
    """Generate temporary audio file path

    Args:
        prefix: File name prefix
        suffix: File suffix

    Returns:
        Temporary file path
    """
    import time

    timestamp = int(time.time())
    filename = f"{prefix}_{timestamp}_{os.getpid()}{suffix}"
    return os.path.join(settings.TEMP_DIR, filename)


def detect_audio_format_from_bytes(data: bytes) -> str:
    """Detect audio format from file header (magic bytes)

    Args:
        data: First few bytes of audio file

    Returns:
        File suffix (with dot)
    """
    if len(data) < 12:
        return ".wav"

    # Check common audio format file headers
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return ".wav"
    elif data[:3] == b"ID3" or (data[0:2] == b"\xff\xfb") or (data[0:2] == b"\xff\xfa"):
        return ".mp3"
    elif data[:4] == b"fLaC":
        return ".flac"
    elif data[:4] == b"OggS":
        return ".ogg"
    elif data[4:8] == b"ftyp":
        # M4A/AAC/MP4/MOV container
        return ".mp4"
    elif data[:4] == b"\x1aE\xdf\xa3":
        # WebM/MKV
        return ".webm"

    # Default to wav, librosa will handle automatically
    return ".wav"


def get_audio_file_suffix(
    audio_address: Optional[str] = None, audio_data: Optional[bytes] = None
) -> str:
    """Automatically identify audio file suffix

    Args:
        audio_address: Audio file URL (optional)
        audio_data: Audio binary data (optional, for file header detection)

    Returns:
        File suffix (with dot)
    """
    if audio_address:
        # Extract extension from URL
        from urllib.parse import urlparse, unquote

        parsed = urlparse(audio_address)
        path = unquote(parsed.path)

        # Get extension
        ext = os.path.splitext(path)[1].lower()
        if ext and ext in [
            ".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".pcm", ".webm",
            ".mp4", ".mpeg", ".mpga", ".mov", ".mkv", ".avi",
        ]:
            return ext

        # Cannot identify extension, default to .wav
        return ".wav"

    elif audio_data:
        # Detect format from file header
        return detect_audio_format_from_bytes(audio_data[:12])

    else:
        # Default to .wav
        return ".wav"
