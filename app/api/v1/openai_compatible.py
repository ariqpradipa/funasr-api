# -*- coding: utf-8 -*-
"""
OpenAI Compatible API
Implements OpenAI Audio API specification, compatible with OpenAI SDK and third-party clients
"""

import asyncio
import json
import time
import logging
from typing import Optional, List
from enum import Enum

from fastapi import APIRouter, File, Form, UploadFile, Request, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from ...core.config import settings
from ...core.security import validate_openai_token
from ...core.exceptions import (
    InvalidParameterException,
    create_error_response,
)
from ...services.asr.runtime import OfflineASRRequest, get_runtime_router
from ...services.asr.model_selection import (
    get_default_offline_model_id,
    get_offline_model_ids,
)
from ...services.audio import get_audio_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["OpenAI Compatible"])
HEARTBEAT_INTERVAL_SECONDS = 15.0


# ============= Enum Types =============

class ResponseFormat(str, Enum):
    JSON = "json"
    TEXT = "text"
    SRT = "srt"
    VERBOSE_JSON = "verbose_json"
    VTT = "vtt"


# ============= Response Models =============

class TranscriptionSegment(BaseModel):
    """Transcription segment"""
    id: int
    seek: int = 0
    start: float
    end: float
    text: str
    tokens: List[int] = Field(default_factory=list)
    temperature: float = 0.0
    avg_logprob: float = 0.0
    compression_ratio: float = 0.0
    no_speech_prob: float = 0.0
    speaker: Optional[str] = Field(default=None, description="Speaker ID")


class TranscriptionWord(BaseModel):
    """Transcription word-level information"""
    word: str
    start: float
    end: float


class TranscriptionResponse(BaseModel):
    """Simple transcription response (json format)"""
    text: str


class VerboseTranscriptionResponse(BaseModel):
    """Detailed transcription response (verbose_json format)"""
    task: str = "transcribe"
    language: str
    duration: float
    text: str
    segments: List[TranscriptionSegment] = Field(default_factory=list)
    words: Optional[List[TranscriptionWord]] = None


class ModelObject(BaseModel):
    """Model object"""
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "funasr-api"


class ModelsResponse(BaseModel):
    """Model list response"""
    object: str = "list"
    data: List[ModelObject]


# ============= Helper Functions =============

def format_timestamp_srt(seconds: float) -> str:
    """Format timestamp to SRT format (HH:MM:SS,mmm)"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_timestamp_vtt(seconds: float) -> str:
    """Format timestamp to VTT format (HH:MM:SS.mmm)"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def generate_srt(segments: List[TranscriptionSegment]) -> str:
    """Generate SRT subtitle format"""
    lines = []
    for i, seg in enumerate(segments, 1):
        start = format_timestamp_srt(seg.start)
        end = format_timestamp_srt(seg.end)
        lines.append(f"{i}")
        lines.append(f"{start} --> {end}")
        text = seg.text.strip()
        if seg.speaker:
            text = f"[{seg.speaker}] {text}"
        lines.append(text)
        lines.append("")
    return "\n".join(lines)


def generate_vtt(segments: List[TranscriptionSegment]) -> str:
    """Generate WebVTT subtitle format"""
    lines = ["WEBVTT", ""]
    for seg in segments:
        start = format_timestamp_vtt(seg.start)
        end = format_timestamp_vtt(seg.end)
        lines.append(f"{start} --> {end}")
        text = seg.text.strip()
        if seg.speaker:
            text = f"[{seg.speaker}] {text}"
        lines.append(text)
        lines.append("")
    return "\n".join(lines)


def detect_language(text: str, language: Optional[str]) -> str:
    """Detect recognition language."""
    if language:
        return language

    import re

    if re.search(r"[\u4e00-\u9fff]", text):
        return "zh"
    return "en"


def build_transcription_payload(
    *,
    response_format: ResponseFormat,
    asr_result,
    audio_duration: float,
    language: Optional[str],
) -> tuple[object, int, int]:
    """Build OpenAI transcription response payload, return segments / words count."""
    segments: List[TranscriptionSegment] = []
    words: List[TranscriptionWord] = []

    for i, seg in enumerate(asr_result.segments):
        segments.append(
            TranscriptionSegment(
                id=i,
                seek=int(seg.start_time * 100),
                start=seg.start_time,
                end=seg.end_time,
                text=seg.text,
                speaker=seg.speaker_id,
            )
        )
        if seg.word_tokens:
            for wt in seg.word_tokens:
                words.append(
                    TranscriptionWord(
                        word=wt.text,
                        start=round(seg.start_time + wt.start_time, 3),
                        end=round(seg.start_time + wt.end_time, 3),
                    )
                )

    detected_language = detect_language(asr_result.text, language)

    if response_format == ResponseFormat.VERBOSE_JSON:
        payload = VerboseTranscriptionResponse(
            task="transcribe",
            language=detected_language,
            duration=audio_duration,
            text=asr_result.text,
            segments=segments,
            words=words if words else None,
        ).model_dump()
    elif response_format == ResponseFormat.JSON:
        payload = {"text": asr_result.text}
    elif response_format == ResponseFormat.TEXT:
        payload = asr_result.text
    elif response_format == ResponseFormat.SRT:
        if not segments:
            segments = [
                TranscriptionSegment(
                    id=0,
                    start=0,
                    end=audio_duration,
                    text=asr_result.text,
                )
            ]
        payload = generate_srt(segments)
    elif response_format == ResponseFormat.VTT:
        if not segments:
            segments = [
                TranscriptionSegment(
                    id=0,
                    start=0,
                    end=audio_duration,
                    text=asr_result.text,
                )
            ]
        payload = generate_vtt(segments)
    else:
        payload = {"text": asr_result.text}

    return payload, len(segments), len(words)


def create_heartbeat_streaming_response(
    *,
    response_format: ResponseFormat,
    inference_coro,
    audio_duration: float,
    language: Optional[str],
    cleanup_callback,
) -> StreamingResponse:
    """Generate heartbeat streaming response for long-running JSON responses."""

    async def response_stream():
        inference_task = asyncio.create_task(inference_coro)
        heartbeat_count = 0

        try:
            while True:
                done, _pending = await asyncio.wait(
                    {inference_task},
                    timeout=HEARTBEAT_INTERVAL_SECONDS,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if inference_task in done:
                    break

                heartbeat_count += 1
                logger.info(
                    "[OpenAI API] Sending response heartbeat: "
                    f"format={response_format}, heartbeat_count={heartbeat_count}"
                )
                yield b" \n"

            asr_result = await inference_task
            logger.info(f"[OpenAI API] Recognition completed: {len(asr_result.text)} characters")

            payload, segments_count, words_count = build_transcription_payload(
                response_format=response_format,
                asr_result=asr_result,
                audio_duration=audio_duration,
                language=language,
            )
            response_bytes = json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")

            logger.info(
                "[OpenAI API] Preparing JSON response: "
                f"format={response_format}, "
                f"segments={segments_count}, "
                f"words={words_count}, "
                f"payload_bytes={len(response_bytes)}, "
                f"heartbeat_count={heartbeat_count}"
            )
            yield response_bytes
        finally:
            cleanup_callback()

    return StreamingResponse(
        response_stream(),
        media_type="application/json",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ============= API Endpoints =============

def _get_openai_model_description() -> str:
    """Get dynamic model description"""
    available_models = get_offline_model_ids()
    default_model = get_default_offline_model_id()

    model_descriptions = {
        "qwen3-asr-1.7b": "Qwen3-ASR 1.7B, 52 languages, vLLM high performance",
        "qwen3-asr-0.6b": "Qwen3-ASR 0.6B, lightweight version, suitable for low VRAM environments",
        "qwen3-asr": "Automatically route to currently started Qwen3-ASR version",
    }

    # Build table rows
    table_rows = []
    for m in available_models:
        desc = model_descriptions.get(m, "")
        if m == default_model:
            desc += " (default)"
        table_rows.append(f"| `{m}` | {desc} |")

    return f"""Return currently available offline Qwen3-ASR models (OpenAI `/v1/models` compatible).

**Available Offline Models:**

| Model ID | Description |
|----------|-------------|
{chr(10).join(table_rows)}

**Compatibility Notes:**
- OpenAI model IDs like `whisper-1` will automatically map to the default model
- Supports OpenAI SDK and third-party client calls
- Current default model is automatically selected based on VRAM: <32GB uses 0.6b, >=32GB uses 1.7b
"""


@router.get(
    "/models",
    response_model=ModelsResponse,
    summary="List Available Offline Models",
    description=_get_openai_model_description(),
)
async def list_models(request: Request):
    """List available offline models (OpenAI compatible)"""
    result, _ = validate_openai_token(request)
    if not result:
        response_data = create_error_response(
            error_code="AUTHENTICATION_FAILED",
            message="Invalid authentication",
        )
        return JSONResponse(content=response_data, status_code=401)

    try:
        # Use dynamic model list
        model_ids = get_offline_model_ids()

        model_objects = []
        for model_id in model_ids:
            model_objects.append(ModelObject(
                id=model_id,
                owned_by="funasr-api",
            ))

        return ModelsResponse(data=model_objects)
    except Exception as e:
        logger.error(f"Failed to get model list: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def _get_transcription_description() -> str:
    """Get dynamic transcription endpoint description"""
    return f"""Transcribe audio files to text (fully compatible with OpenAI Audio API).

**Supported Audio Formats and Common Video Containers with Audio Tracks:**
`mp3`, `mp4`, `mpeg`, `mpga`, `m4a`, `wav`, `webm`, `flac`, `ogg`, `amr`, `pcm`, `mov`, `mkv`, `avi`

**Audio Input Methods:**
1. **File Upload**: Upload audio/video file via `file` parameter (standard OpenAI method)
2. **URL Download**: Provide audio/video file URL via `audio_address` parameter (HTTP/HTTPS)

If both `file` and `audio_address` are provided, the service will prioritize `file` and ignore `audio_address`.

**File Size Limit:**
- Maximum support {settings.MAX_AUDIO_SIZE // (1024 * 1024)}MB (configurable via `MAX_AUDIO_SIZE` environment variable)
- OpenAI native limit is 25MB

**Speaker Diarization:**
- Enabled by default (`enable_speaker_diarization=true`)
- When enabled, `verbose_json` format segments will include `speaker` field (e.g., "Speaker 1")
- Can be disabled by setting `enable_speaker_diarization=false`

**Output Formats:**
| Format | Content-Type | Description |
|--------|-------------|-------------|
| `json` | application/json | Simple JSON, only contains text field (default) |
| `text` | text/plain | Plain text |
| `verbose_json` | application/json | Detailed JSON with timestamps, segments and speakers |
| `srt` | text/plain | SRT subtitle format |
| `vtt` | text/vtt | WebVTT subtitle format |

**Model Selection:**
- Offline path always uses the currently enabled single Qwen3-ASR model
- Client compatibility field `model` will be ignored if provided
- `/v1/models` can still be used to view currently active server-side models

**Unsupported Parameters:**
`prompt`, `temperature`, `timestamp_granularities` parameters are reserved but not currently effective
"""


@router.post(
    "/audio/transcriptions",
    summary="Audio Transcription",
    description=_get_transcription_description(),
    responses={
        200: {
            "description": "Transcription successful",
            "content": {
                "application/json": {
                    "example": {"text": "Today is a nice day, it might rain tomorrow."}
                },
                "text/plain": {
                    "example": "Today is a nice day, it might rain tomorrow."
                },
            },
        },
        400: {
            "description": "Bad request",
            "content": {
                "application/json": {
                    "example": {
                        "error_code": "INVALID_PARAMETER",
                        "message": f"File too large. Maximum size is {settings.MAX_AUDIO_SIZE // (1024 * 1024)}MB",
                        "task_id": "",
                        "timestamp": "2025-01-31T12:00:00Z",
                        "details": {}
                    }
                }
            },
        },
        401: {
            "description": "Authentication failed",
            "content": {
                "application/json": {
                    "example": {
                        "error_code": "AUTHENTICATION_FAILED",
                        "message": "Invalid API key",
                        "task_id": "",
                        "timestamp": "2025-01-31T12:00:00Z",
                        "details": {}
                    }
                }
            },
        },
    },
)
async def create_transcription(
    request: Request,
    # 1. Audio input (choose one)
    file: Optional[UploadFile] = File(
        default=None,
        description="Audio/video file to transcribe. If audio_address is also provided, content uploaded here will be prioritized"
    ),
    audio_address: Optional[str] = Form(
        default=None,
        description="Audio/video file URL (HTTP/HTTPS). Only used when file is empty; if file is also uploaded, this parameter will be ignored",
        json_schema_extra={"example": "https://media.cdn.vect.one/podcast_demo.mp4"},
    ),
    # 2. Compatibility parameters
    model: Optional[str] = Form(
        default=None,
        description="Compatibility parameter, will be ignored. Offline path always uses the currently enabled single Qwen3-ASR model",
        json_schema_extra={"deprecated": True},
    ),
    # 3. Audio properties
    language: Optional[str] = Form(
        None,
        description="Audio language code (ISO-639-1), e.g., zh/en/ja, auto-detect if not provided",
        examples=["zh", "en", "ja"],
    ),
    # 4. Feature toggles
    enable_speaker_diarization: bool = Form(
        True,
        description="Enable speaker diarization (enabled by default). Response segments will include speaker field when enabled"
    ),
    word_timestamps: bool = Form(
        False,
        description="Return word-level timestamps (disabled by default; Qwen CUDA vLLM / CPU Rust will automatically call forced aligner when enabled)"
    ),
    # 5. Output options
    response_format: ResponseFormat = Form(
        ResponseFormat.VERBOSE_JSON,
        description="Output format",
        examples=["verbose_json", "json", "text", "srt", "vtt"],
    ),
    # 6. Compatibility parameters (not currently supported)
    prompt: Optional[str] = Form(None, description="Prompt text (not currently supported, reserved for compatibility)"),  # noqa: ARG001
    temperature: Optional[float] = Form(0, description="Sampling temperature (not currently supported, reserved for compatibility)"),  # noqa: ARG001
    timestamp_granularities: Optional[List[str]] = Form(  # noqa: ARG001
        None,
        alias="timestamp_granularities[]",
        description="Timestamp granularity (not currently supported, reserved for compatibility)"
    ),
):
    """Audio transcription API (OpenAI Audio API compatible)"""
    # Mark unsupported parameters (reserved for OpenAI API compatibility)
    _ = (prompt, temperature, timestamp_granularities)

    audio_path = None
    normalized_audio_path = None
    response_cleanup_managed = False

    logger.info(f"[OpenAI API] Received transcription request: format={response_format}, "
                f"speaker_diarization={enable_speaker_diarization}, word_level={word_timestamps}, "
                f"audio_address={'yes' if audio_address else 'no'}")
    if model:
        logger.info(f"[OpenAI API] Ignoring client-provided offline model={model}")

    # Validate input: at least one input source must be provided; if both exist, prioritize file
    if not file and not audio_address:
        response_data = create_error_response(
            error_code="INVALID_PARAMETER",
            message="Must provide either file (uploaded file) or audio_address (audio URL)",
        )
        return JSONResponse(content=response_data, status_code=400)

    # Get audio processing service
    audio_service = get_audio_service()

    try:
        result, _ = validate_openai_token(request)
        if not result:
            response_data = create_error_response(
                error_code="AUTHENTICATION_FAILED",
                message="Invalid authentication",
            )
            return JSONResponse(content=response_data, status_code=401)

        # Process audio input: prioritize file, then audio_address
        if file is not None:
            if audio_address:
                logger.info("[OpenAI API] Detected both file and audio_address provided, audio_address ignored")

            logger.info(f"[OpenAI API] Reading audio from uploaded file: {file.filename}")
            audio_data = await file.read()

            normalized_audio_path, audio_duration, audio_path = await audio_service.process_upload_file(
                audio_data=audio_data,
                filename=file.filename if file else None,
                sample_rate=16000,
            )
        else:
            logger.info(f"[OpenAI API] Downloading audio from URL: {audio_address}")
            normalized_audio_path, audio_duration, audio_path = await audio_service.process_from_request(
                request=request,
                audio_address=audio_address,
                task_id=f"openai-{int(time.time() * 1000)}",
                sample_rate=16000,
            )

        resolved_model_id = get_default_offline_model_id()

        runtime_router = get_runtime_router()

        inference_coro = runtime_router.run_offline(
            OfflineASRRequest(
                model_id=resolved_model_id,
                audio_path=normalized_audio_path,
                hotwords="",
                enable_punctuation=True,
                enable_itn=True,
                sample_rate=16000,
                enable_speaker_diarization=enable_speaker_diarization,
                word_timestamps=word_timestamps,
            )
        )

        # Return different formats based on response_format
        if response_format == ResponseFormat.TEXT:
            asr_result = await inference_coro
            logger.info(f"[OpenAI API] Recognition completed: {len(asr_result.text)} characters")
            payload, _, _ = build_transcription_payload(
                response_format=response_format,
                asr_result=asr_result,
                audio_duration=audio_duration,
                language=language,
            )
            return PlainTextResponse(content=payload)

        elif response_format == ResponseFormat.SRT:
            asr_result = await inference_coro
            logger.info(f"[OpenAI API] Recognition completed: {len(asr_result.text)} characters")
            payload, _, _ = build_transcription_payload(
                response_format=response_format,
                asr_result=asr_result,
                audio_duration=audio_duration,
                language=language,
            )
            return PlainTextResponse(content=payload, media_type="text/plain")

        elif response_format == ResponseFormat.VTT:
            asr_result = await inference_coro
            logger.info(f"[OpenAI API] Recognition completed: {len(asr_result.text)} characters")
            payload, _, _ = build_transcription_payload(
                response_format=response_format,
                asr_result=asr_result,
                audio_duration=audio_duration,
                language=language,
            )
            return PlainTextResponse(content=payload, media_type="text/vtt")

        elif response_format in {ResponseFormat.VERBOSE_JSON, ResponseFormat.JSON}:
            response_cleanup_managed = True
            return create_heartbeat_streaming_response(
                response_format=response_format,
                inference_coro=inference_coro,
                audio_duration=audio_duration,
                language=language,
                cleanup_callback=lambda: audio_service.cleanup(
                    audio_path,
                    normalized_audio_path,
                ),
            )

        else:
            asr_result = await inference_coro
            logger.info(f"[OpenAI API] Recognition completed: {len(asr_result.text)} characters")
            payload, _, _ = build_transcription_payload(
                response_format=ResponseFormat.JSON,
                asr_result=asr_result,
                audio_duration=audio_duration,
                language=language,
            )
            return JSONResponse(content=payload)

    except HTTPException as http_exc:
        # Convert HTTPException to standard error format
        logger.error(f"[OpenAI API] HTTP exception: {http_exc.detail}")

        response_data = create_error_response(
            error_code="DEFAULT_CLIENT_ERROR" if http_exc.status_code < 500 else "DEFAULT_SERVER_ERROR",
            message=http_exc.detail,
        )
        return JSONResponse(content=response_data, status_code=http_exc.status_code)
    except Exception as e:
        logger.error(f"[OpenAI API] Transcription failed: {e}")

        # Use standard error format
        response_data = create_error_response(
            error_code="DEFAULT_SERVER_ERROR",
            message=str(e),
        )
        return JSONResponse(content=response_data, status_code=500)

    finally:
        if not response_cleanup_managed:
            audio_service.cleanup(audio_path, normalized_audio_path)
