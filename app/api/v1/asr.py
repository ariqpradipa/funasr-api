# -*- coding: utf-8 -*-
"""
ASR API Routes
"""

from fastapi import (
    APIRouter,
    Request,
    HTTPException,
    Depends
)
from fastapi.responses import JSONResponse
from typing import Annotated, Optional
import time
import logging

from ...core.config import settings
from ...core.exceptions import (
    AuthenticationException,
    InvalidParameterException,
    InvalidMessageException,
    UnsupportedSampleRateException,
    DefaultServerErrorException,
    get_http_status_code,
)
from ...core.security import validate_token
from ...models.common import SampleRate
from ...models.asr import (
    ASRResponse,
    ASRHealthCheckResponse,
    ASRModelsResponse,
    ASRSuccessResponse,
    ASRErrorResponse,
    ASRQueryParams,
)
from ...utils.common import generate_task_id
from ...services.asr.manager import get_model_manager
from ...services.asr.runtime import OfflineASRRequest, get_runtime_router
from ...services.asr.audio_validation import validate_sample_rate
from ...services.asr.model_selection import resolve_offline_model_id
from ...services.audio import get_audio_service

# Configure logging
logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix="/stream/v1", tags=["ASR"])


async def get_asr_params(request: Request) -> ASRQueryParams:
    """Extract and validate ASR parameters from request"""
    # Get from URL query parameters
    query_params = dict(request.query_params)

    # Validate parameters using unified validator
    try:
        # Validate sample rate (convert to integer)
        if "sample_rate" in query_params and query_params["sample_rate"]:
            try:
                sample_rate = int(query_params["sample_rate"])  # type: ignore
                validated_rate = validate_sample_rate(sample_rate)
                query_params["sample_rate"] = str(validated_rate)  # type: ignore
            except ValueError:
                raise InvalidParameterException(
                    f"Sample rate must be an integer, received: {query_params['sample_rate']}"
                )

        # Create ASRQueryParams instance, Pydantic will automatically validate and set defaults
        return ASRQueryParams.model_validate(query_params)
    except InvalidParameterException:
        raise
    except Exception as e:
        raise InvalidParameterException(f"Invalid request parameters: {str(e)}")


@router.post(
    "/asr",
    response_model=ASRResponse,
    responses={
        200: {
            "description": "Recognition successful",
            "model": ASRSuccessResponse,
        },
        400: {
            "description": "Invalid request parameters",
            "model": ASRErrorResponse,
        },
        401: {"description": "Authentication failed", "model": ASRErrorResponse},
        500: {"description": "Internal server error", "model": ASRErrorResponse},
    },
    summary="Speech Recognition (Long Audio Support)",
    description="""
Transcribe audio files to text, compatible with Alibaba Cloud Speech RESTful API.

## Features
- Support for multiple audio formats and common video containers with audio tracks: WAV, MP3, M4A, FLAC, OGG, AAC, AMR, PCM, WEBM, MP4, MOV, MKV, AVI, etc.
- Automatic audio format detection and conversion
- Support for long audio automatic segmented recognition (returns segmented results with timestamps)
- Maximum file size: {settings.MAX_AUDIO_SIZE // (1024 * 1024)}MB (configurable via MAX_AUDIO_SIZE environment variable)

## Audio Input Methods
1. **Request Body Upload**: Send audio/video binary data as request body
2. **URL Download**: Specify audio/video file URL via `audio_address` parameter

If both request body and `audio_address` are provided, the service will prioritize the request body and ignore `audio_address`.

## Notes
- Offline path always uses the currently enabled Qwen3-ASR model; `model_id` is a compatibility-only parameter and will be ignored if provided
- `vocabulary_id` parameter is used for hotwords, format: `hotword1 weight1 hotword2 weight2` (e.g., `Alibaba 20 Tencent 15`)
- Audio is automatically converted to 16kHz sample rate for recognition
""",
    openapi_extra={
        "parameters": [
            # 1. Compatibility parameters
            {
                "name": "model_id",
                "in": "query",
                "required": False,
                "schema": {
                    "type": "string",
                    "maxLength": 64,
                    "example": "qwen3-asr-0.6b",
                },
                "description": "Compatibility parameter, will be ignored. Offline path always uses the currently enabled single Qwen3-ASR model",
                "deprecated": True,
            },
            # 2. Input source
            {
                "name": "audio_address",
                "in": "query",
                "required": False,
                "schema": {
                    "type": "string",
                    "maxLength": 512,
                    "example": "https://media.cdn.vect.one/podcast_demo.mp4",
                },
                "description": "Audio/video file URL (HTTP/HTTPS). Only used when request body is empty; if request body is also uploaded, this parameter will be ignored",
            },
            # 3. Audio properties
            {
                "name": "sample_rate",
                "in": "query",
                "required": False,
                "schema": {
                    "type": "integer",
                    "enum": SampleRate.get_enums(),
                    "default": 16000,
                    "example": 16000,
                },
                "description": "Audio sample rate (Hz), automatically converted to 16kHz during recognition. Supported: 8000, 16000, 22050, 24000",
            },
            # 4. Feature toggles
            {
                "name": "enable_speaker_diarization",
                "in": "query",
                "required": False,
                "schema": {
                    "type": "boolean",
                    "default": True,
                    "example": True,
                },
                "description": "Enable speaker diarization. Response will include speaker_id field when enabled",
            },
            {
                "name": "word_timestamps",
                "in": "query",
                "required": False,
                "schema": {
                    "type": "boolean",
                    "default": False,
                    "example": False,
                },
                "description": "Return word-level timestamps (disabled by default; Qwen CUDA vLLM / CPU Rust will automatically call forced aligner when enabled)",
            },
            # 5. Enhancement options
            {
                "name": "vocabulary_id",
                "in": "query",
                "required": False,
                "schema": {
                    "type": "string",
                    "maxLength": 512,
                    "example": "Alibaba 20 Tencent 15",
                },
                "description": "Hotword string, format: `hotword1 weight1 hotword2 weight2`. Weight range 1-100, recommended 10-30. Can improve recognition accuracy for specific terms",
            },
            # 6. Authentication parameters
            {
                "name": "X-NLS-Token",
                "in": "header",
                "required": False,
                "schema": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 256,
                    "example": "",
                },
                "description": "Access token for authentication. Can be ignored if API_KEY environment variable is not configured",
            },
        ],
        "requestBody": {
            "description": "Audio/video file binary data. Supported formats: WAV, MP3, M4A, FLAC, OGG, AAC, AMR, PCM, WEBM, MP4, MOV, MKV, AVI, etc. If audio_address is also provided, content uploaded here will be prioritized",
            "content": {
                "application/octet-stream": {
                    "schema": {"type": "string", "format": "binary"}
                }
            },
            "required": False,
        },
    },
)
async def asr_transcribe(
    request: Request, params: Annotated[ASRQueryParams, Depends(get_asr_params)]
) -> JSONResponse:
    """Speech recognition API endpoint"""
    task_id = generate_task_id()
    audio_path = None
    normalized_audio_path = None

    # Performance timing
    request_start_time = time.time()

    # Log request start (file upload completed at this point)
    content_length = request.headers.get("content-length", "unknown")
    ignored_model_id = request.query_params.get("model_id")
    logger.info(f"[{task_id}] Received ASR request, content_length={content_length}")
    if ignored_model_id:
        logger.info(f"[{task_id}] Ignoring client-provided offline model_id={ignored_model_id}")

    # Get audio processing service
    audio_service = get_audio_service()

    try:
        # Validate request headers (authentication)
        result, content = validate_token(request, task_id)
        if not result:
            raise AuthenticationException(content, task_id)

        # Use audio service to process audio
        target_sample_rate = int(params.sample_rate) if params.sample_rate else 16000
        normalized_audio_path, _audio_duration, audio_path = await audio_service.process_from_request(
            request=request,
            audio_address=params.audio_address,
            task_id=task_id,
            sample_rate=target_sample_rate,
        )

        # Perform speech recognition
        logger.info(f"[{task_id}] Loading offline ASR model...")
        runtime_router = get_runtime_router()
        resolved_model_id = resolve_offline_model_id(ignored_model_id)
        logger.info(f"[{task_id}] ASR model loaded: {resolved_model_id}")

        # Prepare hotwords (vocabulary_id parameter directly passes hotword string)
        hotwords = params.vocabulary_id or ""

        # Use thread pool to execute model inference, avoiding event loop blocking
        # Use long audio recognition method, automatically handling audio over 60 seconds
        # Enabled by default: punctuation prediction, ITN (number conversion)
        logger.info(f"[{task_id}] Starting transcribe_long_audio (enable_speaker_diarization={params.enable_speaker_diarization})...")

        asr_result = await runtime_router.run_offline(
            OfflineASRRequest(
                model_id=resolved_model_id,
                audio_path=normalized_audio_path,
                hotwords=hotwords,
                enable_punctuation=True,
                enable_itn=True,
                sample_rate=int(params.sample_rate or SampleRate.RATE_16000),
                enable_speaker_diarization=(
                    params.enable_speaker_diarization
                    if params.enable_speaker_diarization is not None
                    else True
                ),
                word_timestamps=(
                    params.word_timestamps
                    if params.word_timestamps is not None
                    else False
                ),
                task_id=task_id,
            )
        )

        logger.info(f"[{task_id}] Recognition completed, {len(asr_result.segments)} segments, total characters: {len(asr_result.text)}")

        # Build segment results (always return segments, short audio also has 1 segment)
        segments_data = []
        for seg in asr_result.segments:
            seg_dict = {
                "text": seg.text,
                "start_time": round(seg.start_time, 2),
                "end_time": round(seg.end_time, 2),
            }
            if seg.speaker_id:
                seg_dict["speaker_id"] = seg.speaker_id
            # Add word-level timestamps (if available)
            if seg.word_tokens:
                seg_dict["word_tokens"] = [
                    {
                        "text": wt.text,
                        "start_time": round(wt.start_time, 3),
                        "end_time": round(wt.end_time, 3),
                    }
                    for wt in seg.word_tokens
                ]
            segments_data.append(seg_dict)

        # Calculate request processing time
        request_duration = time.time() - request_start_time

        # Return successful response (unified data structure)
        response_data = {
            "task_id": task_id,
            "result": asr_result.text,
            "status": 200,
            "message": "SUCCESS",
            "segments": segments_data,
            "duration": round(asr_result.duration, 2),
            "processing_time": round(request_duration, 3),
        }

        return JSONResponse(content=response_data, headers={"task_id": task_id})

    except (
        AuthenticationException,
        InvalidParameterException,
        InvalidMessageException,
        UnsupportedSampleRateException,
        DefaultServerErrorException,
    ) as e:
        e.task_id = task_id
        logger.error(f"[{task_id}] ASR exception: {e.message}")

        # Use standard error format
        response_data = e.to_dict()
        return JSONResponse(
            content=response_data,
            headers={"task_id": task_id},
            status_code=get_http_status_code(e.status_code),
        )

    except Exception as e:
        logger.error(f"[{task_id}] Unknown exception: {str(e)}")

        # Use standard error format
        from ...core.exceptions import create_error_response
        response_data = create_error_response(
            error_code="DEFAULT_SERVER_ERROR",
            message=f"Internal service error: {str(e)}",
            task_id=task_id,
        )
        return JSONResponse(content=response_data, headers={"task_id": task_id})

    finally:
        # Clean up temporary files
        audio_service.cleanup(audio_path, normalized_audio_path)


@router.get(
    "/asr/health",
    response_model=ASRHealthCheckResponse,
    summary="ASR Service Health Check",
    description="""
Check the running status and resource usage of the speech recognition service.

## Response Information
- **status**: Service status (healthy/unhealthy/error)
- **model_loaded**: Whether the default model is loaded
- **device**: Current inference device (cuda:0/cpu)
- **loaded_models**: List of loaded models
- **memory_usage**: GPU memory usage (GPU mode only)
""",
)
async def health_check(request: Request):
    """ASR service health check endpoint"""
    # Authentication
    result, content = validate_token(request)
    if not result:
        raise AuthenticationException(content, "health_check")

    try:
        # Try to get the default model engine
        try:
            runtime_router = get_runtime_router()
            default_model = runtime_router.resolve_model_id(None)
            async with await runtime_router.acquire_engine(default_model) as engine:
                model_loaded = True
                device = engine.device
        except Exception:
            model_loaded = False
            device = "unknown"

        runtime_router = get_runtime_router()
        memory_info = runtime_router.get_memory_usage()
        loaded_models = runtime_router.get_loaded_model_ids()

        return {
            "status": "healthy" if model_loaded else "unhealthy",
            "model_loaded": model_loaded,
            "device": device,
            "version": settings.APP_VERSION,
            "message": (
                "ASR service is running normally"
                if model_loaded
                else "ASR model not loaded"
            ),
            "loaded_models": loaded_models,
            "memory_usage": memory_info.get("gpu_memory"),
        }
    except Exception as e:
        return {
            "status": "error",
            "model_loaded": False,
            "device": "unknown",
            "version": settings.APP_VERSION,
            "message": str(e),
        }

@router.get(
    "/asr/models",
    response_model=ASRModelsResponse,
    summary="Get Declared Entries List",
    description="""
Return system-declared offline models and realtime capability information.

## Entry Description

| ID | Type | Description |
|----|------|-------------|
| qwen3-asr-1.7b | model | Offline/Realtime shared Qwen3-ASR model entry |
| qwen3-asr-0.6b | model | Lightweight Qwen3-ASR model entry |
| paraformer-large | capability | WebSocket realtime capability |

## Response Information
- **declared_entries**: Declared models and capabilities list
- **declared_count**: Total number of declared items
- **runtime**: Runtime load status
""",
)
async def list_models(request: Request):
    """Get declared entries list endpoint"""
    # Authentication
    result, content = validate_token(request)
    if not result:
        raise AuthenticationException(content, "list_models")

    try:

        model_manager = get_model_manager()
        runtime_router = get_runtime_router()
        loaded_model_ids = runtime_router.get_loaded_model_ids()
        entries = model_manager.list_declared_entries()

        return {
            "declared_entries": entries,
            "declared_count": len(entries),
            "runtime": {
                "loaded_model_ids": loaded_model_ids,
                "loaded_count": len(loaded_model_ids),
                "default_offline_model_id": runtime_router.resolve_model_id(None),
            },
        }
    except Exception as e:
        logger.error(f"Error occurred while getting model list: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get model list: {str(e)}")
