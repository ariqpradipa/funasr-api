# -*- coding: utf-8 -*-
"""
ASR Data Models

Defines request and response models for speech recognition.
"""

from typing import Optional, List, Union
from pydantic import BaseModel, Field

from .common import (
    SampleRate,
    BaseResponse,
    HealthCheckResponse,
    ErrorResponse,
)


# ============= Request Models =============


class ASRQueryParams(BaseModel):
    """ASR query parameters model."""

    # 1. Compatibility parameter
    model_id: Optional[str] = Field(
        default=None,
        description="Compatibility parameter; ignored. The offline path uses the currently enabled Qwen3-ASR model.",
        max_length=64,
    )

    # 2. Input source
    audio_address: Optional[str] = Field(
        default=None,
        description="Audio file download URL (HTTP/HTTPS). Format is auto-detected.",
        max_length=512,
    )

    # 3. Audio properties
    sample_rate: Optional[SampleRate] = Field(
        default=SampleRate.RATE_16000,
        description=f"Audio sample rate (Hz). Supported: {', '.join(map(str, SampleRate.get_enums()))}",
    )

    # 4. Feature toggles
    enable_speaker_diarization: Optional[bool] = Field(
        default=True,
        description="Enable speaker diarization. When enabled, the response includes speaker_id.",
    )

    word_timestamps: Optional[bool] = Field(
        default=False,
        description="Return word-level timestamps (default: off). Qwen CUDA vLLM / CPU Rust auto-invokes the forced aligner when enabled.",
    )

    # 5. Enhancement options
    vocabulary_id: Optional[str] = Field(
        default=None,
        description="Hotwords string. Format: word1 weight1 word2 weight2 (e.g. 'Alibaba 20 Tencent 15')",
        max_length=512,
    )


# ============= Response Models =============


class WordToken(BaseModel):
    """Word-level timestamp information."""

    text: str = Field(
        ...,
        description="Word text",
    )
    start_time: float = Field(
        ...,
        description="Start time (seconds)",
    )
    end_time: float = Field(
        ...,
        description="End time (seconds)",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "text": "To",
                "start_time": 0.0,
                "end_time": 0.15,
            }
        }
    }


class ASRSegment(BaseModel):
    """ASR recognition segment result."""

    text: str = Field(
        ...,
        description="Recognized text for this segment",
    )
    start_time: float = Field(
        ...,
        description="Segment start time (seconds)",
    )
    end_time: float = Field(
        ...,
        description="Segment end time (seconds)",
    )
    speaker_id: Optional[str] = Field(
        default=None,
        description="Speaker ID (e.g. Speaker1). Returned only when speaker diarization is enabled.",
    )
    word_tokens: Optional[List[WordToken]] = Field(
        default=None,
        description="Word-level timestamps. Returned only when word_timestamps is enabled and the model supports it.",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "text": "Today",
                "start_time": 0.0,
                "end_time": 2.5,
                "speaker_id": "Speaker1",
                "word_tokens": [
                    {"text": "To", "start_time": 0.0, "end_time": 0.15},
                    {"text": "day", "start_time": 0.15, "end_time": 0.35},
                ],
            }
        }
    }


class ASRSuccessResponse(BaseResponse):
    """ASR success response model."""

    result: str = Field(
        ...,
        description="Full recognition result text",
        max_length=100000,
    )

    segments: Optional[List[ASRSegment]] = Field(
        default=None,
        description="Segmented recognition results with timestamps. Returned for long-audio segmentation only.",
    )

    duration: Optional[float] = Field(
        default=None,
        description="Total audio duration (seconds)",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "task_id": "cf7b0c5339244ee29cd4e43fb97f1234",
                "result": "The weather is nice today. It might rain tomorrow.",
                "segments": [
                    {"text": "The weather is nice today.", "start_time": 0.0, "end_time": 2.5, "speaker_id": "Speaker1"},
                    {"text": "It might rain tomorrow.", "start_time": 3.2, "end_time": 5.8, "speaker_id": "Speaker2"},
                ],
                "duration": 5.8,
                "status": 200,
                "message": "SUCCESS",
            }
        }
    }


class ASRErrorResponse(ErrorResponse):
    """ASR error response model."""

    result: str = Field(default="", description="Recognition result (empty on error)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "task_id": "8bae3613dfc54ebfa811a17d8a7a1234",
                "result": "",
                "status": 40000001,
                "message": "Gateway:ACCESS_DENIED:The token 'invalid_token' is invalid!",
            }
        }
    }


class ASRHealthCheckResponse(HealthCheckResponse):
    """ASR health check response model."""

    model_config = {
        "protected_namespaces": (),
        "json_schema_extra": {
            "example": {
                "status": "healthy",
                "model_loaded": True,
                "device": "cuda:0",
                "version": "1.0.0",
                "message": "ASR service is running normally",
                "loaded_models": ["qwen3-asr-1.7b"],
                "memory_usage": {
                    "gpu_memory_used": "2.1GB",
                    "gpu_memory_total": "8.0GB",
                },
            },
        },
    }

    model_loaded: bool = Field(..., description="Whether the model is loaded")
    device: str = Field(..., description="Inference device")
    loaded_models: Optional[List[str]] = Field(default=[], description="List of loaded models")
    memory_usage: Optional[dict] = Field(default=None, description="Memory usage details")


# ============= Model-Related =============


class ASRDeclaredEntryInfo(BaseModel):
    """Declared ASR entry info, representing an offline model or realtime capability."""

    id: str = Field(..., description="Model ID")
    kind: str = Field(..., description="Entry type: model or capability")
    name: str = Field(..., description="Model name")
    engine: str = Field(..., description="Engine type")
    description: str = Field(..., description="Model description")
    languages: List[str] = Field(..., description="Supported language list")
    default: bool = Field(default=False, description="Whether this is the default model")
    supports_realtime: bool = Field(default=False, description="Whether realtime recognition is supported")
    offline_model: Optional[dict] = Field(default=None, description="Offline model info")
    realtime_model: Optional[dict] = Field(default=None, description="Realtime model info")

    model_config = {
        "json_schema_extra": {
            "example": {
                "id": "qwen3-asr-1.7b",
                "kind": "model",
                "name": "Qwen3-ASR-1.7B",
                "engine": "qwen3",
                "description": "Multilingual offline speech recognition model",
                "languages": ["zh", "en"],
                "default": True,
                "supports_realtime": True,
                "offline_model": {
                    "path": "Qwen/Qwen3-ASR-1.7B",
                    "exists": True,
                },
                "realtime_model": None,
            }
        }
    }


class ASRRuntimeInfo(BaseModel):
    """Runtime model loading status."""

    loaded_model_ids: List[str] = Field(default_factory=list, description="List of currently loaded model IDs")
    loaded_count: int = Field(..., description="Number of loaded models")
    default_offline_model_id: Optional[str] = Field(default=None, description="Current default offline model ID")

    model_config = {
        "json_schema_extra": {
            "example": {
                "loaded_model_ids": ["qwen3-asr-1.7b"],
                "loaded_count": 1,
                "default_offline_model_id": "qwen3-asr-1.7b",
            }
        }
    }


class ASRModelsResponse(BaseModel):
    """ASR model list response, separating declared entries from runtime status."""

    declared_entries: List[ASRDeclaredEntryInfo] = Field(..., description="List of declared models and capabilities")
    declared_count: int = Field(..., description="Total number of declared entries")
    runtime: ASRRuntimeInfo = Field(..., description="Runtime loading status")

    model_config = {
        "json_schema_extra": {
            "example": {
                "declared_entries": [
                    {
                        "id": "qwen3-asr-1.7b",
                        "kind": "model",
                        "name": "Qwen3-ASR-1.7B",
                        "engine": "qwen3",
                        "description": "Multilingual offline speech recognition model",
                        "languages": ["zh", "en"],
                        "default": True,
                        "supports_realtime": True,
                        "offline_model": {
                            "path": "Qwen/Qwen3-ASR-1.7B",
                            "exists": True,
                        },
                        "realtime_model": None,
                    },
                    {
                        "id": "paraformer-large",
                        "kind": "capability",
                        "name": "Paraformer Large",
                        "engine": "funasr",
                        "description": "Chinese WebSocket realtime recognition capability",
                        "languages": ["zh"],
                        "default": False,
                        "supports_realtime": True,
                        "offline_model": None,
                        "realtime_model": {
                            "path": "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online",
                            "exists": True,
                        },
                    }
                ],
                "declared_count": 3,
                "runtime": {
                    "loaded_model_ids": ["qwen3-asr-1.7b"],
                    "loaded_count": 1,
                    "default_offline_model_id": "qwen3-asr-1.7b",
                },
            }
        }
    }


# ============= Union Response Types =============

ASRResponse = Union[ASRSuccessResponse, ASRErrorResponse]
