# -*- coding: utf-8 -*-
"""
Common data models
Defines common enumerations, base models, etc.
"""

from pydantic import BaseModel, Field
from enum import Enum


class AudioFormat(str, Enum):
    """Supported audio formats"""

    PCM = "pcm"
    WAV = "wav"
    OPUS = "opus"
    SPEEX = "speex"
    AMR = "amr"
    MP3 = "mp3"
    AAC = "aac"
    M4A = "m4a"
    FLAC = "flac"
    OGG = "ogg"

    @classmethod
    def get_enums(cls):
        return [e.value for e in cls]


class SampleRate(int, Enum):
    """Supported sample rates"""

    RATE_8000 = 8000
    RATE_16000 = 16000
    RATE_22050 = 22050
    RATE_24000 = 24000

    @classmethod
    def get_enums(cls):
        return [e.value for e in cls]


class BaseResponse(BaseModel):
    """Base response model"""

    task_id: str = Field(..., description="Task ID")
    status: int = Field(..., description="Status code")
    message: str = Field(..., description="Response message")


class HealthCheckResponse(BaseModel):
    """Health check response model"""

    status: str = Field(description="Service status", examples=["healthy"])
    version: str = Field(description="Service version", examples=["1.0.0"])
    message: str = Field(
        description="Status message", examples=["Service is running normally"]
    )


class ErrorResponse(BaseResponse):
    """Error response model"""

    result: str = Field("", description="Result content")
