# -*- coding: utf-8 -*-
"""
WebSocket ASR data models - Alibaba Cloud protocol
"""

from typing import Optional, Dict, Any, Union, List
from pydantic import BaseModel, Field, field_validator
import uuid


class AliyunASRWSHeader(BaseModel):
    """Alibaba Cloud WebSocket ASR message header"""

    message_id: str = Field(..., description="Message ID, 32-character unique ID")
    task_id: str = Field(..., description="Task ID, 32-character unique ID")
    namespace: str = Field(..., description="Namespace, fixed as SpeechTranscriber")
    name: str = Field(..., description="Message name")
    appkey: Optional[str] = Field(None, description="Application key")
    status: Optional[int] = Field(None, description="Status code")
    status_text: Optional[str] = Field(None, description="Status text")
    status_message: Optional[str] = Field(None, description="Status message")

    @staticmethod
    def generate_message_id() -> str:
        """Generate a 32-character message ID"""
        return str(uuid.uuid4()).replace("-", "")[:32]


class AliyunStartTranscriptionPayload(BaseModel):
    """StartTranscription message payload"""

    format: str = Field(default="pcm", description="Audio format: pcm, wav, opus, speex, amr, mp3, aac")
    sample_rate: int = Field(default=16000, description="Audio sample rate: 8000/16000")
    enable_intermediate_result: bool = Field(default=True, description="Whether to return intermediate recognition results")
    enable_punctuation_prediction: bool = Field(default=True, description="Whether to add punctuation in post-processing")
    enable_inverse_text_normalization: bool = Field(default=True, description="Whether to convert Chinese numerals to Arabic numerals")
    customization_id: Optional[str] = Field(None, description="Self-learning model ID")
    vocabulary_id: Optional[str] = Field(None, description="Custom hotwords ID")
    max_sentence_silence: int = Field(default=800, ge=200, le=2000, description="Sentence silence detection threshold (ms)")
    enable_words: bool = Field(default=False, description="Whether to return word-level information")
    disfluency: bool = Field(default=False, description="Whether to filter filler words")
    speech_noise_threshold: Optional[float] = Field(None, ge=-1.0, le=1.0, description="Noise parameter threshold")
    enable_semantic_sentence_detection: bool = Field(default=False, description="Whether to enable semantic sentence detection")

    @field_validator("format")
    @classmethod
    def validate_format(cls, v):
        supported_formats = ["pcm", "wav", "opus", "speex", "amr", "mp3", "aac"]
        if v.lower() not in supported_formats:
            raise ValueError(f"Unsupported audio format: {v}")
        return v.lower()

    @field_validator("sample_rate")
    @classmethod
    def validate_sample_rate(cls, v):
        supported_rates = [8000, 16000]
        if v not in supported_rates:
            raise ValueError(f"Unsupported sample rate: {v}")
        return v


class AliyunWordInfo(BaseModel):
    """Word information"""

    text: str = Field("", description="Text")
    startTime: int = Field(0, description="Word start time (ms)")
    endTime: int = Field(0, description="Word end time (ms)")


class AliyunTranscriptionResultPayload(BaseModel):
    """Recognition result payload"""

    session_id: Optional[str] = Field(None, description="Session ID")
    index: Optional[int] = Field(None, description="Sentence index, starting from 1")
    time: Optional[int] = Field(None, description="Processed audio duration (ms)")
    begin_time: Optional[int] = Field(None, description="Sentence start time (ms)")
    result: Optional[str] = Field(None, description="Recognition result text")
    confidence: Optional[float] = Field(None, description="Confidence score [0.0, 1.0]")
    words: Optional[List[AliyunWordInfo]] = Field(None, description="Word information list")
    status: Optional[int] = Field(None, description="Status code")


class AliyunStashResult(BaseModel):
    """Stash result (semantic sentence detection)"""

    sentenceId: int = Field(0, description="Sentence index")
    beginTime: int = Field(0, description="Sentence start time (ms)")
    text: str = Field("", description="Transcribed content")
    currentTime: int = Field(0, description="Current processing time (ms)")


class AliyunASRWSMessage(BaseModel):
    """Alibaba Cloud WebSocket ASR message"""

    header: AliyunASRWSHeader = Field(..., description="Message header")
    payload: Optional[
        Union[
            AliyunStartTranscriptionPayload,
            AliyunTranscriptionResultPayload,
            Dict[str, Any],
        ]
    ] = Field(None, description="Message payload")


class AliyunASRNamespace:
    """Alibaba Cloud ASR namespace"""

    SPEECH_TRANSCRIBER = "SpeechTranscriber"


class AliyunASRMessageName:
    """Alibaba Cloud ASR message names"""

    START_TRANSCRIPTION = "StartTranscription"
    STOP_TRANSCRIPTION = "StopTranscription"

    TRANSCRIPTION_STARTED = "TranscriptionStarted"
    SENTENCE_BEGIN = "SentenceBegin"
    TRANSCRIPTION_RESULT_CHANGED = "TranscriptionResultChanged"
    SENTENCE_END = "SentenceEnd"
    TRANSCRIPTION_COMPLETED = "TranscriptionCompleted"
    TASK_FAILED = "TaskFailed"


class AliyunASRStatus:
    """Alibaba Cloud ASR status codes"""

    SUCCESS = 20000000
    TASK_FAILED = 40000000
    INVALID_PARAMETER = 40000001
    MESSAGE_INVALID = 40000002
    AUTHENTICATION_FAILED = 40100005
    QUOTA_EXCEEDED = 40300016
    INTERNAL_ERROR = 50000000
    SERVICE_UNAVAILABLE = 50300018