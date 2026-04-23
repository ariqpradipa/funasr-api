# -*- coding: utf-8 -*-
"""
ASR Engine Module
Supports multiple ASR engine implementations
"""

# Base classes and data classes
from .base import (
    BaseASREngine,
    RealTimeASREngine,
    ModelType,
    WordToken,
    ASRSegmentResult,
    ASRFullResult,
    ASRRawResult,
)

# FunASR Engine
from .funasr import FunASREngine

# Global model management
from .global_models import (
    get_global_vad_model,
    get_global_punc_model,
    get_global_punc_realtime_model,
    get_punc_inference_lock,
    get_punc_realtime_inference_lock,
)

__all__ = [
    # Base classes
    "BaseASREngine",
    "RealTimeASREngine",
    "ModelType",
    # Data classes
    "WordToken",
    "ASRSegmentResult",
    "ASRFullResult",
    "ASRRawResult",
    # Engine implementations
    "FunASREngine",
    # Global model management
    "get_global_vad_model",
    "get_global_punc_model",
    "get_global_punc_realtime_model",
    "get_punc_inference_lock",
    "get_punc_realtime_inference_lock",
]