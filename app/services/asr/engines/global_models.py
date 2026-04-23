# -*- coding: utf-8 -*-
"""
Global VAD/PUNC Model Management Module
Provides thread-safe global model instance management
"""

import logging
import threading
from funasr import AutoModel

from app.core.config import settings
from app.infrastructure import resolve_model_path


logger = logging.getLogger(__name__)


# Global Voice Activity Detection (VAD) model cache (avoid repeated loading)
_global_vad_model = None
_vad_model_lock = threading.Lock()
_vad_inference_lock = threading.Lock()  # Inference mutex to prevent concurrent state confusion

# Global punctuation model cache (avoid repeated loading)
_global_punc_model = None
_punc_model_lock = threading.Lock()
_punc_inference_lock = threading.Lock()  # Inference mutex to prevent concurrent state confusion

# Global realtime punctuation model cache (avoid repeated loading)
_global_punc_realtime_model = None
_punc_realtime_model_lock = threading.Lock()
_punc_realtime_inference_lock = threading.Lock()  # Inference mutex to prevent concurrent state confusion


def _resolve_device(device: str) -> str:
    """Resolve device string, converting auto to actual device."""
    from app.core.device import detect_device

    return detect_device(device)


def get_global_vad_model(device: str):
    """Get global Voice Activity Detection (VAD) model instance (thread-safe, double-check locking)."""
    global _global_vad_model

    if _global_vad_model is None:
        with _vad_model_lock:
            if _global_vad_model is None:
                try:
                    # Resolve model path: prefer local cache
                    resolved_vad_path = resolve_model_path(settings.VAD_MODEL)
                    logger.info(f"Loading global Voice Activity Detection (VAD) model: {resolved_vad_path}")

                    # Resolve auto device
                    resolved_device = _resolve_device(device)

                    _global_vad_model = AutoModel(
                        model=resolved_vad_path,
                        device=resolved_device,
                        speech_noise_thres=0.6,  # VAD speech noise threshold (FunASR default 0.6, 0.7 is slightly stricter, more fragmented segmentation)
                        **settings.FUNASR_AUTOMODEL_KWARGS,
                    )
                    logger.info("Global Voice Activity Detection (VAD) model loaded successfully (speech_noise_thres=0.6)")
                except Exception as e:
                    logger.error(f"Global Voice Activity Detection (VAD) model load failed: {str(e)}")
                    _global_vad_model = None
                    raise

    return _global_vad_model


def get_vad_inference_lock():
    """Get VAD model inference lock (thread-safe)."""
    return _vad_inference_lock


def get_global_punc_model(device: str):
    """Get global punctuation model instance (offline version, thread-safe, double-check locking)."""
    global _global_punc_model

    if _global_punc_model is None:
        with _punc_model_lock:
            if _global_punc_model is None:
                try:
                    # Resolve model path: prefer local cache
                    resolved_punc_path = resolve_model_path(settings.PUNC_MODEL)
                    logger.info(f"Loading global punctuation model (offline): {resolved_punc_path}")

                    # Resolve auto device
                    resolved_device = _resolve_device(device)

                    _global_punc_model = AutoModel(
                        model=resolved_punc_path,
                        device=resolved_device,
                        **settings.FUNASR_AUTOMODEL_KWARGS,
                    )
                    logger.info("Global punctuation model (offline) loaded successfully")
                except Exception as e:
                    logger.error(f"Global punctuation model (offline) load failed: {str(e)}")
                    _global_punc_model = None
                    raise

    return _global_punc_model


def get_punc_inference_lock():
    """Get PUNC model inference lock (thread-safe)."""
    return _punc_inference_lock


def get_global_punc_realtime_model(device: str):
    """Get global realtime punctuation model instance (thread-safe, double-check locking)."""
    global _global_punc_realtime_model

    if _global_punc_realtime_model is None:
        with _punc_realtime_model_lock:
            if _global_punc_realtime_model is None:
                try:
                    # Resolve model path: prefer local cache
                    resolved_punc_realtime_path = resolve_model_path(settings.PUNC_REALTIME_MODEL)
                    logger.info(f"Loading global punctuation model (realtime): {resolved_punc_realtime_path}")

                    # Resolve auto device
                    resolved_device = _resolve_device(device)

                    _global_punc_realtime_model = AutoModel(
                        model=resolved_punc_realtime_path,
                        device=resolved_device,
                        **settings.FUNASR_AUTOMODEL_KWARGS,
                    )
                    logger.info("Global punctuation model (realtime) loaded successfully")
                except Exception as e:
                    logger.error(f"Global punctuation model (realtime) load failed: {str(e)}")
                    _global_punc_realtime_model = None
                    raise

    return _global_punc_realtime_model


def get_punc_realtime_inference_lock():
    """Get realtime PUNC model inference lock (thread-safe)."""
    return _punc_realtime_inference_lock
