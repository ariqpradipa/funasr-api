# -*- coding: utf-8 -*-
"""
Audio Processing Service Module

Provides a unified audio processing service layer, encapsulating audio download,
format conversion, normalization, and other capabilities.
"""

from .audio_service import AudioProcessingService, get_audio_service

__all__ = ["AudioProcessingService", "get_audio_service"]
