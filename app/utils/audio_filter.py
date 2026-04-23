# -*- coding: utf-8 -*-
"""
Audio Filtering Utilities - Near-field/Far-field Sound Detection for Streaming ASR
"""

import numpy as np
import logging
from typing import Tuple, Dict

logger = logging.getLogger(__name__)


def calculate_rms_energy(audio_array: np.ndarray) -> float:
    """Calculate audio RMS energy

    Args:
        audio_array: float32 audio array, range -1.0 to 1.0

    Returns:
        RMS energy value
    """
    if len(audio_array) == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio_array ** 2)))


def is_nearfield_voice(
    audio_array: np.ndarray,
    sample_rate: int = 16000,  # noqa: ARG001
    rms_threshold: float = 0.01,
    enable_filter: bool = True,
) -> Tuple[bool, Dict]:
    """Determine if near-field valid sound (RMS energy based only)

    Args:
        audio_array: float32 audio array, range -1.0 to 1.0
        sample_rate: Sample rate (kept for compatibility)
        rms_threshold: RMS energy threshold
        enable_filter: Whether to enable filtering (switch)

    Returns:
        (is_nearfield, metrics): Is near-field sound + detection metric details
    """
    if not enable_filter:
        return True, {'enabled': False}

    if len(audio_array) == 0:
        return False, {'error': 'empty_array'}

    # Calculate RMS energy
    rms_energy = calculate_rms_energy(audio_array)

    # Use RMS energy only for judgment
    is_nearfield = rms_energy >= rms_threshold

    metrics = {
        'rms_energy': round(rms_energy, 6),
        'is_nearfield': is_nearfield,
        'thresholds': {
            'rms': rms_threshold,
        }
    }

    return is_nearfield, metrics
