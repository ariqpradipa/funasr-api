# -*- coding: utf-8 -*-
"""
WebSocket Parameter Validator
Security fix: prevent malicious parameters from causing resource exhaustion
"""

from typing import Any, Dict
from ..core.exceptions import InvalidParameterException


# WebSocket Parameter Safety Ranges
WS_PARAM_LIMITS = {
    # Sample Rate (Hz)
    "sample_rate": {
        "min": 8000,
        "max": 48000,
        "allowed": [8000, 16000, 22050, 24000, 32000, 44100, 48000],
    },
    # Chunk Size (seconds)
    "chunk_size_sec": {
        "min": 0.1,
        "max": 10.0,
        "default": 2.0,
    },
    # Unfixed Chunk Count
    "unfixed_chunk_num": {
        "min": 1,
        "max": 10,
        "default": 2,
    },
    # Unfixed Token Count
    "unfixed_token_num": {
        "min": 1,
        "max": 50,
        "default": 5,
    },
    # Max Sentence Silence (milliseconds)
    "max_sentence_silence": {
        "min": 100,
        "max": 3000,
        "default": 800,
    },
}

# Supported audio formats
ALLOWED_FORMATS = {"pcm", "wav"}


def validate_websocket_param(
    param_name: str,
    value: Any,
    param_type: type = float,
) -> Any:
    """Validate WebSocket parameter is within safe range
    
    Args:
        param_name: Parameter name
        value: Parameter value
        param_type: Expected parameter type
        
    Returns:
        Validated and converted parameter value
        
    Raises:
        InvalidParameterException: Parameter out of safe range
    """
    if param_name not in WS_PARAM_LIMITS:
        raise InvalidParameterException(f"Unknown parameter: {param_name}")
    
    limits = WS_PARAM_LIMITS[param_name]
    
    # Type conversion
    try:
        if value is None:
            value = limits.get("default")
        
        if param_type == float:
            value = float(value)
        elif param_type == int:
            value = int(value)
    except (ValueError, TypeError):
        raise InvalidParameterException(f"{param_name} must be numeric type")
    
    # Range check
    min_val = limits.get("min")
    max_val = limits.get("max")
    
    if min_val is not None and value < min_val:
        raise InvalidParameterException(f"{param_name} cannot be less than {min_val}")
    
    if max_val is not None and value > max_val:
        raise InvalidParameterException(f"{param_name} cannot be greater than {max_val}")
    
    # Allowed value check (if present)
    if "allowed" in limits and value not in limits["allowed"]:
        raise InvalidParameterException(f"{param_name} unsupported value: {value}. Allowed: {limits['allowed']}")
    
    return value


def validate_websocket_audio_format(format_str: str) -> str:
    """Validate audio format
    
    Args:
        format_str: Format string
        
    Returns:
        Validated format (lowercase)
        
    Raises:
        InvalidParameterException: Unsupported format
    """
    if not format_str:
        return "pcm"
    
    format_lower = format_str.lower()
    
    if format_lower not in ALLOWED_FORMATS:
        raise InvalidParameterException(f"Unsupported audio format: {format_str}. Allowed: {list(ALLOWED_FORMATS)}")
    
    return format_lower


def validate_start_transcription_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate WebSocket StartTranscription message payload
    
    Args:
        payload: payload dictionary
        
    Returns:
        Validated payload
        
    Raises:
        InvalidParameterException: Parameter validation failed
    """
    validated = {}
    
    # Validate audio format
    validated["format"] = validate_websocket_audio_format(payload.get("format", "pcm"))
    
    # Validate sample rate
    validated["sample_rate"] = int(validate_websocket_param(
        "sample_rate",
        payload.get("sample_rate", 16000),
        param_type=int
    ))
    
    # Validate chunk size
    validated["chunk_size_sec"] = validate_websocket_param(
        "chunk_size_sec",
        payload.get("chunk_size_sec", 2.0),
        param_type=float
    )
    
    # Validate unfixed chunk count
    validated["unfixed_chunk_num"] = validate_websocket_param(
        "unfixed_chunk_num",
        payload.get("unfixed_chunk_num", 2),
        param_type=int
    )
    
    # Validate unfixed token count
    validated["unfixed_token_num"] = validate_websocket_param(
        "unfixed_token_num",
        payload.get("unfixed_token_num", 5),
        param_type=int
    )
    
    # Validate max sentence silence
    validated["max_sentence_silence"] = validate_websocket_param(
        "max_sentence_silence",
        payload.get("max_sentence_silence", 800),
        param_type=int
    )
    
    # Other parameters (language, context, etc.) use user-provided values directly
    validated["language"] = payload.get("language")
    validated["context"] = payload.get("context", "")
    
    # Feature switches (boolean)
    for feature in ["enable_intermediate_result", "enable_punctuation_prediction", "enable_inverse_text_normalization"]:
        val = payload.get(feature, True)
        validated[feature] = bool(val) if val is not None else True
    
    return validated
