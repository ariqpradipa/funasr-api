# -*- coding: utf-8 -*-
"""
WebSocket 参数验证器
安全修复：防止恶意参数导致资源耗尽
"""

from typing import Any, Dict
from ..core.exceptions import InvalidParameterException


# Web Socket 参数安全范围
WS_PARAM_LIMITS = {
    # 采样率（Hz）
    "sample_rate": {
        "min": 8000,
        "max": 48000,
        "allowed": [8000, 16000, 22050, 24000, 32000, 44100, 48000],
    },
    # 分块大小（秒）
    "chunk_size_sec": {
        "min": 0.1,
        "max": 10.0,
        "default": 2.0,
    },
    # 未固定块数
    "unfixed_chunk_num": {
        "min": 1,
        "max": 10,
        "default": 2,
    },
    # 未固定 token 数
    "unfixed_token_num": {
        "min": 1,
        "max": 50,
        "default": 5,
    },
    # 最大句子静音（毫秒）
    "max_sentence_silence": {
        "min": 100,
        "max": 3000,
        "default": 800,
    },
}

# 支持的音频格式
ALLOWED_FORMATS = {"pcm", "wav"}


def validate_websocket_param(
    param_name: str,
    value: Any,
    param_type: type = float,
) -> Any:
    """验证 WebSocket 参数是否在安全范围内
    
    Args:
        param_name: 参数名称
        value: 参数值
        param_type: 期望的参数类型
        
    Returns:
        验证并转换后的参数值
        
    Raises:
        InvalidParameterException: 参数超出安全范围
    """
    if param_name not in WS_PARAM_LIMITS:
        raise InvalidParameterException(f"未知参数：{param_name}")
    
    limits = WS_PARAM_LIMITS[param_name]
    
    # 类型转换
    try:
        if value is None:
            value = limits.get("default")
        
        if param_type == float:
            value = float(value)
        elif param_type == int:
            value = int(value)
    except (ValueError, TypeError):
        raise InvalidParameterException(f"{param_name} 必须是数字类型")
    
    # 范围检查
    min_val = limits.get("min")
    max_val = limits.get("max")
    
    if min_val is not None and value < min_val:
        raise InvalidParameterException(f"{param_name} 不能小于 {min_val}")
    
    if max_val is not None and value > max_val:
        raise InvalidParameterException(f"{param_name} 不能大于 {max_val}")
    
    # 允许值检查（如果有）
    if "allowed" in limits and value not in limits["allowed"]:
        raise InvalidParameterException(f"{param_name} 不支持的值：{value}。允许：{limits['allowed']}")
    
    return value


def validate_websocket_audio_format(format_str: str) -> str:
    """验证音频格式
    
    Args:
        format_str: 格式字符串
        
    Returns:
        验证后的格式（小写）
        
    Raises:
        InvalidParameterException: 不支持的格式
    """
    if not format_str:
        return "pcm"
    
    format_lower = format_str.lower()
    
    if format_lower not in ALLOWED_FORMATS:
        raise InvalidParameterException(f"不支持的音频格式：{format_str}。允许：{list(ALLOWED_FORMATS)}")
    
    return format_lower


def validate_start_transcription_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """验证 WebSocket StartTranscription 消息的 payload
    
    Args:
        payload: payload 字典
        
    Returns:
        验证后的 payload
        
    Raises:
        InvalidParameterException: 参数验证失败
    """
    validated = {}
    
    # 验证音频格式
    validated["format"] = validate_websocket_audio_format(payload.get("format", "pcm"))
    
    # 验证采样率
    validated["sample_rate"] = int(validate_websocket_param(
        "sample_rate",
        payload.get("sample_rate", 16000),
        param_type=int
    ))
    
    # 验证分块大小
    validated["chunk_size_sec"] = validate_websocket_param(
        "chunk_size_sec",
        payload.get("chunk_size_sec", 2.0),
        param_type=float
    )
    
    # 验证未固定块数
    validated["unfixed_chunk_num"] = validate_websocket_param(
        "unfixed_chunk_num",
        payload.get("unfixed_chunk_num", 2),
        param_type=int
    )
    
    # 验证未固定 token 数
    validated["unfixed_token_num"] = validate_websocket_param(
        "unfixed_token_num",
        payload.get("unfixed_token_num", 5),
        param_type=int
    )
    
    # 验证最大句子静音
    validated["max_sentence_silence"] = validate_websocket_param(
        "max_sentence_silence",
        payload.get("max_sentence_silence", 800),
        param_type=int
    )
    
    # 其他参数（语言、上下文等）直接使用用户提供的值
    validated["language"] = payload.get("language")
    validated["context"] = payload.get("context", "")
    
    # 功能开关（布尔值）
    for feature in ["enable_intermediate_result", "enable_punctuation_prediction", "enable_inverse_text_normalization"]:
        val = payload.get(feature, True)
        validated[feature] = bool(val) if val is not None else True
    
    return validated
