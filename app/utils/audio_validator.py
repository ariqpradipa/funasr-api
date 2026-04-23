# -*- coding: utf-8 -*-
"""
音频文件内容验证器
防止恶意文件上传攻击
"""

from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


# 允许的 Content-Type 列表
ALLOWED_CONTENT_TYPES = {
    # WAV 格式
    'audio/wav',
    'audio/x-wav',
    'audio/vnd.wav',
    
    # MP3 格式
    'audio/mpeg',
    'audio/mp3',
    'audio/x-mpeg',
    
    # MP4/M4A 格式
    'audio/mp4',
    'audio/x-m4a',
    'audio/m4a',
    'video/mp4',
    
    # FLAC 格式
    'audio/flac',
    'audio/x-flac',
    
    # OGG 格式
    'audio/ogg',
    'audio/x-ogg',
    
    # WebM 格式
    'audio/webm',
    'video/webm',
    
    # AMR 格式
    'audio/amr',
    'audio/AMR',
    
    # PCM 格式
    'audio/x-pcm',
    'audio/pcm',
}

# 文件扩展名映射
EXTENSION_TO_CONTENT_TYPE = {
    '.wav': ['audio/wav', 'audio/x-wav'],
    '.mp3': ['audio/mpeg', 'audio/mp3'],
    '.mp4': ['audio/mp4', 'video/mp4'],
    '.m4a': ['audio/mp4', 'audio/x-m4a'],
    '.flac': ['audio/flac'],
    '.ogg': ['audio/ogg'],
    '.webm': ['audio/webm', 'video/webm'],
    '.amr': ['audio/amr'],
    '.pcm': ['audio/x-pcm'],
    '.aac': ['audio/mp4', 'audio/aac'],
}


# Magic bytes 定义 (文件头标识)
MAGIC_BYTES = {
    'wav': (b'RIFF', 0, b'WAVE'),
    'mp3': (b'\xff\xfb', 0, None),
    'mp4': (b'ftyp', 4, None),
    'flac': (b'fLaC', 0, None),
    'ogg': (b'OggS', 0, None),
    'webm': (b'\x1aE\xdf\xa3', 0, None),
    'amr': (b'#!AMR', 0, None),
}


def validate_content_type(
    content_type: Optional[str],
    filename: Optional[str] = None,
) -> bool:
    """验证 Content-Type 是否在允许列表中
    
    Args:
        content_type: HTTP Content-Type 头部值
        filename: 文件名（用于辅助验证）
        
    Returns:
        bool: 是否允许
        
    Raises:
        ValueError: Content-Type 不被允许
    """
    if not content_type:
        # 如果没有 Content-Type，依赖 magic bytes 验证
        logger.warning("未提供 Content-Type，将依赖 magic bytes 验证")
        return True
    
    # 规范化 Content-Type（转小写，去除参数）
    content_type_clean = content_type.split(';')[0].strip().lower()
    
    if content_type_clean not in ALLOWED_CONTENT_TYPES:
        raise ValueError(f"不支持的 Content-Type: {content_type}")
    
    # 如果提供了文件名，检查扩展名与 Content-Type 是否匹配
    if filename:
        ext = '.' + filename.rsplit('.', 1)[-1].lower() if '.' in filename else None
        if ext and ext in EXTENSION_TO_CONTENT_TYPE:
            allowed_types = EXTENSION_TO_CONTENT_TYPE[ext]
            if content_type_clean not in allowed_types:
                logger.warning(
                    f"Content-Type ({content_type_clean}) 与文件扩展名 ({ext}) 不匹配"
                )
                # 不阻止，仅警告
    
    return True


def validate_magic_bytes(data: bytes) -> Tuple[bool, Optional[str]]:
    """通过 magic bytes 验证文件真实格式
    
    Args:
        data: 文件数据的前至少 12 字节
        
    Returns:
        (is_valid, detected_format): 
        - is_valid: 是否检测到有效的音频格式
        - detected_format: 检测到的格式（如 'wav', 'mp3'），未知则为 None
    """
    if len(data) < 12:
        logger.warning(f"数据太短，无法验证 magic bytes (仅 {len(data)} 字节)")
        return False, None
    
    for format_name, (magic, offset, trailer) in MAGIC_BYTES.items():
        # 检查 magic bytes
        if offset + len(magic) > len(data):
            continue
            
        if data[offset:offset + len(magic)] != magic:
            continue
        
        # 如果有 trailer，检查 trailer
        if trailer:
            trailer_offset = offset + 4  # RIFF 后 4 字节是 WAVE
            if trailer_offset + len(trailer) <= len(data):
                if data[trailer_offset:trailer_offset + len(trailer)] == trailer:
                    return True, format_name
            # MP4 特殊情况：检查 ftyp 后的 brand
            elif format_name == 'mp4' and offset == 4:
                # 只要在 offset 4 处有 ftyp 就认为是 MP4
                return True, format_name
        else:
            return True, format_name
    
    return False, None


def validate_audio_upload(
    data: bytes,
    content_type: Optional[str] = None,
    filename: Optional[str] = None,
) -> Tuple[bool, str]:
    """综合验证音频上传文件
    
    执行三层验证:
    1. Content-Type 头部验证（如果有）
    2. 文件扩展名验证（如果有文件名）
    3. Magic bytes 验证（实际文件内容）
    
    Args:
        data: 文件数据（至少前 12 字节）
        content_type: HTTP Content-Type 头部
        filename: 文件名
        
    Returns:
        (is_valid, message): 验证结果和说明信息
    """
    # 1. Content-Type 验证
    if content_type:
        try:
            validate_content_type(content_type, filename)
        except ValueError as e:
            return False, str(e)
    
    # 2. Magic bytes 验证（最关键）
    is_valid_format, detected_format = validate_magic_bytes(data)
    
    if not is_valid_format:
        msg = "文件内容不是有效的音频格式（magic bytes 不匹配）"
        if detected_format:
            msg = f"检测到不支持的音频格式：{detected_format}"
        return False, msg
    
    # 3. 辅助验证：Content-Type 与 magic bytes 是否一致
    if content_type and detected_format:
        # 获取该格式允许的 Content-Type
        expected_types = []
        for ext, types in EXTENSION_TO_CONTENT_TYPE.items():
            if ext[1:] == detected_format:
                expected_types.extend(types)
        
        content_type_clean = content_type.split(';')[0].strip().lower()
        
        # 检查 Content-Type 是否与检测到的格式匹配
        type_matches = any(
            content_type_clean in types 
            for ext, types in EXTENSION_TO_CONTENT_TYPE.items()
            if ext[1:] == detected_format
        )
        
        if not type_matches:
            logger.warning(
                f"Content-Type ({content_type_clean}) 与 magic bytes 检测到的格式 "
                f"({detected_format}) 不一致"
            )
            # 不阻止，仅警告（因为 magic bytes 可能不是 100% 可靠）
    
    return True, f"验证通过：检测到 {detected_format} 格式"
