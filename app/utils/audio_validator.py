# -*- coding: utf-8 -*-
"""
Audio File Content Validator
Prevent malicious file upload attacks
"""

from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


# List of allowed Content-Types
ALLOWED_CONTENT_TYPES = {
    # WAV format
    'audio/wav',
    'audio/x-wav',
    'audio/vnd.wav',
    
    # MP3 format
    'audio/mpeg',
    'audio/mp3',
    'audio/x-mpeg',
    
    # MP4/M4A format
    'audio/mp4',
    'audio/x-m4a',
    'audio/m4a',
    'video/mp4',
    
    # FLAC format
    'audio/flac',
    'audio/x-flac',
    
    # OGG format
    'audio/ogg',
    'audio/x-ogg',
    
    # WebM format
    'audio/webm',
    'video/webm',
    
    # AMR format
    'audio/amr',
    'audio/AMR',
    
    # PCM format
    'audio/x-pcm',
    'audio/pcm',
}

# File extension mapping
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


# Magic bytes definitions (file header identifiers)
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
    """Validate whether Content-Type is in allowed list
    
    Args:
        content_type: HTTP Content-Type header value
        filename: File name (for auxiliary validation)
        
    Returns:
        bool: Whether allowed
        
    Raises:
        ValueError: Content-Type not allowed
    """
    if not content_type:
        # If no Content-Type, rely on magic bytes validation
        logger.warning("Content-Type not provided, will rely on magic bytes validation")
        return True
    
    # Normalize Content-Type (lowercase, remove parameters)
    content_type_clean = content_type.split(';')[0].strip().lower()
    
    if content_type_clean not in ALLOWED_CONTENT_TYPES:
        raise ValueError(f"Unsupported Content-Type: {content_type}")
    
    # If filename provided, check if extension matches Content-Type
    if filename:
        ext = '.' + filename.rsplit('.', 1)[-1].lower() if '.' in filename else None
        if ext and ext in EXTENSION_TO_CONTENT_TYPE:
            allowed_types = EXTENSION_TO_CONTENT_TYPE[ext]
            if content_type_clean not in allowed_types:
                logger.warning(
                    f"Content-Type ({content_type_clean}) does not match file extension ({ext})"
                )
                # Do not block, warning only
    
    return True


def validate_magic_bytes(data: bytes) -> Tuple[bool, Optional[str]]:
    """Validate file actual format via magic bytes
    
    Args:
        data: At least first 12 bytes of file data
        
    Returns:
        (is_valid, detected_format): 
        - is_valid: Whether valid audio format detected
        - detected_format: Detected format (e.g., 'wav', 'mp3'), None if unknown
    """
    if len(data) < 12:
        logger.warning(f"Data too short to validate magic bytes (only {len(data)} bytes)")
        return False, None
    
    for format_name, (magic, offset, trailer) in MAGIC_BYTES.items():
        # Check magic bytes
        if offset + len(magic) > len(data):
            continue
            
        if data[offset:offset + len(magic)] != magic:
            continue
        
        # If trailer exists, check trailer
        if trailer:
            trailer_offset = offset + 4  # 4 bytes after RIFF is WAVE
            if trailer_offset + len(trailer) <= len(data):
                if data[trailer_offset:trailer_offset + len(trailer)] == trailer:
                    return True, format_name
            # Special case for MP4: check brand after ftyp
            elif format_name == 'mp4' and offset == 4:
                # Consider as MP4 if ftyp exists at offset 4
                return True, format_name
        else:
            return True, format_name
    
    return False, None


def validate_audio_upload(
    data: bytes,
    content_type: Optional[str] = None,
    filename: Optional[str] = None,
) -> Tuple[bool, str]:
    """Comprehensive validation for audio upload files
    
    Execute three-layer validation:
    1. Content-Type header validation (if available)
    2. File extension validation (if filename available)
    3. Magic bytes validation (actual file content)
    
    Args:
        data: File data (at least first 12 bytes)
        content_type: HTTP Content-Type header
        filename: File name
        
    Returns:
        (is_valid, message): Validation result and description message
    """
    # 1. Content-Type validation
    if content_type:
        try:
            validate_content_type(content_type, filename)
        except ValueError as e:
            return False, str(e)
    
    # 2. Magic bytes validation (most critical)
    is_valid_format, detected_format = validate_magic_bytes(data)
    
    if not is_valid_format:
        msg = "File content is not valid audio format (magic bytes mismatch)"
        if detected_format:
            msg = f"Detected unsupported audio format: {detected_format}"
        return False, msg
    
    # 3. Auxiliary validation: whether Content-Type matches magic bytes
    if content_type and detected_format:
        # Get allowed Content-Types for this format
        expected_types = []
        for ext, types in EXTENSION_TO_CONTENT_TYPE.items():
            if ext[1:] == detected_format:
                expected_types.extend(types)
        
        content_type_clean = content_type.split(';')[0].strip().lower()
        
        # Check if Content-Type matches detected format
        type_matches = any(
            content_type_clean in types 
            for ext, types in EXTENSION_TO_CONTENT_TYPE.items()
            if ext[1:] == detected_format
        )
        
        if not type_matches:
            logger.warning(
                f"Content-Type ({content_type_clean}) inconsistent with magic bytes detected format "
                f"({detected_format})"
            )
            # Do not block, warning only (since magic bytes may not be 100% reliable)
    
    return True, f"Validation passed: detected {detected_format} format"
