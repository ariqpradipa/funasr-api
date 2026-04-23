# -*- coding: utf-8 -*-
"""
Common Utilities
Contains task ID generation, parameter validation, and other common features
"""

import uuid
import hashlib
import time
import re
from typing import Optional


def generate_task_id(prefix: str = "") -> str:
    """Generate unique task ID

    Args:
        prefix: Task ID prefix

    Returns:
        Generated task ID
    """
    timestamp = str(int(time.time() * 1000))
    random_id = str(uuid.uuid4()).replace("-", "")
    combined = timestamp + random_id

    # Use MD5 hash to generate 32-character string
    task_id = hashlib.md5(combined.encode()).hexdigest()

    if prefix:
        return f"{prefix}_{task_id}"
    return task_id


def validate_text_input(text: str, max_length: int = 10000) -> tuple[bool, str]:
    """Validate input text

    Args:
        text: Text to validate
        max_length: Maximum length limit

    Returns:
        (is_valid, message): Validation result and message
    """
    if not text or not text.strip():
        return False, "Text content cannot be empty"

    text = text.strip()

    if len(text) > max_length:
        return False, f"Text length exceeds limit, maximum supported {max_length} characters"

    # Check if contains valid characters
    if not re.search(r"[\u4e00-\u9fff\w\s]", text):
        return False, "Invalid text content, please enter valid Chinese, English, or numbers"

    return True, "Validation passed"


def parse_language_code(lang_code: Optional[str]) -> str:
    """Parse language code

    Args:
        lang_code: Language code (e.g., zh, zh-cn, en, ja, etc.)

    Returns:
        Standardized language code
    """
    if not lang_code:
        return "zh"  # Default Chinese

    lang_code = lang_code.lower().strip()

    # Language code mapping
    lang_mapping = {
        "zh": "zh",
        "zh-cn": "zh",
        "zh-tw": "zh",
        "zh-hk": "zh",
        "en": "en",
        "en-us": "en",
        "en-gb": "en",
        "ja": "jp",
        "jp": "jp",
        "ko": "kr",
        "kr": "kr",
        "yue": "yue",  # Cantonese
    }

    return lang_mapping.get(lang_code, "zh")
