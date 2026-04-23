# -*- coding: utf-8 -*-
"""
wetext-based ITN (Inverse Text Normalization) Utilities
High-quality Chinese ITN processing using wetext library
"""

import logging

logger = logging.getLogger(__name__)

# wetext import - lazy import to avoid initialization issues
_wetext_normalizer = None


def _get_normalizer():
    """Get wetext normalizer instance (singleton pattern)"""
    global _wetext_normalizer
    if _wetext_normalizer is None:
        try:
            from wetext import Normalizer
            _wetext_normalizer = Normalizer(lang="zh", operator="itn")
            logger.info("WeText ITN module initialized successfully")
        except ImportError as e:
            logger.error(f"Import wetext failed: {e}")
            raise ImportError("Please install wetext: pip install wetext")
        except Exception as e:
            logger.error(f"Initialize wetext failed: {e}")
            raise
    return _wetext_normalizer


def apply_itn_to_text(text: str) -> str:
    """
    Apply Inverse Text Normalization (ITN) to text
    High-quality Chinese ITN processing using wetext library

    Args:
        text: Speech recognition result text

    Returns:
        Text after applying ITN
    """
    if not text or not text.strip():
        return text

    try:
        normalizer = _get_normalizer()
        result = normalizer.normalize(text)
        logger.debug(f"ITN processing: '{text}' -> '{result}'")
        return result
    except Exception as e:
        logger.warning(f"ITN processing failed: {text}, error: {str(e)}")
        return text
