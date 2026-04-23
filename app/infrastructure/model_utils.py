# -*- coding: utf-8 -*-
"""
Model utility module - Provides general functionality such as model path resolution
"""

import logging
from pathlib import Path
from typing import Optional

from app.core.config import settings

logger = logging.getLogger(__name__)


def resolve_model_path(model_id: Optional[str]) -> str:
    """Resolve a model ID to a local cache path (if one exists)

    ModelScope standard cache directory structure:
    ~/.cache/modelscope/hub/models/{model_id}/

    If a local cache exists, returns the local path; otherwise returns the original model_id
    """
    if not model_id:
        raise ValueError("model_id must not be empty")

    # Standard ModelScope path
    local_path = Path(settings.MODELSCOPE_PATH) / model_id

    if local_path.exists() and local_path.is_dir():
        resolved = str(local_path)
        logger.info(f"Model {model_id} using local cache: {resolved}")
        return resolved

    logger.warning(f"Model {model_id} local cache does not exist, will download at runtime")
    return model_id
