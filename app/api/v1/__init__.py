# -*- coding: utf-8 -*-
"""API v1 version routing"""

from fastapi import APIRouter
from .asr import router as asr_router
from .websocket_asr import router as websocket_asr_router
from .openai_compatible import router as openai_router
from .secure_files import router as secure_files_router

api_router = APIRouter()

# Legacy API (Alibaba Cloud compatible)
api_router.include_router(asr_router)

# WebSocket ASR endpoints (including Alibaba Cloud protocol and Qwen3 streaming protocol)
api_router.include_router(websocket_asr_router)

# OpenAI compatible API
api_router.include_router(openai_router)

# Secure file access endpoints (temporary files available for download after authentication)
api_router.include_router(secure_files_router)
