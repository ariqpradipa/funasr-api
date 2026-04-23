# -*- coding: utf-8 -*-
"""
FastAPI application creation and configuration
"""

import warnings
import os
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi_offline import FastAPIOffline
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .core.config import settings
from .core.exceptions import (
    APIException,
    api_exception_handler,
    general_exception_handler,
    create_safe_exception_handler,
)
from .core.logging import setup_logging, get_worker_id
from .core.executor import shutdown_executor
from .api.v1 import api_router
from .utils.boot_events import emit_boot_event

# Ignore Pydantic V2 compatibility warnings
warnings.filterwarnings("ignore", message="Valid config keys have changed in V2")
warnings.filterwarnings("ignore", message=".*has conflict with protected namespace.*")
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

logger = logging.getLogger(__name__)


def cleanup_temp_directory():
    """Clean up old files in the temporary directory"""
    import time
    temp_dir = settings.TEMP_DIR
    if not os.path.exists(temp_dir):
        return

    # Clean up temporary files older than 1 hour
    max_age_seconds = 3600
    current_time = time.time()
    cleaned_count = 0

    try:
        for filename in os.listdir(temp_dir):
            filepath = os.path.join(temp_dir, filename)
            if os.path.isfile(filepath):
                file_age = current_time - os.path.getmtime(filepath)
                if file_age > max_age_seconds:
                    try:
                        os.remove(filepath)
                        cleaned_count += 1
                    except Exception:
                        pass

        if cleaned_count > 0:
            logger.info(f"Cleaned up {cleaned_count} expired temporary files")
    except Exception as e:
        logger.warning(f"Error cleaning temporary directory: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle management"""
    workers = int(os.getenv("WORKERS", "1"))
    worker_id = get_worker_id()

    # Startup
    logger.info(f"Worker [{worker_id}] starting...")
    emit_boot_event("phase_start", phase="worker", total=1, message=f"Worker [{worker_id}] starting")

    # Clean up old temporary files (only main Worker executes this)
    if worker_id == 0:
        cleanup_temp_directory()

    # All Workers need to preload models
    try:
        from .utils.model_loader import (
            preload_models,
            verify_required_models_integrity,
        )

        integrity_result = verify_required_models_integrity()
        if integrity_result["invalid_models"]:
            emit_boot_event("error", phase="integrity", message="required model integrity check failed")
            raise RuntimeError("required model integrity check failed")

        logger.info(f"Worker [{worker_id}] loading models...")
        preload_result = preload_models()

        # Log loading results
        asr_results = preload_result.get("asr_models", {})
        loaded_count = sum(1 for r in asr_results.values() if r.get("loaded"))
        total_count = len(asr_results)
        logger.info(f"Worker [{worker_id}] model loading complete: {loaded_count}/{total_count}")
        failed_asr_models = {
            model_id: status.get("error")
            for model_id, status in asr_results.items()
            if not status.get("loaded") and status.get("error")
        }
        if failed_asr_models:
            logger.error(f"Worker [{worker_id}] ASR model preload failure details: {failed_asr_models}")
            emit_boot_event("error", phase="preload", message=f"ASR model preload failure details: {failed_asr_models}")

    except Exception as e:
        logger.error(f"Worker [{worker_id}] model preload failed: {e}")
        logger.warning(f"Worker [{worker_id}] models will be loaded on first use")
        emit_boot_event("error", phase="worker", message=f"Model preload failed: {e}")

    logger.info(f"Worker [{worker_id}] ready")
    emit_boot_event("ready", phase="worker", message=f"Worker [{worker_id}] ready")

    yield

    # Shutdown
    logger.info(f"Worker [{worker_id}] shutting down inference thread pool...")
    shutdown_executor()
    logger.info(f"Worker [{worker_id}] shut down")


def create_app() -> FastAPI:
    """Create the FastAPI application"""

    # Set up logging
    setup_logging()

    app = FastAPIOffline(
        title=settings.APP_NAME,
        description=settings.APP_DESCRIPTION,
        version=settings.APP_VERSION,
        docs_url=settings.docs_url,
        redoc_url=settings.redoc_url,
        lifespan=lifespan,  # Add lifecycle management
    )

    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register exception handlers (security fix: use handlers that do not leak internal information)
    app.add_exception_handler(APIException, api_exception_handler)
    app.add_exception_handler(Exception, create_safe_exception_handler())


    # Register API routes
    app.include_router(api_router)

    # Root path
    @app.get("/", summary="Root path", description="API service root path")
    async def root():
        return {
            "message": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "description": settings.APP_DESCRIPTION,
            "endpoints": {
                # Alibaba Cloud compatible API
                "asr": "/stream/v1/asr",
                "asr_models": "/stream/v1/asr/models",
                "asr_health": "/stream/v1/asr/health",
                "ws_asr": "/ws/v1/asr",
                # Qwen3-ASR dedicated WebSocket streaming (POC)
                "ws_qwen3_asr": "/ws/v1/qwen3/asr",
                # OpenAI compatible API
                "openai_models": "/v1/models",
                "openai_transcriptions": "/v1/audio/transcriptions",
                # Docs
                "docs": settings.docs_url or "Disabled",
            },
        }

    return app


# Create global application instance
app = create_app()
