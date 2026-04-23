# -*- coding: utf-8 -*-
"""Model Preloading Utilities
Preload all required models at application startup to avoid first-request delays
"""

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from rich.console import Console
except ImportError:
    Console = None

from .boot_events import emit_boot_event

logger = logging.getLogger(__name__)

_PRELOAD_QUIET_LOGGERS = (
    "root",
    "vllm",
    "app.infrastructure.model_utils",
    "app.services.asr.engines.funasr",
    "app.services.asr.engines.global_models",
    "app.services.asr.qwen3_engine",
    "app.utils.speaker_diarizer",
)


class _ProgressNoiseFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= logging.WARNING:
            return True
        return not any(
            record.name == prefix or record.name.startswith(f"{prefix}.")
            for prefix in _PRELOAD_QUIET_LOGGERS
        )


class _StartupProgress:
    def __init__(self, title: str, total: int):
        self._title = title
        self._total = max(total, 1)
        self._enabled = bool(
            Console is not None
            and sys.stderr.isatty()
            and os.getenv("FUNASR_TUI_CHILD") != "1"
        )
        self._console: Console | None = None
        self._filter = _ProgressNoiseFilter()
        self._handlers: list[logging.Handler] = []
        self._current_step = 1
        self._last_description: str | None = None

    def __enter__(self) -> "_StartupProgress":
        emit_boot_event(
            "phase_start",
            phase=self._title,
            total=self._total,
            message=self._title,
        )
        if not self._enabled:
            return self
        self._console = Console(stderr=True)
        root_logger = logging.getLogger()
        self._handlers = list(root_logger.handlers)
        for handler in self._handlers:
            handler.addFilter(self._filter)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for handler in self._handlers:
            handler.removeFilter(self._filter)
        self._handlers.clear()

    def update(self, description: str) -> None:
        emit_boot_event(
            "step_start",
            phase=self._title,
            step=self._current_step,
            total=self._total,
            message=description,
        )
        if self._console is None:
            return
        if description == self._last_description:
            return
        self._last_description = description
        self._console.print(
            f"[bold cyan][startup {self._current_step}/{self._total}][/bold cyan] {description}",
            highlight=False,
        )

    def advance(self, description: str) -> None:
        emit_boot_event(
            "step_done",
            phase=self._title,
            step=self._current_step,
            total=self._total,
            message=description,
        )
        self._last_description = description
        self._current_step = min(self._current_step + 1, self._total)


@dataclass(frozen=True)
class ModelIntegritySpec:
    description: str
    path: Path
    required_patterns: tuple[str, ...]
    min_total_size_bytes: int = 0


def _format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    units = ["B", "KB", "MB", "GB", "TB"]
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.1f}{unit}"
        value /= 1024.0
    return f"{num_bytes}B"


def _find_pattern_matches(root: Path, pattern: str) -> list[Path]:
    return [path for path in root.glob(pattern) if path.is_file()]


def _check_model_integrity_spec(spec: ModelIntegritySpec) -> dict[str, Any]:
    if not spec.path.exists() or not spec.path.is_dir():
        return {
            "description": spec.description,
            "path": str(spec.path),
            "ok": False,
            "missing_patterns": list(spec.required_patterns),
            "total_size_bytes": 0,
            "reason": "directory_missing",
        }

    files = [path for path in spec.path.rglob("*") if path.is_file()]
    total_size_bytes = sum(path.stat().st_size for path in files)

    missing_patterns = [
        pattern for pattern in spec.required_patterns
        if not _find_pattern_matches(spec.path, pattern)
    ]
    if missing_patterns:
        return {
            "description": spec.description,
            "path": str(spec.path),
            "ok": False,
            "missing_patterns": missing_patterns,
            "total_size_bytes": total_size_bytes,
            "reason": "required_files_missing",
        }

    if total_size_bytes < spec.min_total_size_bytes:
        return {
            "description": spec.description,
            "path": str(spec.path),
            "ok": False,
            "missing_patterns": [],
            "total_size_bytes": total_size_bytes,
            "reason": "directory_too_small",
        }

    return {
        "description": spec.description,
        "path": str(spec.path),
        "ok": True,
        "missing_patterns": [],
        "total_size_bytes": total_size_bytes,
        "reason": "ok",
    }


def _build_modelscope_spec(
    model_id: str,
    description: str,
    required_patterns: tuple[str, ...],
    *,
    min_total_size_bytes: int,
) -> ModelIntegritySpec:
    from ..core.config import settings

    return ModelIntegritySpec(
        description=description,
        path=Path(settings.MODELSCOPE_PATH) / model_id,
        required_patterns=required_patterns,
        min_total_size_bytes=min_total_size_bytes,
    )


def _build_huggingface_spec(
    model_id: str,
    description: str,
    required_patterns: tuple[str, ...],
    *,
    min_total_size_bytes: int,
) -> ModelIntegritySpec:
    org, model = model_id.split("/", 1)
    return ModelIntegritySpec(
        description=description,
        path=Path.home() / ".cache" / "huggingface" / "hub" / f"models--{org}--{model}",
        required_patterns=required_patterns,
        min_total_size_bytes=min_total_size_bytes,
    )


def print_model_statistics(result: dict[str, Any], use_logger: bool = True) -> None:
    """Print model loading statistics - KISS version: show only loaded models"""
    output = logger.info if use_logger else print

    loaded_models = []

    # Collect loaded ASR models
    for model_id, status in result["asr_models"].items():
        if status["loaded"]:
            loaded_models.append(f"ASR Model({model_id})")

    # Collect loaded other models
    other_models = [
        ("vad_model", "Voice Activity Detection Model(VAD)"),
        ("speaker_diarization_model", "Speaker Diarization Model(CAM++)"),
    ]
    for key, name in other_models:
        if result[key]["loaded"]:
            loaded_models.append(name)

    # Concise output
    output("=" * 50)
    if loaded_models:
        output(f"✅ Loaded {len(loaded_models)} models:")
        for i, name in enumerate(loaded_models, 1):
            output(f"   {i}. {name}")
    else:
        output("⚠️  No models loaded")
    output("=" * 50)


def _should_check_qwen_forced_aligner(
    resolved_device: str,
    using_cpu_qwen_rust: bool,
) -> bool:
    """Return True when startup integrity should require Qwen forced aligner files."""
    _ = (resolved_device, using_cpu_qwen_rust)
    return True


def _build_required_model_integrity_specs() -> list[ModelIntegritySpec]:
    from ..core.config import settings
    from ..core.device import detect_device
    from ..services.asr.manager import get_model_manager
    from ..services.asr.model_capabilities import (
        get_enabled_qwen_huggingface_assets,
        get_runtime_required_modelscope_assets,
    )
    from ..services.asr.model_plan import get_runtime_model_ids
    from ..services.asr.qwenasr_rust import is_qwenasr_rust_available
    manager = get_model_manager()
    model_ids = [item["id"] for item in manager.list_declared_entries()]
    runtime_models = get_runtime_model_ids(model_ids)
    resolved_device = detect_device(settings.DEVICE)
    using_cpu_qwen_rust = (
        resolved_device == "cpu" and is_qwenasr_rust_available()
    )
    specs: list[ModelIntegritySpec] = []

    for asset in get_runtime_required_modelscope_assets(
        include_realtime_punc=settings.ASR_ENABLE_REALTIME_PUNC,
    ):
        specs.append(
            _build_modelscope_spec(
                asset.model_id,
                asset.description,
                asset.required_patterns,
                min_total_size_bytes=asset.min_total_size_bytes,
            )
        )

    for asset in get_enabled_qwen_huggingface_assets(
        include_forced_aligner=_should_check_qwen_forced_aligner(
            resolved_device=resolved_device,
            using_cpu_qwen_rust=using_cpu_qwen_rust,
        ),
    ):
        specs.append(
            _build_huggingface_spec(
                asset.model_id,
                asset.description,
                asset.required_patterns,
                min_total_size_bytes=asset.min_total_size_bytes,
            )
        )

    return specs


def verify_required_models_integrity(use_logger: bool = True) -> dict[str, Any]:
    output = logger.info if use_logger else print
    specs = _build_required_model_integrity_specs()
    total = len(specs)
    results: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []

    if not use_logger:
        output("=" * 60)
        output(f"🔍 Starting runtime model integrity check, total {total} models")
        output("=" * 60)
        for index, spec in enumerate(specs, start=1):
            output(f"[{index}/{total}] Checking {spec.description}")
            result = _check_model_integrity_spec(spec)
            results.append(result)
            if result["ok"]:
                output(
                    f"  ✅ OK  size={_format_bytes(result['total_size_bytes'])} "
                    f"path={result['path']}"
                )
                continue
            invalid.append(result)
            if result["reason"] == "directory_missing":
                output(f"  ❌ FAIL directory_missing path={result['path']}")
            elif result["reason"] == "required_files_missing":
                output(
                    f"  ❌ FAIL missing={', '.join(result['missing_patterns'])} "
                    f"size={_format_bytes(result['total_size_bytes'])} path={result['path']}"
                )
            else:
                output(
                    f"  ❌ FAIL size_too_small size={_format_bytes(result['total_size_bytes'])} "
                    f"path={result['path']}"
                )
        output("=" * 60)
        output(f"Model integrity check complete: total={total} ok={total - len(invalid)} failed={len(invalid)}")
        output("=" * 60)
        return {
            "total": total,
            "results": results,
            "invalid_models": invalid,
        }

    logger.info("Starting runtime model integrity check: total=%s", total)
    with _StartupProgress("Check runtime model integrity", total) as progress:
        for spec in specs:
            progress.update(f"Checking {spec.description}")
            result = _check_model_integrity_spec(spec)
            results.append(result)
            if not result["ok"]:
                invalid.append(result)
                if result["reason"] == "directory_missing":
                    logger.error("Model integrity check failed: %s, reason=directory_missing, path=%s", spec.description, result["path"])
                elif result["reason"] == "required_files_missing":
                    logger.error(
                        "Model integrity check failed: %s, reason=required_files_missing, missing=%s, size=%s, path=%s",
                        spec.description,
                        ", ".join(result["missing_patterns"]),
                        _format_bytes(result["total_size_bytes"]),
                        result["path"],
                    )
                else:
                    logger.error(
                        "Model integrity check failed: %s, reason=directory_too_small, size=%s, path=%s",
                        spec.description,
                        _format_bytes(result["total_size_bytes"]),
                        result["path"],
                    )
            progress.advance(f"Check complete {spec.description}")

    logger.info(
        "Model integrity check complete: total=%s ok=%s failed=%s",
        total,
        total - len(invalid),
        len(invalid),
    )

    return {
        "total": total,
        "results": results,
        "invalid_models": invalid,
    }


def preload_models() -> dict[str, Any]:
    """
    Preload all required models (filter by ENABLE_* configuration)

    Returns:
        dict: Dictionary containing loading status
    """
    # Fix CAM++ configuration file (for offline environment)
    try:
        from .download_models import fix_camplusplus_config
        fix_camplusplus_config()
    except Exception:
        pass  # Fix failure doesn't affect startup

    result: dict[str, Any] = {
        "asr_models": {},  # All ASR model loading status
        "vad_model": {"loaded": False, "error": None},
        "punc_model": {"loaded": False, "error": None},
        "punc_realtime_model": {"loaded": False, "error": None},
        "speaker_diarization_model": {"loaded": False, "error": None},
    }

    from ..core.config import settings
    from ..core.device import detect_device

    # Initialize variables to avoid unbound errors
    asr_device = detect_device(settings.DEVICE)
    model_manager = None

    # 1. Preload all configured ASR models (filter by ENABLE_* configuration)
    try:
        from ..services.asr.manager import get_model_manager
        from ..services.asr.model_plan import get_runtime_model_ids
        from ..services.asr.runtime import get_runtime_router

        model_manager = get_model_manager()
        runtime_router = get_runtime_router()

        # Get all model configurations
        all_models = model_manager.list_declared_entries()
        model_ids = [m["id"] for m in all_models]

        models_to_load = get_runtime_model_ids(model_ids)

        if not models_to_load:
            logger.warning("⚠️  No runnable ASR models resolved for current environment")

    except Exception as e:
        logger.error(f"❌ Failed to get model manager: {e}")
        models_to_load = []
        runtime_router = None

    # Helper function: check whether to load paraformer
    paraformer_enabled = "paraformer-large" in models_to_load

    total_steps = len(models_to_load) + 2
    if paraformer_enabled:
        total_steps += 1
        if settings.ASR_ENABLE_REALTIME_PUNC:
            total_steps += 1

    logger.info(
        "Starting model preload: declared=%s runtime=%s models=%s",
        len(model_ids) if model_manager else 0,
        len(models_to_load),
        ", ".join(models_to_load) if models_to_load else "(none)",
    )

    with _StartupProgress("Preload models", total_steps) as progress:
        for model_id in models_to_load:
            result["asr_models"][model_id] = {"loaded": False, "error": None}
            progress.update(f"Loading ASR model {model_id}")
            try:
                if runtime_router is None:
                    raise RuntimeError("runtime router unavailable")
                runtime_router.warmup_model(model_id)
                result["asr_models"][model_id]["loaded"] = True
            except Exception as e:
                result["asr_models"][model_id]["error"] = str(e)
                logger.error("ASR model preload failed: %s, error=%s", model_id, e)
            progress.advance(f"ASR model complete {model_id}")

        # 2. Preload Voice Activity Detection Model (VAD)
        progress.update("Loading Voice Activity Detection Model (VAD)")
        try:
            from ..services.asr.engines import get_global_vad_model

            vad_model = get_global_vad_model(asr_device)
            if vad_model:
                result["vad_model"]["loaded"] = True
            else:
                result["vad_model"]["error"] = "Voice Activity Detection Model (VAD) returned None after loading"
        except Exception as e:
            result["vad_model"]["error"] = str(e)
            logger.error("Voice Activity Detection Model (VAD) loading failed: %s", e)
        progress.advance("Voice Activity Detection Model (VAD) complete")

        # 3. Preload Punctuation Model (offline version)
        if paraformer_enabled:
            progress.update("Loading Punctuation Model (offline)")
            try:
                from ..services.asr.engines import get_global_punc_model

                punc_model = get_global_punc_model(asr_device)
                if punc_model:
                    result["punc_model"]["loaded"] = True
                else:
                    result["punc_model"]["error"] = "Punctuation model returned None after loading"
            except Exception as e:
                result["punc_model"]["error"] = str(e)
                logger.error("Punctuation Model (offline) loading failed: %s", e)
            progress.advance("Punctuation Model (offline) complete")

        # 4. Preload Real-time Punctuation Model (if enabled)
        if paraformer_enabled and settings.ASR_ENABLE_REALTIME_PUNC:
            progress.update("Loading Real-time Punctuation Model")
            try:
                from ..services.asr.engines import get_global_punc_realtime_model

                punc_realtime_model = get_global_punc_realtime_model(asr_device)
                if punc_realtime_model:
                    result["punc_realtime_model"]["loaded"] = True
                else:
                    result["punc_realtime_model"]["error"] = "Real-time punctuation model returned None after loading"
            except Exception as e:
                result["punc_realtime_model"]["error"] = str(e)
                logger.error("Real-time Punctuation Model loading failed: %s", e)
            progress.advance("Real-time Punctuation Model complete")

        # 5. Preload Speaker Diarization Model (CAM++) - Required model, always load
        progress.update("Loading Speaker Diarization Model (CAM++)")
        try:
            from ..utils.speaker_diarizer import get_global_diarization_pipeline

            diarization_pipeline = get_global_diarization_pipeline()
            if diarization_pipeline:
                result["speaker_diarization_model"]["loaded"] = True
            else:
                result["speaker_diarization_model"]["error"] = "Speaker diarization model returned None after loading"
        except Exception as e:
            result["speaker_diarization_model"]["error"] = str(e)
            logger.error("Speaker Diarization Model (CAM++) loading failed: %s", e)
        progress.advance("Speaker Diarization Model (CAM++) complete")

    loaded_asr_count = sum(1 for status in result["asr_models"].values() if status["loaded"])
    total_asr_count = len(result["asr_models"])
    extra_loaded = sum(
        1
        for key in ("vad_model", "punc_model", "punc_realtime_model", "speaker_diarization_model")
        if result[key]["loaded"]
    )
    extra_failed = sum(
        1
        for key in ("vad_model", "punc_model", "punc_realtime_model", "speaker_diarization_model")
        if result[key]["error"]
    )
    logger.info(
        "Model preload complete: asr=%s/%s extra_loaded=%s extra_failed=%s",
        loaded_asr_count,
        total_asr_count,
        extra_loaded,
        extra_failed,
    )

    return result
