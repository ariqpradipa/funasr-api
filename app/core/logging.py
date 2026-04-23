# -*- coding: utf-8 -*-
"""
Logging Configuration Module
Unified logging configuration and management, supports multi-worker mode
"""

import logging
import logging.handlers
import sys
import os
import json
from datetime import datetime, timezone
from typing import Optional, Dict, Any
from pathlib import Path
from .config import settings


class StructuredLogFormatter(logging.Formatter):
    """Structured JSON log formatter

    Formats log records as JSON, supports extra fields for structured data.

    Output example:
    {
        "timestamp": "2025-01-31T12:00:00Z",
        "level": "INFO",
        "logger": "app.services.asr",
        "message": "Inference completed",
        "task_id": "xxx",
        "duration_ms": 1234,
        "audio_duration_sec": 60,
        "rtf": 0.02,
        "model_id": "qwen3-asr-1.7b"
    }
    """

    def __init__(self, include_extra: bool = True):
        """
        Args:
            include_extra: Whether to include structured data from extra fields
        """
        super().__init__()
        self.include_extra = include_extra
        self._reserved_attrs = {
            'name', 'msg', 'args', 'levelname', 'levelno', 'pathname',
            'filename', 'module', 'exc_info', 'exc_text', 'stack_info',
            'lineno', 'funcName', 'created', 'msecs', 'relativeCreated',
            'thread', 'threadName', 'processName', 'process', 'getMessage',
            'message', 'asctime'
        }

    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON"""
        log_data: Dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Add worker_id (in multi-worker mode)
        workers = int(os.getenv("WORKERS", "1"))
        if workers > 1:
            log_data["worker_id"] = f"worker-{os.getpid()}"

        # Add exception information (if any)
        if record.exc_info:
            exc_type = record.exc_info[0]
            exc_value = record.exc_info[1]
            if exc_type and exc_value:
                log_data["exception"] = {
                    "type": exc_type.__name__,
                    "message": str(exc_value)
                }

        # Add structured data from extra fields
        if self.include_extra:
            extra_data = self._extract_extra_data(record)
            if extra_data:
                log_data.update(extra_data)

        return json.dumps(log_data, ensure_ascii=False, default=str)

    def _extract_extra_data(self, record: logging.LogRecord) -> Dict[str, Any]:
        """Extract extra data from log record"""
        extra_data = {}
        for key, value in record.__dict__.items():
            if key not in self._reserved_attrs and not key.startswith('_'):
                extra_data[key] = value
        return extra_data


class HybridLogFormatter(logging.Formatter):
    """Hybrid log formatter

    Automatically selects format based on log content:
    - Logs with structured data (extra fields) use JSON format
    - Regular logs use text format

    This allows gradual migration to structured logging in code while maintaining readability.
    """

    def __init__(
        self,
        text_format: Optional[str] = None,
        json_formatter: Optional[StructuredLogFormatter] = None,
    ):
        super().__init__()
        self.text_format = text_format or "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        self.json_formatter = json_formatter or StructuredLogFormatter()
        self._reserved_attrs = {
            'name', 'msg', 'args', 'levelname', 'levelno', 'pathname',
            'filename', 'module', 'exc_info', 'exc_text', 'stack_info',
            'lineno', 'funcName', 'created', 'msecs', 'relativeCreated',
            'thread', 'threadName', 'processName', 'process', 'getMessage',
            'message', 'asctime'
        }

    def format(self, record: logging.LogRecord) -> str:
        """Select format based on content"""
        # Check if there is extra data
        has_extra = self._has_extra_data(record)

        if has_extra:
            return self.json_formatter.format(record)
        else:
            # Use text format
            text_formatter = logging.Formatter(self.text_format)
            return text_formatter.format(record)

    def _has_extra_data(self, record: logging.LogRecord) -> bool:
        """Check if log record contains extra data"""
        for key in record.__dict__.keys():
            if key not in self._reserved_attrs and not key.startswith('_'):
                return True
        return False


def get_structured_logger(name: str) -> logging.Logger:
    """Get a logger that supports structured logging

    This is a convenience function that returns a configured logger,
    which can directly use the extra parameter to record structured data.

    Example:
        logger = get_structured_logger(__name__)
        logger.info(
            "Inference completed",
            extra={
                "duration_ms": 1234,
                "audio_duration_sec": 60,
                "rtf": 0.02,
                "model_id": "qwen3-asr-1.7b"
            }
        )

    Args:
        name: Logger name

    Returns:
        Configured logger
    """
    return logging.getLogger(name)


def log_inference_metrics(
    logger: logging.Logger,
    message: str,
    task_id: Optional[str] = None,
    duration_ms: Optional[float] = None,
    audio_duration_sec: Optional[float] = None,
    model_id: Optional[str] = None,
    status: str = "success",
    **kwargs
) -> None:
    """Record inference performance metrics

    This is a helper function used to uniformly record inference performance metrics.

    Args:
        logger: Logger
        message: Log message
        task_id: Task ID
        duration_ms: Inference duration (milliseconds)
        audio_duration_sec: Audio duration (seconds)
        model_id: Model ID
        status: Status (success/error)
        **kwargs: Other structured data
    """
    extra: Dict[str, Any] = {
        "status": status,
    }

    if task_id:
        extra["task_id"] = task_id
    if duration_ms is not None:
        extra["duration_ms"] = round(duration_ms, 2)
    if audio_duration_sec is not None:
        extra["audio_duration_sec"] = round(audio_duration_sec, 2)
    if model_id:
        extra["model_id"] = model_id

    # Calculate RTF (Real Time Factor)
    if duration_ms is not None and audio_duration_sec is not None and audio_duration_sec > 0:
        rtf = (duration_ms / 1000) / audio_duration_sec
        extra["rtf"] = round(rtf, 4)

    # Add other data
    extra.update(kwargs)

    logger.info(message, extra=extra)


def get_worker_id() -> str:
    """Get current Worker ID

    Returns:
        Worker identifier, format is 'worker-{pid}' or 'main'
    """
    # Check if in multi-worker mode
    workers = int(os.getenv("WORKERS", "1"))
    if workers > 1:
        return f"worker-{os.getpid()}"
    return "main"


def setup_logging(
    level: Optional[str] = None,
    log_file: Optional[str] = None,
    format_string: Optional[str] = None,
    max_bytes: Optional[int] = None,
    backup_count: Optional[int] = None,
    worker_id: Optional[str] = None,
    use_structured: bool = False,
) -> None:
    """Setup application logging configuration

    Args:
        level: Log level
        log_file: Log file path
        format_string: Log format string
        max_bytes: Maximum log file size (bytes)
        backup_count: Number of backup files to retain
        worker_id: Worker identifier (used in multi-worker mode)
        use_structured: Whether to use structured JSON log format
    """
    # Use passed parameters or settings from config file
    log_level = level or settings.LOG_LEVEL
    log_file_path = log_file or settings.LOG_FILE
    max_file_size = max_bytes or settings.LOG_MAX_BYTES
    backup_files = backup_count or settings.LOG_BACKUP_COUNT

    # Get Worker ID
    current_worker_id = worker_id or get_worker_id()
    workers = int(os.getenv("WORKERS", "1"))
    worker_log_path: Optional[Path] = None

    # Determine log format
    if use_structured:
        # Use structured log format
        formatter: logging.Formatter = StructuredLogFormatter()
    else:
        # Use hybrid format (regular logs as text, logs with extra as JSON)
        if workers > 1:
            text_format = format_string or f"%(asctime)s - [{current_worker_id}] - %(name)s - %(levelname)s - %(message)s"
        else:
            text_format = format_string or "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        formatter = HybridLogFormatter(text_format=text_format)

    # Create handler list
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    handlers: list[logging.Handler] = [stream_handler]

    # Determine log file path
    if log_file_path:
        log_path = Path(log_file_path)
    else:
        log_path = Path("logs/funasr-api.log")

    # Ensure log directory exists
    log_dir = log_path.parent
    log_dir.mkdir(parents=True, exist_ok=True)

    # In multi-worker mode, each worker uses independent log files
    if workers > 1:
        # Generate worker-specific log filename: funasr-api.log -> funasr-api.worker-12345.log
        worker_log_path = log_dir / f"{log_path.stem}.{current_worker_id}{log_path.suffix}"

        # Worker-specific log file
        worker_file_handler = logging.handlers.RotatingFileHandler(
            worker_log_path,
            maxBytes=max_file_size,
            backupCount=backup_files,
            encoding="utf-8",
        )
        worker_file_handler.setFormatter(formatter)
        handlers.append(worker_file_handler)

        # Also write to main log file (aggregates all workers' logs)
        main_file_handler = logging.handlers.RotatingFileHandler(
            log_path,
            maxBytes=max_file_size,
            backupCount=backup_files,
            encoding="utf-8",
        )
        main_file_handler.setFormatter(formatter)
        handlers.append(main_file_handler)
    else:
        # Single worker mode, only write to main log file
        file_handler = logging.handlers.RotatingFileHandler(
            log_path,
            maxBytes=max_file_size,
            backupCount=backup_files,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        handlers.append(file_handler)

    # Configure root logger
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        handlers=handlers,
        force=True,  # Force reconfiguration
    )

    # Set log level for third-party libraries (controlled by LOG_LEVEL)
    third_party_level = getattr(logging, log_level.upper())
    logging.getLogger("urllib3").setLevel(third_party_level)
    logging.getLogger("requests").setLevel(third_party_level)
    logging.getLogger("httpx").setLevel(third_party_level)
    logging.getLogger("httpcore").setLevel(third_party_level)

    # Always disable particularly noisy libraries
    logging.getLogger("numba").setLevel(logging.WARNING)
    logging.getLogger("numba.core").setLevel(logging.WARNING)
    logging.getLogger("numba.core.ssa").setLevel(logging.WARNING)

    # Log startup message in multi-worker mode
    if workers > 1 and worker_log_path:
        logger = logging.getLogger(__name__)
        logger.info(f"Worker {current_worker_id} logging system initialized, log file: {worker_log_path}")
