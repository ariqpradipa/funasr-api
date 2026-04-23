# -*- coding: utf-8 -*-
"""
Unified Configuration Management
ASR Speech Recognition Configuration Options
"""

import os
from typing import Optional
from pathlib import Path


class Settings:
    """Unified application settings class"""

    # Application Information
    APP_NAME: str = "FunASR-API Server"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = "FunASR-based Speech Recognition API Service"

    # Server Configuration
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = False

    # Authentication Configuration
    API_KEY: Optional[str] = None  # Read from API_KEY environment variable, optional authentication if None

    # Device Configuration
    DEVICE: str = "auto"  # auto, cpu, cuda:0, npu:0

    # Path Configuration
    BASE_DIR: Path = Path(__file__).parent.parent.parent
    TEMP_DIR: str = "temp"
    # ModelScope default cache structure: ~/.cache/modelscope/hub/models/{model_id}
    MODELSCOPE_PATH: str = os.path.expanduser("~/.cache/modelscope/hub/models")

    # Logging Configuration
    LOG_LEVEL: str = "INFO"
    LOG_FILE: Optional[str] = str(BASE_DIR / "logs" / "funasr-api.log")
    LOG_MAX_BYTES: int = 20 * 1024 * 1024  # 20MB
    LOG_BACKUP_COUNT: int = 50  # Number of backup files to retain

    # ASR Model Configuration
    WS_MAX_BUFFER_SIZE: int = 10 * 16000  # Maximum WebSocket audio buffer size (10 seconds@16kHz)

    FUNASR_AUTOMODEL_KWARGS = {
        "trust_remote_code": False,
        "disable_update": True,
        "disable_pbar": True,
        "disable_log": True,  # Disable FunASR tables output
        "local_files_only": True,  # Force local model usage, disable online download
    }
    ASR_MODELS_CONFIG: str = str(BASE_DIR / "app/services/asr/models.json")
    ASR_ENABLE_REALTIME_PUNC: bool = True  # Enable realtime punctuation model (for intermediate result display)
    VAD_MODEL: str = "damo/speech_fsmn_vad_zh-cn-16k-common-pytorch"
    PUNC_MODEL: str = "iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch"
    PUNC_REALTIME_MODEL: str = (
        "iic/punc_ct-transformer_zh-cn-common-vad_realtime-vocab272727"
    )

    # Streaming ASR Far-field Filter Configuration
    ASR_ENABLE_NEARFIELD_FILTER: bool = True  # Enable far-field sound filtering
    ASR_NEARFIELD_RMS_THRESHOLD: float = 0.01  # RMS energy threshold (lenient mode, suitable for most scenarios)
    # Audio Processing Configuration
    MAX_AUDIO_SIZE: int = 2048 * 1024 * 1024  # 2GB

    # Batch Inference Configuration (GPU True Parallelism)
    ASR_BATCH_SIZE: int = 4  # ASR batch size (number of concurrent inference segments), recommended 2-8

    # Audio Segmentation Configuration
    MAX_SEGMENT_SEC: float = 30.0  # Long audio VAD segmentation threshold (seconds)

    # Runtime Concurrency Configuration (independently controlled by backend)
    QWEN_RUST_CPU_WORKERS: int = 4
    QWEN_RUST_ASR_CONCURRENCY: int = 0
    QWEN_RUST_ALIGN_CONCURRENCY: int = 0
    FUNASR_WORKERS: int = 1

    def __init__(self):
        """Load configuration from environment variables"""
        self._load_from_env()
        self._ensure_directories()

    def _load_from_env(self):
        """Load configuration from environment variables"""
        # Server configuration
        self.HOST = os.getenv("HOST", self.HOST)
        self.PORT = int(os.getenv("PORT", str(self.PORT)))
        self.DEBUG = os.getenv("DEBUG", "false").lower() == "true"

        # Log configuration
        self.LOG_LEVEL = os.getenv("LOG_LEVEL", self.LOG_LEVEL)
        self.LOG_FILE = os.getenv("LOG_FILE", self.LOG_FILE)
        self.LOG_MAX_BYTES = int(os.getenv("LOG_MAX_BYTES", str(self.LOG_MAX_BYTES)))
        self.LOG_BACKUP_COUNT = int(
            os.getenv("LOG_BACKUP_COUNT", str(self.LOG_BACKUP_COUNT))
        )

        # Authentication configuration: empty/blank values treated as unconfigured
        self.API_KEY = (os.getenv("API_KEY") or "").strip() or None

        # Device configuration
        self.DEVICE = os.getenv("DEVICE", self.DEVICE)

        # ASR model configuration
        self.ASR_ENABLE_REALTIME_PUNC = (
            os.getenv("ASR_ENABLE_REALTIME_PUNC", "true").lower() == "true"
        )

        # WebSocket buffer configuration
        self.WS_MAX_BUFFER_SIZE = int(
            os.getenv("WS_MAX_BUFFER_SIZE", str(self.WS_MAX_BUFFER_SIZE))
        )

        # Far-field filter configuration
        self.ASR_ENABLE_NEARFIELD_FILTER = (
            os.getenv("ASR_ENABLE_NEARFIELD_FILTER", "true").lower() == "true"
        )
        self.ASR_NEARFIELD_RMS_THRESHOLD = float(
            os.getenv(
                "ASR_NEARFIELD_RMS_THRESHOLD", str(self.ASR_NEARFIELD_RMS_THRESHOLD)
            )
        )

        # Audio processing configuration
        # Supports simplified format: plain number means MB, or with units (e.g., 2048MB, 2GB)
        max_audio_size_str = os.getenv("MAX_AUDIO_SIZE")
        if max_audio_size_str:
            self.MAX_AUDIO_SIZE = self._parse_size(max_audio_size_str)

        self.ASR_BATCH_SIZE = int(
            os.getenv("ASR_BATCH_SIZE", str(self.ASR_BATCH_SIZE))
        )

        self.MAX_SEGMENT_SEC = float(
            os.getenv("MAX_SEGMENT_SEC", str(self.MAX_SEGMENT_SEC))
        )

        self.QWEN_RUST_CPU_WORKERS = int(
            os.getenv("QWEN_RUST_CPU_WORKERS", str(self.QWEN_RUST_CPU_WORKERS))
        )
        self.QWEN_RUST_ASR_CONCURRENCY = int(
            os.getenv("QWEN_RUST_ASR_CONCURRENCY", str(self.QWEN_RUST_ASR_CONCURRENCY))
        )
        self.QWEN_RUST_ALIGN_CONCURRENCY = int(
            os.getenv("QWEN_RUST_ALIGN_CONCURRENCY", str(self.QWEN_RUST_ALIGN_CONCURRENCY))
        )
        self.FUNASR_WORKERS = int(
            os.getenv("FUNASR_WORKERS", str(self.FUNASR_WORKERS))
        )

    def _parse_size(self, size_str: str) -> int:
        """Parse size string with units

        Supported formats:
        - Plain number: treated as MB (e.g., 2048 = 2048MB = 2147483648 bytes)
        - With units: e.g., 2GB, 2048MB, 1.5GB
        """
        size_str = size_str.strip().upper()

        # If plain number, treat as MB
        if size_str.isdigit():
            return int(size_str) * 1024 * 1024

        # Process with units
        if size_str.endswith('GB'):
            return int(float(size_str[:-2]) * 1024 * 1024 * 1024)
        elif size_str.endswith('MB'):
            return int(float(size_str[:-2]) * 1024 * 1024)
        elif size_str.endswith('KB'):
            return int(float(size_str[:-2]) * 1024)
        else:
            # Default to bytes
            return int(size_str)

    def _ensure_directories(self):
        """Ensure required directories exist"""
        os.makedirs(self.TEMP_DIR, exist_ok=True)

    @property
    def models_config_path(self) -> str:
        """Get full path to model configuration file"""
        return str(self.BASE_DIR / self.ASR_MODELS_CONFIG)

    @property
    def docs_url(self) -> Optional[str]:
        """Get documentation URL"""
        return "/docs"

    @property
    def redoc_url(self) -> Optional[str]:
        """Get ReDoc URL"""
        return "/redoc"


# Global configuration instance
settings = Settings()
