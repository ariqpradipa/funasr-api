# -*- coding: utf-8 -*-
"""FunASR realtime engine for Paraformer websocket recognition."""

import logging
from typing import Optional, Dict, Any, NoReturn
from funasr import AutoModel

from app.core.config import settings
from app.core.exceptions import DefaultServerErrorException
from app.infrastructure import resolve_model_path
from app.services.asr.engines.base import RealTimeASREngine, ASRRawResult

logger = logging.getLogger(__name__)


class FunASREngine(RealTimeASREngine):
    """FunASR realtime-only engine used by websocket protocols."""

    OFFLINE_DISABLED_MESSAGE = "paraformer-large only supports realtime websocket recognition"

    def __init__(
        self,
        realtime_model_path: Optional[str] = None,
        device: str = "auto",
    ):
        self.realtime_model: Optional[AutoModel] = None
        self._device: str = self._detect_device(device)
        self.realtime_model_path = realtime_model_path
        self._load_realtime_model()

    def _load_realtime_model(self) -> None:
        """Load the realtime Paraformer model."""
        try:
            if not self.realtime_model_path:
                raise DefaultServerErrorException("No realtime model path provided")
            resolved_model_path = resolve_model_path(self.realtime_model_path)
            logger.info(f"Loading realtime FunASR model: {resolved_model_path}")

            model_kwargs = {
                "model": resolved_model_path,
                "device": self._device,
                **settings.FUNASR_AUTOMODEL_KWARGS,
            }

            self.realtime_model = AutoModel(**model_kwargs)
            logger.info("Realtime FunASR model loaded successfully (PUNC will use global instance on demand)")

        except Exception as e:
            raise DefaultServerErrorException(f"Realtime FunASR model load failed: {str(e)}")

    def _raise_offline_disabled(self) -> NoReturn:
        raise DefaultServerErrorException(self.OFFLINE_DISABLED_MESSAGE)

    def transcribe_file(
        self,
        audio_path: str,
        hotwords: str = "",
        enable_punctuation: bool = False,
        enable_itn: bool = False,
        enable_vad: bool = False,
        sample_rate: int = 16000,
        language: Optional[str] = None,
        task_id: Optional[str] = None,
    ) -> str:
        _ = (audio_path, hotwords, enable_punctuation, enable_itn, enable_vad, sample_rate, language, task_id)
        self._raise_offline_disabled()

    def transcribe_file_with_vad(
        self,
        audio_path: str,
        hotwords: str = "",
        enable_punctuation: bool = True,
        enable_itn: bool = True,
        sample_rate: int = 16000,
        **kwargs,
    ) -> ASRRawResult:
        _ = (audio_path, hotwords, enable_punctuation, enable_itn, sample_rate, kwargs)
        self._raise_offline_disabled()

    def transcribe_websocket(
        self,
        audio_chunk: bytes,
        cache: Optional[Dict] = None,
        is_final: bool = False,
        **kwargs: Any,
    ) -> str:
        """This engine is routed through websocket_asr.py, not through generic engine calls."""
        _ = (audio_chunk, cache, is_final, kwargs)
        raise DefaultServerErrorException(
            "FunASR realtime websocket is handled by websocket_asr.py, not by FunASREngine.transcribe_websocket"
        )

    def is_model_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.realtime_model is not None

    @property
    def device(self) -> str:
        """Get device information."""
        return self._device

    @property
    def model_id(self) -> str:
        """Get model ID."""
        return "paraformer-realtime"


# Auto-register FunASR engine (explicitly triggered by manager.py)
def _register_funasr_engine(register_func, _declared_entry_cls):
    """Register FunASR engine to engine registry.
    
    Args:
        register_func: register_engine function
        declared_entry_cls: DeclaredEntryConfig class
    """
    from app.core.config import settings

    def _create_funasr_engine(config) -> "FunASREngine":
        return FunASREngine(
            realtime_model_path=config.models.get("realtime"),
            device=settings.DEVICE,
        )

    register_func("funasr", _create_funasr_engine)
