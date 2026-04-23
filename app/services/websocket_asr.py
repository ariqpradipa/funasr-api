# -*- coding: utf-8 -*-
"""
WebSocket ASR Service - Alibaba Cloud Real-time Speech Recognition Protocol Implementation

This service implements the Alibaba Cloud WebSocket real-time speech recognition protocol,
using FunASR open-source models as a replacement for the official Alibaba Cloud API.

[Important Limitations]
Due to limitations in FunASR open-source models, the following fields are not implemented:
- words field: Word-level timestamp information
- confidence field: Confidence scores for recognition results

[VAD and Sentence Boundary Detection Mechanism]
1. VAD mechanism: Relies entirely on FunASR model's built-in VAD capabilities
2. SentenceBegin trigger: When first non-empty recognition result is received
3. SentenceEnd trigger:
   - N consecutive empty recognition results (based on max_sentence_silence parameter)
   - Silence frame received (only during active sentence recognition)
   - StopTranscription command received
4. Intermediate result deduplication: Automatically removes duplicate text from FunASR streaming recognition
5. Cache flush: Forces model cache flush on sentence end to ensure complete content retrieval
6. TranscriptionResultChanged result: Returns cumulative complete text from sentence start to current position (deduplicated concatenation)

[Punctuation Restoration Mechanism]
1. Streaming recognition intermediate results:
   - When ASR_ENABLE_REALTIME_PUNC=True: Uses realtime punctuation model to add intra-sentence punctuation (commas, etc.)
   - When ASR_ENABLE_REALTIME_PUNC=False (default): No punctuation added to intermediate results
2. On sentence end: Always uses offline punctuation model to add complete punctuation (including sentence-final punctuation) to unpunctuated text
3. Dual-track processing: Maintains both punctuated version (for display) and unpunctuated version (for final punctuation restoration)
"""

import json
import logging
import numpy as np
import soundfile as sf
import io
from typing import Optional, Dict, TYPE_CHECKING, cast
from enum import IntEnum

from fastapi import WebSocketDisconnect

if TYPE_CHECKING:
    from .asr.engines import FunASREngine, BaseASREngine

from ..core.config import settings
from ..core.executor import run_sync
from ..core.security import validate_websocket_token
from ..utils.text_processing import apply_itn_to_text
from ..utils.audio_filter import is_nearfield_voice
from ..models.websocket_asr import (
    AliyunASRWSHeader,
    AliyunASRNamespace,
    AliyunASRMessageName,
    AliyunASRStatus,
)
from .asr.runtime import RuntimeEngineLease, get_runtime_router
from .asr.engines import (
    get_global_punc_model,
    get_global_punc_realtime_model,
    get_punc_inference_lock,
    get_punc_realtime_inference_lock,
)

logger = logging.getLogger(__name__)


class ConnectionState(IntEnum):
    """Connection state"""

    READY = 1
    STARTED = 2
    COMPLETED = 3


class AliyunWebSocketASRService:
    """Alibaba Cloud WebSocket real-time ASR service"""

    def __init__(self):
        self.asr_engine = None
        self.engine_lease: Optional[RuntimeEngineLease] = None

    async def cleanup(self):
        """Clean up resources"""
        try:
            if self.engine_lease is not None:
                await self.engine_lease.close()
                self.engine_lease = None
            if self.asr_engine is not None:
                self.asr_engine = None
                logger.info("WebSocket ASR engine resources cleaned up")
        except Exception as e:
            logger.warning(f"Exception cleaning up WebSocket ASR resources: {e}")

    def _ensure_asr_engine(self) -> "BaseASREngine":
        """Ensure ASR engine is loaded"""
        assert self.asr_engine is not None, "ASR engine initialization failed"
        return self.asr_engine

    async def handle_connection(self, websocket, task_id: str):
        """Handle WebSocket connection"""
        state = ConnectionState.READY
        session_id = f"session_{task_id}"
        transcription_params = None
        audio_cache = {}
        sentence_index = 0
        audio_time = 0
        sentence_active = False
        sentence_start_time = 0
        last_sentence_text = ""
        sentence_texts = []
        sentence_texts_raw = []
        empty_result_count = 0
        audio_buffer = np.array([], dtype=np.float32)  # Audio buffer for accumulating complete chunks
        max_buffer_size = settings.WS_MAX_BUFFER_SIZE  # Maximum buffer size (in samples)

        logger.info(f"[{task_id}] WebSocket ASR connection started")

        try:
            result, message = validate_websocket_token(websocket, task_id)
            if not result:
                await self._send_task_failed(websocket, task_id, message)
                return

            self.engine_lease = await get_runtime_router().acquire_engine("paraformer-large")
            self.asr_engine = self.engine_lease.engine
            if not self.asr_engine.supports_realtime:
                raise Exception("Current ASR engine does not support real-time recognition")
            logger.info("WebSocket ASR engine: using paraformer-large")

            while True:
                message = await websocket.receive()

                if "text" in message:
                    try:
                        data = json.loads(message["text"])
                        logger.debug(
                            f"[{task_id}] Received message: {data.get('header', {}).get('name', '')}"
                        )

                        header = data.get("header", {})
                        message_name = header.get("name", "")
                        message_task_id = header.get("task_id", "")
                        namespace = header.get("namespace", "")

                        if namespace != AliyunASRNamespace.SPEECH_TRANSCRIBER:
                            await self._send_task_failed(
                                websocket, task_id, "Invalid namespace"
                            )
                            continue

                        if message_name == AliyunASRMessageName.START_TRANSCRIPTION:
                            if state == ConnectionState.READY:
                                transcription_params = self._parse_start_transcription(
                                    data, task_id
                                )
                                if transcription_params:
                                    task_id = message_task_id or task_id
                                    await self._send_transcription_started(
                                        websocket, task_id, session_id
                                    )
                                    state = ConnectionState.STARTED
                                    sentence_index = 0
                                    audio_time = 0
                                    sentence_active = False
                                    sentence_start_time = 0
                                    last_sentence_text = ""
                                    sentence_texts = []
                                    sentence_texts_raw = []
                                    empty_result_count = 0
                                else:
                                    await self._send_task_failed(
                                        websocket,
                                        task_id,
                                        "Invalid StartTranscription parameters",
                                    )
                            else:
                                await self._send_task_failed(
                                    websocket, task_id, "Connection already started"
                                )

                        elif message_name == AliyunASRMessageName.STOP_TRANSCRIPTION:
                            if state == ConnectionState.STARTED:
                                if message_task_id != task_id:
                                    await self._send_task_failed(
                                        websocket, task_id, "Task ID not match"
                                    )
                                    continue

                                # Ensure transcription_params is set
                                if not transcription_params:
                                    await self._send_task_failed(
                                        websocket, task_id, "StartTranscription not received"
                                    )
                                    continue

                                # If there's an incomplete sentence, end it directly
                                if sentence_active and sentence_texts_raw:
                                    sentence_index += 1
                                    full_sentence_text = "".join(sentence_texts_raw)

                                    if transcription_params.get(
                                        "enable_punctuation_prediction", True
                                    ):
                                        full_sentence_text = await self._apply_final_punctuation_to_sentence(
                                            full_sentence_text, task_id
                                        )

                                    await self._send_sentence_end(
                                        websocket,
                                        task_id,
                                        sentence_index,
                                        audio_time,
                                        full_sentence_text,
                                        sentence_start_time,
                                        enable_itn=transcription_params.get(
                                            "enable_inverse_text_normalization", True
                                        ),
                                    )

                                await self._send_transcription_completed(
                                    websocket, task_id
                                )
                                state = ConnectionState.COMPLETED
                                logger.info(f"[{task_id}] Recognition completed")
                                break
                            else:
                                await self._send_task_failed(
                                    websocket, task_id, "Connection not started"
                                )
                        else:
                            await self._send_task_failed(
                                websocket,
                                task_id,
                                f"Invalid message name: {message_name}",
                            )

                    except json.JSONDecodeError as e:
                        logger.error(f"[{task_id}] JSON parse error: {e}")
                        await self._send_task_failed(
                            websocket, task_id, f"Message Not Json: {message}"
                        )
                    except WebSocketDisconnect:
                        # Client disconnected, re-raise to outer handler
                        logger.debug(f"[{task_id}] Client disconnected while processing message")
                        raise
                    except Exception as e:
                        logger.error(f"[{task_id}] Message processing exception: {e}")
                        await self._send_task_failed(websocket, task_id, str(e))
                        break

                elif "bytes" in message:
                    if state == ConnectionState.STARTED:
                        audio_bytes = message["bytes"]

                        if not transcription_params:
                            await self._send_task_failed(
                                websocket, task_id, "StartTranscription not received"
                            )
                            continue

                        try:
                            # Append received audio to buffer
                            audio_format = transcription_params.get("format", "pcm")
                            sample_rate = transcription_params.get("sample_rate", 16000)
                            incoming_audio = self._convert_audio_bytes_to_array(
                                audio_bytes, audio_format, sample_rate, task_id
                            )

                            # Check buffer size limit
                            if len(audio_buffer) + len(incoming_audio) > max_buffer_size:
                                # Buffer exceeds limit, discard old data (keep most recent audio)
                                excess_samples = len(audio_buffer) + len(incoming_audio) - max_buffer_size
                                if excess_samples >= len(audio_buffer):
                                    # New data already exceeds limit, keep only the latest max_buffer_size samples
                                    logger.warning(
                                        f"[{task_id}] WebSocket audio buffer exceeded limit ({max_buffer_size} samples), "
                                        f"discarding all old data"
                                    )
                                    audio_buffer = np.array([], dtype=np.float32)
                                else:
                                    # Discard old data, keep most recent audio
                                    logger.warning(
                                        f"[{task_id}] WebSocket audio buffer exceeded limit, discarding {excess_samples} samples of old data"
                                    )
                                    audio_buffer = audio_buffer[excess_samples:]

                            audio_buffer = np.concatenate([audio_buffer, incoming_audio])

                            # Sampled logging: log every 10th message to avoid high-frequency logs
                            if hasattr(self, '_audio_receive_counter'):
                                self._audio_receive_counter += 1
                            else:
                                self._audio_receive_counter = 1
                            if self._audio_receive_counter % 10 == 1:
                                logger.debug(
                                    f"[{task_id}] Received audio {len(incoming_audio)} samples, "
                                    f"buffer total {len(audio_buffer)} samples"
                                )

                            # Define standard chunk sizes (multiple values for different chunk_stride values)
                            # 3840 samples = 240ms @ 16kHz (chunk_stride=4, low latency)
                            # 9600 samples = 600ms @ 16kHz (chunk_stride=10, high accuracy)
                            standard_chunk_sizes = [3840, 9600]

                            # Select the best-fitting chunk_size based on current buffer size
                            # Strategy: choose the largest chunk that can be fully processed, minimizing buffer residue
                            selected_chunk_size = None
                            for chunk_size in sorted(standard_chunk_sizes, reverse=True):
                                if len(audio_buffer) >= chunk_size:
                                    selected_chunk_size = chunk_size
                                    break

                            # If buffer is smaller than minimum chunk, skip processing (no log to avoid high-frequency noise)
                            if selected_chunk_size is None:
                                continue

                                # Process all complete chunks in the buffer
                            while len(audio_buffer) >= selected_chunk_size:
                                chunk_start_time = audio_time

                                # Extract standard-sized chunk
                                audio_chunk = audio_buffer[:selected_chunk_size]
                                audio_buffer = audio_buffer[selected_chunk_size:]

                                # ========== Far-field voice filtering ==========
                                # Dynamic threshold: lower threshold when sentence is active to avoid dropping frames due to mid-sentence volume fluctuation
                                effective_rms_threshold = settings.ASR_NEARFIELD_RMS_THRESHOLD
                                if sentence_active:
                                    # Sentence in progress, lower threshold to tolerate volume fluctuation
                                    effective_rms_threshold = settings.ASR_NEARFIELD_RMS_THRESHOLD * 0.6

                                is_nearfield, filter_metrics = is_nearfield_voice(
                                    audio_chunk,
                                    sample_rate=sample_rate,
                                    rms_threshold=effective_rms_threshold,
                                    enable_filter=settings.ASR_ENABLE_NEARFIELD_FILTER,
                                )

                                # Determine whether to send audio to ASR processing
                                if not is_nearfield:
                                    # Far-field voice: skip ASR, but if there's an active sentence, continue counting to trigger sentence end
                                    if logger.isEnabledFor(logging.DEBUG):
                                        logger.debug(
                                            f"[{task_id}] Far-field voice filtered - "
                                            f"RMS: {filter_metrics['rms_energy']:.6f} (threshold: {effective_rms_threshold:.6f})"
                                        )

                                    # Update audio time
                                    chunk_duration_ms = int(len(audio_chunk) / sample_rate * 1000)
                                    audio_time += chunk_duration_ms

                                    # If there's an active sentence, treat far-field audio as empty result for counting
                                    if sentence_active:
                                        result_text = ""
                                        result_text_raw = ""
                                        is_sentence_end = False
                                        is_silence_frame = False
                                        # Do not skip, continue to subsequent sentence-end judgment
                                    else:
                                        # No active sentence, skip directly
                                        continue

                                else:
                                    # Near-field voice, send to ASR processing normally
                                    if logger.isEnabledFor(logging.DEBUG) and filter_metrics.get('enabled', True):
                                        logger.debug(
                                            f"[{task_id}] Near-field voice detection passed - "
                                            f"RMS: {filter_metrics['rms_energy']:.6f} (threshold: {effective_rms_threshold:.6f})"
                                        )

                                    # Convert float32 array to PCM bytes (int16)
                                    audio_chunk_int16 = (audio_chunk * 32768.0).astype(np.int16)
                                    audio_bytes_chunk = audio_chunk_int16.tobytes()

                                    (
                                        result_text,
                                        result_text_raw,
                                        is_sentence_end,
                                        is_silence_frame,
                                        audio_cache,
                                        audio_time,
                                    ) = await self._process_audio_chunk(
                                        audio_bytes_chunk,
                                        audio_cache,
                                        transcription_params,
                                        audio_time,
                                        task_id,
                                        is_final=False,
                                    )
                                # ========== End far-field filtering ==========

                                max_empty_count = max(
                                    3,
                                    (
                                        transcription_params.get(
                                            "max_sentence_silence", 800
                                        )
                                        * 2
                                    )
                                    // 600,
                                )

                                if not result_text:
                                    empty_result_count += 1
                                    if (
                                        sentence_active
                                        and empty_result_count >= max_empty_count
                                    ):
                                        is_sentence_end = True
                                        logger.debug(
                                            f"[{task_id}] Consecutive empty results, triggering sentence end"
                                        )
                                else:
                                    empty_result_count = 0

                                # Silence frame detected and sentence is active, trigger SentenceEnd
                                if (
                                    is_silence_frame
                                    and sentence_active
                                    and sentence_texts_raw
                                ):
                                    is_sentence_end = True
                                    logger.debug(f"[{task_id}] Silence frame detected, triggering sentence end")

                                if is_sentence_end and sentence_active:
                                    (
                                        _,
                                        flush_result_text_raw,
                                        _,
                                        _,
                                        audio_cache,
                                        audio_time,
                                    ) = await self._process_audio_chunk(
                                        b"",
                                        audio_cache,
                                        transcription_params,
                                        audio_time,
                                        task_id,
                                        is_final=True,
                                    )

                                    if flush_result_text_raw:
                                        if (
                                            not sentence_texts_raw
                                            or flush_result_text_raw
                                            != sentence_texts_raw[-1]
                                        ):
                                            sentence_texts_raw.append(flush_result_text_raw)

                                    sentence_index += 1
                                    sentence_duration = audio_time - sentence_start_time
                                    full_sentence_text = "".join(sentence_texts_raw)

                                    if transcription_params.get(
                                        "enable_punctuation_prediction", True
                                    ):
                                        full_sentence_text = (
                                            await self._apply_final_punctuation_to_sentence(
                                                full_sentence_text, task_id
                                            )
                                        )

                                    logger.debug(
                                        f"[{task_id}] Sentence end #{sentence_index}: '{full_sentence_text}' "
                                        f"({sentence_duration}ms)"
                                    )
                                    await self._send_sentence_end(
                                        websocket,
                                        task_id,
                                        sentence_index,
                                        audio_time,
                                        full_sentence_text,
                                        sentence_start_time,
                                        enable_itn=transcription_params.get(
                                            "enable_inverse_text_normalization", True
                                        ),
                                    )
                                    sentence_active = False
                                    sentence_start_time = 0
                                    last_sentence_text = ""
                                    sentence_texts = []
                                    sentence_texts_raw = []
                                    empty_result_count = 0
                                    audio_cache = {}
                                elif result_text:
                                    if result_text != last_sentence_text:
                                        last_sentence_text = result_text
                                        if (
                                            not sentence_texts
                                            or result_text != sentence_texts[-1]
                                        ):
                                            sentence_texts.append(result_text)
                                        if (
                                            not sentence_texts_raw
                                            or result_text_raw != sentence_texts_raw[-1]
                                        ):
                                            sentence_texts_raw.append(result_text_raw)

                                        if not sentence_active:
                                            sentence_active = True
                                            sentence_start_time = chunk_start_time
                                            sentence_texts = [result_text]
                                            sentence_texts_raw = [result_text_raw]
                                            empty_result_count = 0
                                            logger.debug(
                                                f"[{task_id}] Sentence begin #{sentence_index + 1}"
                                            )
                                            await self._send_sentence_begin(
                                                websocket,
                                                task_id,
                                                sentence_index + 1,
                                                sentence_start_time,
                                            )

                                        if transcription_params.get(
                                            "enable_intermediate_result", True
                                        ):
                                            # Send current sentence's accumulated complete text (deduplicated concatenation)
                                            accumulated_text = "".join(sentence_texts)
                                            await self._send_transcription_result_changed(
                                                websocket,
                                                task_id,
                                                sentence_index + 1,
                                                audio_time,
                                                accumulated_text,
                                            )

                        except WebSocketDisconnect:
                            # Client disconnected, re-raise to outer handler
                            logger.debug(f"[{task_id}] Client disconnected during audio processing")
                            raise
                        except Exception as e:
                            logger.error(f"[{task_id}] Audio processing exception: {e}")
                            await self._send_task_failed(
                                websocket, task_id, f"Audio processing failed: {str(e)}"
                            )
                    else:
                        await self._send_task_failed(
                            websocket, task_id, "Connection not started"
                        )

        except WebSocketDisconnect:
            logger.warning(f"[{task_id}] Client actively disconnected WebSocket connection")
        except Exception as e:
            # Check if this is a WebSocket connection-related exception
            error_msg = str(e)
            if (
                "Cannot call \"receive\" once a disconnect message has been received" in error_msg
                or "WebSocket is not connected" in error_msg
                or "Need to call \"accept\" first" in error_msg
            ):
                logger.warning(f"[{task_id}] WebSocket connection already disconnected: {e}")
            else:
                logger.error(f"[{task_id}] WebSocket ASR connection processing exception: {e}")
                try:
                    await self._send_task_failed(websocket, task_id, str(e))
                except:
                    pass

    def _parse_start_transcription(self, data: dict, task_id: str) -> Optional[dict]:
        """Parse StartTranscription message parameters"""
        try:
            payload = data.get("payload", {})

            params = {
                "format": payload.get("format", "pcm"),
                "sample_rate": payload.get("sample_rate", 16000),
                "enable_intermediate_result": payload.get(
                    "enable_intermediate_result", True
                ),
                "enable_punctuation_prediction": payload.get(
                    "enable_punctuation_prediction", True
                ),
                "enable_inverse_text_normalization": payload.get(
                    "enable_inverse_text_normalization", True
                ),
                "max_sentence_silence": payload.get("max_sentence_silence", 800),
                "enable_words": payload.get("enable_words", False),
            }

            logger.info(f"[{task_id}] StartTranscription parameters parsed successfully: {params}")
            return params

        except Exception as e:
            logger.error(f"[{task_id}] Failed to parse StartTranscription: {e}")
            return None

    def _is_silence_frame(
        self, audio_array: np.ndarray, threshold: float = 0.001
    ) -> bool:
        """Detect whether an audio frame is silence (optimized version)

        Args:
            audio_array: Audio data array (float32, range -1.0 to 1.0)
            threshold: Silence threshold, values below this are considered silence

        Returns:
            True if silence frame, False if valid speech
        """
        if len(audio_array) == 0:
            return True

        # Use faster max amplitude detection to avoid computing RMS
        max_amplitude = np.max(np.abs(audio_array))

        # If max amplitude is very low, directly classify as silence, no further computation needed
        return max_amplitude < threshold * 2

    @staticmethod
    def _should_apply_realtime_punc(text: str) -> bool:
        """Realtime PUNC currently uses a Chinese punctuation model."""
        return any("\u4e00" <= char <= "\u9fff" for char in text)

    async def _process_audio_chunk(
        self,
        audio_bytes: bytes,
        cache: Dict,
        params: dict,
        current_audio_time: int,
        task_id: str,
        is_final: bool = False,
    ) -> tuple[str, str, bool, bool, Dict, int]:
        """Process audio chunk, returns punctuated text, raw text, sentence end flag, silence flag, cache, audio time"""
        try:
            asr_engine = self._ensure_asr_engine()

            audio_format = params.get("format", "pcm").lower()
            sample_rate_value = params.get("sample_rate", 16000)
            if isinstance(sample_rate_value, (list, tuple)):
                sample_rate_value = sample_rate_value[0] if sample_rate_value else 16000
            if isinstance(sample_rate_value, str):
                sample_rate_value = sample_rate_value.strip()
                if sample_rate_value.isdigit():
                    sample_rate_value = int(sample_rate_value)
                else:
                    raise Exception(f"Invalid sample rate parameter: {sample_rate_value}")
            try:
                sample_rate = int(sample_rate_value)
            except (TypeError, ValueError):
                raise Exception(f"Invalid sample rate type: {sample_rate_value}")

            if audio_format == "pcm":
                audio_array = (
                    np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
                    / 32768.0
                )
            elif audio_format == "wav":
                audio_io = io.BytesIO(audio_bytes)
                audio_array, sr = sf.read(audio_io)
                if sr != sample_rate:
                    logger.warning(f"WAV sample rate {sr} does not match configured {sample_rate}")
            else:
                raise Exception(f"Unsupported audio format: {audio_format}")

            audio_array = np.asarray(audio_array, dtype=np.float32)

            chunk_duration_ms = int(len(audio_array) / sample_rate * 1000)
            new_audio_time = current_audio_time + chunk_duration_ms

            # Calculate audio energy for debugging
            max_amplitude = np.max(np.abs(audio_array)) if len(audio_array) > 0 else 0
            mean_amplitude = np.mean(np.abs(audio_array)) if len(audio_array) > 0 else 0
            logger.debug(
                f"[{task_id}] Audio chunk info: samples={len(audio_array)}, "
                f"duration={chunk_duration_ms}ms, max={max_amplitude:.4f}, mean={mean_amplitude:.6f}"
            )

            # Only detect silence frames when audio chunk is large enough (>=400ms) to avoid added latency from checking small chunks
            # Silence frame detection is mainly for actively ending sentences, no need to check every small chunk
            is_silence = False
            if chunk_duration_ms >= 400:
                is_silence = self._is_silence_frame(audio_array)
                logger.debug(f"[{task_id}] Silence frame detection: is_silence={is_silence}")

            # Adaptively adjust chunk_size based on actual audio sample count
            # chunk_stride = chunk_size[1], FunASR expects: samples ≈ chunk_stride * 960
            # Supported standard chunk_stride: 4 (3840 samples, 240ms), 10 (9600 samples, 600ms)
            num_samples = len(audio_array)

            # Calculate the closest chunk_stride
            if num_samples == 3840:
                chunk_stride = 4
            elif num_samples == 9600:
                chunk_stride = 10
            else:
                # Auto-select the closest standard stride
                chunk_stride = round(num_samples / 960)
                chunk_stride = max(4, min(chunk_stride, 10))  # Clamp between 4-10

            chunk_size = [0, chunk_stride, 5]
            encoder_chunk_look_back = 4
            decoder_chunk_look_back = 1

            logger.debug(
                f"[{task_id}] Using chunk_size={chunk_size} (samples={num_samples}, "
                f"stride={chunk_stride}, expected={chunk_stride * 960})"
            )

            # Use thread pool for model inference to avoid blocking the event loop
            # Cast asr_engine to FunASREngine to access realtime_model
            funasr_engine = cast("FunASREngine", asr_engine)
            realtime_model = funasr_engine.realtime_model
            if realtime_model is None:
                raise Exception("Realtime model not loaded")
            # Main ASR inference with global lock to prevent crosstalk across concurrent connections
            result = await run_sync(
                realtime_model.generate,
                input=audio_array,
                cache=cache,
                is_final=is_final,
                chunk_size=chunk_size,
                encoder_chunk_look_back=encoder_chunk_look_back,
                decoder_chunk_look_back=decoder_chunk_look_back,
            )

            logger.debug(f"[{task_id}] ASR model returned result: {result}")

            result_text_raw = ""
            result_text_with_punc = ""
            is_sentence_end = False

            if result and len(result) > 0:
                result_text_raw = result[0].get("text", "").strip()
                result_text_with_punc = result_text_raw

                # If realtime punctuation is enabled and user requested punctuation, apply realtime punctuation restoration (for intermediate results display only)
                if (
                    result_text_raw
                    and settings.ASR_ENABLE_REALTIME_PUNC
                    and params.get("enable_punctuation_prediction", True)
                    and not params.get("_disable_realtime_punc", False)
                    and self._should_apply_realtime_punc(result_text_raw)
                ):
                    try:
                        punc_realtime_model = get_global_punc_realtime_model(
                            asr_engine.device
                        )
                        if punc_realtime_model:
                            def _apply_realtime_punc():
                                with get_punc_realtime_inference_lock():
                                    return punc_realtime_model.generate(
                                        input=result_text_raw,
                                        cache={},
                                    )

                            punc_result = await run_sync(_apply_realtime_punc)
                            if punc_result and len(punc_result) > 0:
                                result_text_with_punc = (
                                    punc_result[0].get("text", result_text_raw).strip()
                                )
                    except Exception as e:
                        params["_disable_realtime_punc"] = True
                        logger.warning(f"[{task_id}] Realtime punctuation restoration failed: {e}")

                # Commented out: sentence-ending punctuation triggering sentence end logic to avoid conflicting with silence frame detection
                # if result_text_with_punc and self._is_sentence_boundary(
                #     result_text_with_punc
                # ):
                #     is_sentence_end = True

            if result_text_with_punc:
                logger.debug(f"[{task_id}] Recognition: '{result_text_with_punc}'")

            return (
                result_text_with_punc,
                result_text_raw,
                is_sentence_end,
                is_silence,
                cache,
                new_audio_time,
            )

        except Exception as e:
            logger.exception(f"[{task_id}] Audio chunk processing failed: {e}")
            raise e

    async def _apply_final_punctuation_to_sentence(
        self, text: str, task_id: str
    ) -> str:
        """Apply final punctuation restoration to a complete sentence (using offline punctuation model to add complete punctuation including sentence-final punctuation)"""
        if not text:
            return text

        try:
            asr_engine = self._ensure_asr_engine()
            punc_model = get_global_punc_model(asr_engine.device)

            if punc_model is None:
                logger.info(f"[{task_id}] Punctuation model not loaded, returning original text")
                return text

            logger.debug(f"[{task_id}] Applying punctuation restoration: '{text}'")
            def _apply_final_punc():
                with get_punc_inference_lock():
                    return punc_model.generate(input=text, cache={})

            result = await run_sync(_apply_final_punc)

            if result and len(result) > 0:
                punctuated_text = result[0].get("text", text).strip()
                logger.debug(f"[{task_id}] Punctuation restoration result: '{punctuated_text}'")
                return punctuated_text
            else:
                return text

        except Exception as e:
            logger.warning(f"[{task_id}] Punctuation restoration failed: {e}")
            return text

    def _is_sentence_boundary(self, text: str) -> bool:
        """Determine whether text is a sentence boundary (contains sentence-ending punctuation)"""
        if not text:
            return False
        sentence_endings = ["。", "！", "？", ".", "!", "?", "…"]
        return any(text.endswith(ending) for ending in sentence_endings)

    def _convert_audio_bytes_to_array(
        self, audio_bytes: bytes, audio_format: str, sample_rate: int, task_id: str
    ) -> np.ndarray:
        """Convert audio bytes to numpy array

        Args:
            audio_bytes: Audio byte data
            audio_format: Audio format (pcm or wav)
            sample_rate: Sample rate
            task_id: Task ID

        Returns:
            float32 numpy array, range -1.0 to 1.0
        """
        if audio_format == "pcm":
            audio_array = (
                np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
                / 32768.0
            )
        elif audio_format == "wav":
            audio_io = io.BytesIO(audio_bytes)
            audio_array, sr = sf.read(audio_io)
            if sr != sample_rate:
                logger.warning(f"[{task_id}] WAV sample rate {sr} does not match configured {sample_rate}")
        else:
            raise Exception(f"Unsupported audio format: {audio_format}")

        return np.asarray(audio_array, dtype=np.float32)

    async def _send_transcription_started(
        self, websocket, task_id: str, session_id: str
    ):
        """Send TranscriptionStarted response"""
        response = {
            "header": {
                "message_id": AliyunASRWSHeader.generate_message_id(),
                "task_id": task_id,
                "namespace": AliyunASRNamespace.SPEECH_TRANSCRIBER,
                "name": AliyunASRMessageName.TRANSCRIPTION_STARTED,
                "status": AliyunASRStatus.SUCCESS,
                "status_message": "GATEWAY|SUCCESS|Success.",
            },
            "payload": {
                "session_id": session_id,
            },
        }
        try:
            await websocket.send_text(json.dumps(response, ensure_ascii=False))
        except Exception as e:
            logger.debug(f"[{task_id}] Failed to send TranscriptionStarted, client may have disconnected: {e}")
            raise WebSocketDisconnect()

    async def _send_sentence_begin(
        self, websocket, task_id: str, index: int, time: int
    ):
        """Send SentenceBegin response"""
        response = {
            "header": {
                "message_id": AliyunASRWSHeader.generate_message_id(),
                "task_id": task_id,
                "namespace": AliyunASRNamespace.SPEECH_TRANSCRIBER,
                "name": AliyunASRMessageName.SENTENCE_BEGIN,
                "status": AliyunASRStatus.SUCCESS,
                "status_message": "GATEWAY|SUCCESS|Success.",
            },
            "payload": {
                "index": index,
                "time": time,
            },
        }
        try:
            await websocket.send_text(json.dumps(response, ensure_ascii=False))
        except Exception as e:
            logger.debug(f"[{task_id}] Failed to send SentenceBegin, client may have disconnected: {e}")
            raise WebSocketDisconnect()

    async def _send_transcription_result_changed(
        self, websocket, task_id: str, index: int, time: int, result: str
    ):
        """Send TranscriptionResultChanged response (intermediate result)"""
        response = {
            "header": {
                "message_id": AliyunASRWSHeader.generate_message_id(),
                "task_id": task_id,
                "namespace": AliyunASRNamespace.SPEECH_TRANSCRIBER,
                "name": AliyunASRMessageName.TRANSCRIPTION_RESULT_CHANGED,
                "status": AliyunASRStatus.SUCCESS,
                "status_message": "GATEWAY|SUCCESS|Success.",
            },
            "payload": {
                "index": index,
                "time": time,
                "result": result,
            },
        }
        try:
            await websocket.send_text(json.dumps(response, ensure_ascii=False))
        except Exception as e:
            logger.debug(f"[{task_id}] Failed to send TranscriptionResultChanged, client may have disconnected: {e}")
            raise WebSocketDisconnect()

    async def _send_sentence_end(
        self,
        websocket,
        task_id: str,
        index: int,
        time: int,
        result: str,
        begin_time: int = 0,
        enable_itn: bool = False,
    ):
        """Send SentenceEnd response"""
        if enable_itn and result:
            logger.debug(f"[{task_id}] Applying ITN: {result}")
            result = apply_itn_to_text(result)
            logger.debug(f"[{task_id}] ITN result: {result}")

        response = {
            "header": {
                "message_id": AliyunASRWSHeader.generate_message_id(),
                "task_id": task_id,
                "namespace": AliyunASRNamespace.SPEECH_TRANSCRIBER,
                "name": AliyunASRMessageName.SENTENCE_END,
                "status": AliyunASRStatus.SUCCESS,
                "status_message": "GATEWAY|SUCCESS|Success.",
            },
            "payload": {
                "index": index,
                "time": time,
                "result": result,
                "begin_time": begin_time,
            },
        }
        try:
            await websocket.send_text(json.dumps(response, ensure_ascii=False))
        except Exception as e:
            logger.debug(f"[{task_id}] Failed to send SentenceEnd, client may have disconnected: {e}")
            raise WebSocketDisconnect()

    async def _send_transcription_completed(self, websocket, task_id: str):
        """Send TranscriptionCompleted response"""
        response = {
            "header": {
                "message_id": AliyunASRWSHeader.generate_message_id(),
                "task_id": task_id,
                "namespace": AliyunASRNamespace.SPEECH_TRANSCRIBER,
                "name": AliyunASRMessageName.TRANSCRIPTION_COMPLETED,
                "status": AliyunASRStatus.SUCCESS,
                "status_message": "GATEWAY|SUCCESS|Success.",
            },
        }
        try:
            await websocket.send_text(json.dumps(response, ensure_ascii=False))
        except Exception as e:
            logger.debug(f"[{task_id}] Failed to send TranscriptionCompleted, client may have disconnected: {e}")
            raise WebSocketDisconnect()

    async def _send_task_failed(self, websocket, task_id: str, reason: str):
        """Send TaskFailed response"""
        response = {
            "header": {
                "namespace": AliyunASRNamespace.SPEECH_TRANSCRIBER,
                "name": AliyunASRMessageName.TASK_FAILED,
                "status": AliyunASRStatus.TASK_FAILED,
                "message_id": AliyunASRWSHeader.generate_message_id(),
                "task_id": task_id,
                "status_text": reason,
            }
        }
        try:
            await websocket.send_text(json.dumps(response, ensure_ascii=False))
            logger.error(f"[{task_id}] Sent TaskFailed: {reason}")
        except:
            pass
