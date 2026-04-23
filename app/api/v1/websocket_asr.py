# -*- coding: utf-8 -*-
"""WebSocket ASR API - Merge FunASR and Qwen3 protocols"""

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ...core.executor import run_sync
from ...core.exceptions import create_error_response
from ...services.asr.runtime import RuntimeEngineLease, get_runtime_router
from ...services.asr.model_selection import validate_realtime_model_id
from ...services.asr.qwen3_engine import Qwen3ASREngine, Qwen3StreamingState
from ...services.websocket_asr import AliyunWebSocketASRService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ws/v1/asr", tags=["WebSocket ASR"])


# =============================================================================
# Helper Functions
# =============================================================================

def _convert_audio(audio_bytes: bytes, fmt: str, sample_rate: int) -> Optional[np.ndarray]:
    """Convert audio bytes to numpy array (16kHz float32)"""
    try:
        if fmt == "wav" and len(audio_bytes) > 44:
            audio_bytes = audio_bytes[44:]  # Skip WAV header

        audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        # Resample to 16kHz
        if sample_rate != 16000:
            import scipy.signal
            num = int(len(audio) * 16000 / sample_rate)
            audio = scipy.signal.resample(audio, num)
            if isinstance(audio, tuple):
                audio = audio[0]

        return audio
    except Exception as e:
        logger.error(f"Audio conversion failed: {e}")
        return None


@router.websocket("")
@router.websocket("/funasr")
async def funasr_websocket(websocket: WebSocket):
    """FunASR WebSocket endpoint (backward compatible)"""
    await websocket.accept()
    service = AliyunWebSocketASRService()
    task_id = f"funasr_ws_{int(time.time())}_{id(websocket)}"

    try:
        await service.handle_connection(websocket, task_id)
    except WebSocketDisconnect:
        logger.info(f"[{task_id}] Client disconnected")
    except Exception as e:
        logger.error(f"[{task_id}] Connection exception: {e}")
    finally:
        await service.cleanup()


# =============================================================================
# Qwen3 Streaming Recognition
# =============================================================================

class ConnectionState(IntEnum):
    READY = 1
    STARTED = 2
    STREAMING = 3


@dataclass
class ConnectionContext:
    state: ConnectionState = ConnectionState.READY
    params: Dict[str, Any] = field(default_factory=dict)
    engine_lease: Optional[RuntimeEngineLease] = None
    engine: Optional[Qwen3ASREngine] = None
    audio_buffer: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    streaming_state: Optional[Qwen3StreamingState] = None
    silence_samples: int = 0
    total_samples: int = 0
    confirmed_segments: List = field(default_factory=list)
    segment_index: int = 0

    # Constants
    SILENCE_THRESHOLD = 32000  # 2 seconds @ 16kHz
    MAX_BUFFER = 960000        # 60 seconds @ 16kHz

class Qwen3ASRService:
    async def _ensure_engine(self, ctx: ConnectionContext) -> Qwen3ASREngine:
        if ctx.engine is not None:
            return ctx.engine

        runtime_router = get_runtime_router()
        model = validate_realtime_model_id("qwen3-asr")
        logger.info(f"Using Qwen3-ASR model: {model}")

        ctx.engine_lease = await runtime_router.acquire_engine(model)
        engine = ctx.engine_lease.engine
        if not isinstance(engine, Qwen3ASREngine):
            raise Exception("Current model is not Qwen3-ASR")
        if not engine.supports_realtime:
            raise Exception(
                f"Current device {engine.device} does not support Qwen3-ASR realtime streaming recognition; "
                "Currently only CUDA vLLM and CPU Rust paths are supported"
            )

        ctx.engine = engine
        return engine

    def _has_voice(self, audio: np.ndarray) -> bool:
        return np.sqrt(np.mean(audio ** 2)) >= 0.015

    def _need_truncate(self, ctx: ConnectionContext) -> bool:
        return ctx.total_samples >= ctx.MAX_BUFFER or ctx.silence_samples >= ctx.SILENCE_THRESHOLD

    async def _truncate(self, websocket: WebSocket, ctx: ConnectionContext, task_id: str, reason: str):
        """Execute truncation and reset state"""
        try:
            engine = await self._ensure_engine(ctx)

            # Process remaining audio
            if len(ctx.audio_buffer) > 0:
                ctx.streaming_state = await run_sync(
                    engine.streaming_transcribe, ctx.audio_buffer, ctx.streaming_state
                )

            ctx.streaming_state = await run_sync(
                engine.finish_streaming_transcribe, ctx.streaming_state
            )

            segment_text = ctx.streaming_state.last_text or ""
            is_valid = len(segment_text.strip()) >= 3  # Filter short interjections

            if is_valid:
                ctx.confirmed_segments.append({
                    "index": ctx.segment_index,
                    "text": segment_text,
                    "language": ctx.streaming_state.last_language,
                    "reason": reason,
                })

                confirmed = "\n".join([s["text"] for s in ctx.confirmed_segments])
                full_text = confirmed + "\n" + segment_text if confirmed else segment_text

                await websocket.send_json({
                    "type": "segment_end",
                    "task_id": task_id,
                    "segment_index": ctx.segment_index,
                    "reason": reason,
                    "result": {
                        "text": full_text,
                        "segment_text": segment_text,
                        "language": ctx.streaming_state.last_language,
                    },
                    "confirmed_texts": [s["text"] for s in ctx.confirmed_segments],
                })

                ctx.segment_index += 1
                logger.info(f"[{task_id}] Truncation completed, new segment {ctx.segment_index}")
            else:
                logger.debug(f"[{task_id}] Segment too short, filtered: '{segment_text}'")

            # Reset state
            ctx.audio_buffer = np.array([], dtype=np.float32)
            ctx.silence_samples = 0
            ctx.total_samples = 0
            ctx.streaming_state = engine.init_streaming_state(
                context=ctx.params.get("context", ""),
                language=ctx.params.get("language"),
                chunk_size_sec=ctx.params.get("chunk_size_sec", 2.0),
                unfixed_chunk_num=ctx.params.get("unfixed_chunk_num", 2),
                unfixed_token_num=ctx.params.get("unfixed_token_num", 5),
            )

            if is_valid:
                await websocket.send_json({
                    "type": "segment_start",
                    "task_id": task_id,
                    "segment_index": ctx.segment_index,
                })

        except Exception as e:
            logger.error(f"[{task_id}] Truncation failed: {e}")
            raise

    async def _send_error(self, websocket: WebSocket, message: str, task_id: str, code: str = "DEFAULT_SERVER_ERROR"):
        try:
            error = create_error_response(error_code=code, message=message, task_id=task_id)
            error["type"] = "error"
            await websocket.send_json(error)
        except Exception:
            pass

    async def handle_connection(self, websocket: WebSocket, task_id: str):
        """Handle WebSocket connection (security fix: authenticate before accept)"""
        # Security fix: verify token before accept() to prevent unauthorized connections
        from ...core.security import extract_websocket_token, validate_token_value
        
        token = extract_websocket_token(websocket)
        is_valid_token = validate_token_value(token)
        
        if not is_valid_token:
            logger.warning(f"[{task_id}] WebSocket authentication failed")
            # Send error then close directly, don't accept connection
            await websocket.send_json({
                "type": "error",
                "task_id": task_id,
                "message": "Authentication failed",
            })
            await websocket.close(code=4001)
            return
        
        # Authentication passed, accept connection
        await websocket.accept()
        logger.info(f"[{task_id}] Qwen3 WebSocket connection established (authenticated)")

        ctx = ConnectionContext()

        try:
            while True:
                message = await websocket.receive()

                if "text" in message:
                    data = json.loads(message["text"])
                    msg_type = data.get("type", "")

                    if msg_type == "start":
                        if ctx.state != ConnectionState.READY:
                            await self._send_error(websocket, "Recognition already in progress", task_id, "INVALID_STATE")
                            continue

                        payload = data.get("payload", {})
                        ctx.params = {
                            "format": payload.get("format", "pcm"),
                            "sample_rate": payload.get("sample_rate", 16000),
                            "language": payload.get("language"),
                            "context": payload.get("context", ""),
                            "chunk_size_sec": payload.get("chunk_size_sec", 2.0),
                            "unfixed_chunk_num": payload.get("unfixed_chunk_num", 2),
                            "unfixed_token_num": payload.get("unfixed_token_num", 5),
                        }

                        engine = await self._ensure_engine(ctx)
                        ctx.streaming_state = engine.init_streaming_state(
                            context=ctx.params["context"],
                            language=ctx.params["language"],
                            chunk_size_sec=ctx.params["chunk_size_sec"],
                            unfixed_chunk_num=ctx.params["unfixed_chunk_num"],
                            unfixed_token_num=ctx.params["unfixed_token_num"],
                        )

                        await websocket.send_json({"type": "started", "task_id": task_id, "params": ctx.params})
                        ctx.state = ConnectionState.STARTED
                        logger.info(f"[{task_id}] Recognition started: {ctx.params}")

                    elif msg_type == "stop":
                        if ctx.state in (ConnectionState.STARTED, ConnectionState.STREAMING):
                            await self._stop(websocket, ctx, task_id)
                        break

                    else:
                        await self._send_error(websocket, f"Unknown message type: {msg_type}", task_id, "INVALID_MESSAGE")

                elif "bytes" in message:
                    if ctx.state not in (ConnectionState.STARTED, ConnectionState.STREAMING):
                        await self._send_error(websocket, "Please send start first", task_id, "INVALID_STATE")
                        continue

                    audio = _convert_audio(message["bytes"], ctx.params["format"], ctx.params["sample_rate"])
                    if audio is None:
                        continue

                    ctx.total_samples += len(audio)

                    # VAD detection
                    if self._has_voice(audio):
                        ctx.silence_samples = 0
                    else:
                        ctx.silence_samples += len(audio)

                    # Check truncation
                    if self._need_truncate(ctx):
                        reason = "silence" if ctx.silence_samples >= ctx.SILENCE_THRESHOLD else "max_duration"
                        await self._truncate(websocket, ctx, task_id, reason)
                        ctx.audio_buffer = np.concatenate([ctx.audio_buffer, audio])
                    else:
                        ctx.audio_buffer = np.concatenate([ctx.audio_buffer, audio])

                    # Process complete chunks
                    chunk_size = int(ctx.params["chunk_size_sec"] * 16000)
                    results = []

                    while len(ctx.audio_buffer) >= chunk_size:
                        chunk = ctx.audio_buffer[:chunk_size]
                        ctx.audio_buffer = ctx.audio_buffer[chunk_size:]

                        engine = await self._ensure_engine(ctx)
                        ctx.streaming_state = await run_sync(
                            engine.streaming_transcribe, chunk, ctx.streaming_state
                        )

                        current = ctx.streaming_state.last_text or ""
                        confirmed = "\n".join([s["text"] for s in ctx.confirmed_segments])
                        full = confirmed + "\n" + current if confirmed else current

                        results.append({
                            "text": full,
                            "current_segment_text": current,
                            "language": ctx.streaming_state.last_language,
                            "chunk_id": ctx.streaming_state.chunk_count,
                            "is_partial": True,
                            "segment_index": ctx.segment_index,
                        })

                    if results:
                        await websocket.send_json({
                            "type": "result",
                            "task_id": task_id,
                            "results": results,
                            "segment_index": ctx.segment_index,
                            "confirmed_segments_count": len(ctx.confirmed_segments),
                        })
                        ctx.state = ConnectionState.STREAMING

        except WebSocketDisconnect:
            logger.info(f"[{task_id}] WebSocket disconnected")
        except Exception as e:
            logger.error(f"[{task_id}] Connection error: {e}")
            await self._send_error(websocket, str(e), task_id)
        finally:
            stream_handle = getattr(getattr(ctx, "streaming_state", None), "internal_state", None)
            close_stream = getattr(stream_handle, "close", None)
            if callable(close_stream):
                close_stream()

            if ctx.engine_lease is not None:
                await ctx.engine_lease.close()
            logger.info(f"[{task_id}] Connection closed")

    async def _stop(self, websocket: WebSocket, ctx: ConnectionContext, task_id: str):
        try:
            engine = await self._ensure_engine(ctx)

            if len(ctx.audio_buffer) > 0:
                ctx.streaming_state = await run_sync(
                    engine.streaming_transcribe, ctx.audio_buffer, ctx.streaming_state
                )

            ctx.streaming_state = await run_sync(
                engine.finish_streaming_transcribe, ctx.streaming_state
            )

            final = ctx.streaming_state.last_text or ""
            if final.strip():
                ctx.confirmed_segments.append({
                    "index": ctx.segment_index,
                    "text": final,
                    "language": ctx.streaming_state.last_language,
                    "reason": "final",
                })

            all_texts = [s["text"] for s in ctx.confirmed_segments if s["text"].strip()]
            full_text = "\n".join(all_texts)

            await websocket.send_json({
                "type": "final",
                "task_id": task_id,
                "result": {
                    "text": final,
                    "full_text": full_text,
                    "language": ctx.streaming_state.last_language,
                    "total_chunks": ctx.streaming_state.chunk_count,
                    "total_segments": len(ctx.confirmed_segments),
                    "segments": ctx.confirmed_segments,
                },
            })

            logger.info(f"[{task_id}] Recognition completed, {len(ctx.confirmed_segments)} segments in total")

        except Exception as e:
            logger.error(f"[{task_id}] End recognition failed: {e}")
            await self._send_error(websocket, f"End recognition failed: {e}", task_id)


# Global service instance
_qwen3_service = Qwen3ASRService()


@router.websocket("/qwen")
async def qwen_asr_websocket(websocket: WebSocket, task_id: Optional[str] = None):
    """Qwen3-ASR WebSocket streaming recognition endpoint"""
    if task_id is None:
        task_id = str(uuid.uuid4())[:8]
    
    # Authentication check
    from ...core.security import validate_websocket_token
    result, message = validate_websocket_token(websocket, task_id)
    if not result:
        await websocket.send_json({
            "type": "error",
            "task_id": task_id,
            "message": message,
        })
        await websocket.close(code=4001)
        return
    
    await _qwen3_service.handle_connection(websocket, task_id)
