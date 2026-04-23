# -*- coding: utf-8 -*-
"""
Async Executor Module

Used to execute synchronous model inference calls in a thread pool to avoid blocking the event loop,
achieving true multi-concurrent processing.

Design points:
1. Use ThreadPoolExecutor instead of ProcessPoolExecutor
   - Models are already loaded in memory, cannot be shared between processes
   - GPU operations automatically release GIL, thread pool is sufficient for concurrency

2. For streaming generators, use asyncio.Queue for async iteration

3. Thread pool size is configured based on usage scenario:
   - CPU inference: Limited by GIL, multi-threading has limited benefits, but can prevent I/O blocking
   - GPU inference: CUDA operations release GIL, can achieve true concurrency
"""

import os
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, TypeVar, Generator, AsyncGenerator, Optional
from functools import partial

logger = logging.getLogger(__name__)

# Type variables
T = TypeVar("T")

# Global thread pool executor
# Default thread count: max(4, CPU cores), can be overridden via environment variable
_DEFAULT_WORKERS = max(4, os.cpu_count() or 4)
_MAX_WORKERS = int(os.getenv("INFERENCE_THREAD_POOL_SIZE", str(_DEFAULT_WORKERS)))

_executor: Optional[ThreadPoolExecutor] = None


def get_executor() -> ThreadPoolExecutor:
    """Get global thread pool executor (lazy loading)"""
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(
            max_workers=_MAX_WORKERS,
            thread_name_prefix="inference_worker"
        )
        logger.info(f"Inference thread pool created, max workers: {_MAX_WORKERS}")
    return _executor


def shutdown_executor():
    """Shutdown thread pool executor"""
    global _executor
    if _executor is not None:
        _executor.shutdown(wait=True)
        _executor = None
        logger.info("Inference thread pool shutdown")


async def run_sync(func: Callable[..., T], *args, **kwargs) -> T:
    """
    Execute synchronous function in thread pool without blocking event loop

    Args:
        func: Synchronous function
        *args: Positional arguments
        **kwargs: Keyword arguments

    Returns:
        Function return value

    Example:
        result = await run_sync(model.generate, input=audio_array, cache=cache)
    """
    loop = asyncio.get_running_loop()
    executor = get_executor()

    # Use partial to bind arguments
    if kwargs:
        func_with_args = partial(func, *args, **kwargs)
    else:
        func_with_args = partial(func, *args) if args else func

    return await loop.run_in_executor(executor, func_with_args)


async def run_sync_generator(
    generator_func: Callable[..., Generator[T, None, None]],
    *args,
    **kwargs
) -> AsyncGenerator[T, None]:
    """
    Convert synchronous generator to async generator, execute in thread pool

    Used for scenarios requiring progressive output like streaming processing.

    Args:
        generator_func: Synchronous function that returns a generator
        *args: Positional arguments
        **kwargs: Keyword arguments

    Yields:
        Each yielded value from the generator

    Example:
        async for chunk in run_sync_generator(model.inference_sft, text, voice, stream=True):
            await websocket.send_bytes(chunk)
    """
    loop = asyncio.get_running_loop()
    executor = get_executor()
    queue: asyncio.Queue = asyncio.Queue()

    # Sentinel value to mark generator end
    _SENTINEL = object()

    def producer():
        """Run generator in thread, put results into queue"""
        try:
            gen = generator_func(*args, **kwargs)
            for item in gen:
                # Use call_soon_threadsafe to safely put results into queue
                loop.call_soon_threadsafe(queue.put_nowait, item)
        except BaseException as e:
            # On exception, log and put exception into queue
            logger.error(f"Generator execution error: {type(e).__name__}: {e}")
            loop.call_soon_threadsafe(queue.put_nowait, e)
        finally:
            # Send end marker
            loop.call_soon_threadsafe(queue.put_nowait, _SENTINEL)

    # Start producer in thread pool
    future = executor.submit(producer)

    try:
        while True:
            item = await queue.get()

            if item is _SENTINEL:
                break

            # Use BaseException to catch all exception types (including KeyboardInterrupt, etc.)
            if isinstance(item, BaseException):
                raise item

            yield item
    finally:
        # Ensure checking for uncaught exceptions in thread
        if future.done():
            try:
                # If thread completed, check for exceptions
                future.result()
            except Exception as e:
                logger.error(f"Generator thread error: {type(e).__name__}: {e}")
        elif not future.cancelled():
            future.cancel()


class AsyncInferenceWrapper:
    """
    Async inference wrapper

    Wraps synchronous model inference methods as async methods for easy reuse.

    Example:
        wrapper = AsyncInferenceWrapper(asr_engine.realtime_model)
        result = await wrapper.generate(input=audio_array, cache=cache)
    """

    def __init__(self, model):
        self._model = model

    async def generate(self, *args, **kwargs):
        """Async call to model's generate method"""
        return await run_sync(self._model.generate, *args, **kwargs)

    async def inference_sft(self, *args, **kwargs):
        """Async streaming call to model's inference_sft method"""
        async for item in run_sync_generator(self._model.inference_sft, *args, **kwargs):
            yield item

    async def inference_zero_shot(self, *args, **kwargs):
        """Async streaming call to model's inference_zero_shot method"""
        async for item in run_sync_generator(self._model.inference_zero_shot, *args, **kwargs):
            yield item
