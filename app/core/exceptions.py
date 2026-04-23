# -*- coding: utf-8 -*-
"""
Unified Exception Handling Module
Defines all custom exception classes and error handling functions
"""

from datetime import datetime, timezone
from fastapi import Request
from fastapi.responses import JSONResponse
import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def get_iso_timestamp() -> str:
    """Get UTC timestamp in ISO 8601 format"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def create_error_response(
    error_code: str,
    message: str,
    task_id: str = "",
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Create standard error response format

    Args:
        error_code: Error code (e.g., INVALID_PARAMETER)
        message: Human-readable error message
        task_id: Task ID (optional)
        details: Additional detailed information (optional)

    Returns:
        Standard error response dictionary
    """
    return {
        "error_code": error_code,
        "message": message,
        "task_id": task_id or "",
        "timestamp": get_iso_timestamp(),
        "details": details or {},
    }


def get_http_status_code(status_code: int) -> int:
    """Map internal API status code to HTTP status code."""
    return 500 if status_code >= 50000000 else 400


class APIException(Exception):
    """API base exception class"""

    def __init__(
        self,
        status_code: int,
        message: str,
        task_id: str = "",
        error_code: str = "",
        details: Optional[Dict[str, Any]] = None,
    ):
        self.status_code = status_code
        self.message = message
        self.task_id = task_id
        self.error_code = error_code or self._get_error_code(status_code)
        self.details = details or {}
        super().__init__(self.message)

    def _get_error_code(self, status_code: int) -> str:
        """Get error code from status code"""
        code_mapping = {
            20000000: "SUCCESS",
            40000000: "DEFAULT_CLIENT_ERROR",
            40000001: "AUTHENTICATION_FAILED",
            40000002: "INVALID_MESSAGE",
            40000003: "INVALID_PARAMETER",
            40000004: "IDLE_TIMEOUT",
            40000005: "TOO_MANY_REQUESTS",
            40000010: "TRIAL_EXPIRED",
            41010101: "UNSUPPORTED_SAMPLE_RATE",
            50000000: "DEFAULT_SERVER_ERROR",
            50000001: "INTERNAL_GRPC_ERROR",
        }
        return code_mapping.get(status_code, "UNKNOWN_ERROR")

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert exception to standard error response dictionary

        Returns:
            Standard error response dictionary containing error_code, message, task_id, timestamp, details
        """
        return create_error_response(
            error_code=self.error_code,
            message=self.message,
            task_id=self.task_id,
            details=self.details,
        )


# Standard Exception Classes
class AuthenticationException(APIException):
    """Authentication exception"""

    def __init__(self, message: str, task_id: str = "", details: Optional[Dict[str, Any]] = None):
        super().__init__(40000001, message, task_id, details=details)


class InvalidMessageException(APIException):
    """Invalid message exception"""

    def __init__(self, message: str, task_id: str = "", details: Optional[Dict[str, Any]] = None):
        super().__init__(40000002, message, task_id, details=details)


class InvalidParameterException(APIException):
    """Invalid parameter exception"""

    def __init__(self, message: str, task_id: str = "", details: Optional[Dict[str, Any]] = None):
        super().__init__(40000003, message, task_id, details=details)


class UnsupportedSampleRateException(APIException):
    """Unsupported sample rate exception"""

    def __init__(self, message: str, task_id: str = "", details: Optional[Dict[str, Any]] = None):
        super().__init__(41010101, message, task_id, details=details)


class DefaultServerErrorException(APIException):
    """Default server error exception"""

    def __init__(self, message: str, task_id: str = "", details: Optional[Dict[str, Any]] = None):
        super().__init__(50000000, message, task_id, details=details)


# Exception Handlers
async def api_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """API exception handler"""
    # FastAPI only calls this handler when APIException is raised
    api_exc = exc if isinstance(exc, APIException) else APIException(50000000, str(exc))
    logger.error(f"[{api_exc.task_id}] API Exception: {api_exc.message}")

    # Use standard error format
    response_data = api_exc.to_dict()

    # Determine HTTP status code
    http_status_code = get_http_status_code(api_exc.status_code)

    return JSONResponse(
        content=response_data,
        headers={"task_id": api_exc.task_id} if api_exc.task_id else {},
        status_code=http_status_code,
    )


async def general_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Generic exception handler (not recommended - leaks internal information)
    
    Deprecated, use create_safe_exception_handler() to create a safe handler
    """
    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)

    # Use standard error format
    response_data = create_error_response(
        error_code="DEFAULT_SERVER_ERROR",
        message="Internal server error occurred",
    )

    return JSONResponse(content=response_data, status_code=500)


def create_safe_exception_handler(show_internal_logs: bool = True):
    """Create safe generic exception handler (recommended)
    
    Safety features:
    - Does not leak internal exception details to client
    - Server logs full exception stack (optional)
    - Returns unified error message
    
    Args:
        show_internal_logs: Whether to log detailed exceptions in server logs (default True)
    
    Returns:
        Exception handler function
    """
    async def safe_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        task_id = getattr(request, "state", None)
        task_id = getattr(task_id, "task_id", "") if task_id else ""
        
        # Server logs full exception (for debugging and auditing)
        if show_internal_logs:
            logger.error(f"[{task_id or 'unknown'}] Unhandled exception: {type(exc).__name__}", exc_info=True)
        
        # Client only sees generic error message
        response_data = create_error_response(
            error_code="DEFAULT_SERVER_ERROR",
            message="Internal server error occurred",
            task_id=task_id or "",
        )

        return JSONResponse(content=response_data, status_code=500)
    
    return safe_exception_handler
