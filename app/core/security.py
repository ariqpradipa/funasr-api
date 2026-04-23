# -*- coding: utf-8 -*-
"""
Security Related Functions
Contains authentication, token verification and other security functions
"""

from typing import Optional
from fastapi import Request
from .config import settings

TOKEN_HEADER_NAME = "X-NLS-Token"
AUTH_OPTIONAL_PLACEHOLDER = "optional"
WEBSOCKET_QUERY_TOKEN_KEYS = ("token", "x_nls_token", "X-NLS-Token")


def normalize_token(token: Optional[str]) -> Optional[str]:
    """Normalize token to non-empty string or None."""
    if token is None:
        return None

    normalized = token.strip()
    return normalized or None


def get_expected_api_key(expected_token: Optional[str] = None) -> Optional[str]:
    """Get normalized expected API_KEY."""
    if expected_token is not None:
        return normalize_token(expected_token)
    return normalize_token(settings.API_KEY)


def mask_sensitive_data(
    data: str, mask_char: str = "*", keep_prefix: int = 4, keep_suffix: int = 4
) -> str:
    """Mask sensitive data

    Args:
        data: Data to mask
        mask_char: Mask character
        keep_prefix: Number of prefix characters to keep
        keep_suffix: Number of suffix characters to keep

    Returns:
        Masked data
    """
    if not data or len(data) <= keep_prefix + keep_suffix:
        return data

    prefix = data[:keep_prefix]
    suffix = data[-keep_suffix:] if keep_suffix > 0 else ""
    mask_length = len(data) - keep_prefix - keep_suffix
    mask = mask_char * mask_length

    return f"{prefix}{mask}{suffix}"


def validate_token_value(token: Optional[str], expected_token: Optional[str] = None) -> bool:
    """Verify access token

    Args:
        token: Token provided by client
        expected_token: Expected token value (read from environment variable), if None authentication is optional

    Returns:
        bool: Verification result
    """
    normalized_expected_token = get_expected_api_key(expected_token)
    if not normalized_expected_token:
        return True

    normalized_token = normalize_token(token)
    if not normalized_token:
        return False

    # Simple token format verification (length check)
    if len(normalized_token) < 10:
        return False

    # Verify if token matches
    if normalized_token != normalized_expected_token:
        return False

    return True


def extract_header_token(request: Request) -> Optional[str]:
    """Extract token from standard header."""
    return normalize_token(request.headers.get(TOKEN_HEADER_NAME))


def extract_bearer_token(request: Request) -> Optional[str]:
    """Extract token from Authorization: Bearer."""
    auth_header = request.headers.get("Authorization")
    if not auth_header:
        return None

    scheme, _, value = auth_header.partition(" ")
    if scheme.lower() != "bearer":
        return None
    return normalize_token(value)


def extract_openai_token(request: Request) -> Optional[str]:
    """OpenAI compatible interface authentication: priority Bearer, then X-NLS-Token."""
    return extract_bearer_token(request) or extract_header_token(request)


def extract_websocket_token(websocket) -> Optional[str]:
    """Extract token from WebSocket connection."""
    if hasattr(websocket, "headers"):
        token = normalize_token(websocket.headers.get(TOKEN_HEADER_NAME))
        if token:
            return token

    if hasattr(websocket, "query_params"):
        for key in WEBSOCKET_QUERY_TOKEN_KEYS:
            token = normalize_token(websocket.query_params.get(key))
            if token:
                return token

    return None


def _validate_resolved_token(
    token: Optional[str],
    missing_message: str,
    expected_token: Optional[str] = None,
) -> tuple[bool, str]:
    """Unified token verification logic."""
    expected = get_expected_api_key(expected_token)
    normalized_token = normalize_token(token)

    if not expected:
        return True, normalized_token or AUTH_OPTIONAL_PLACEHOLDER

    if not normalized_token:
        return False, missing_message

    if not validate_token_value(normalized_token, expected):
        masked_token = mask_sensitive_data(normalized_token)
        return False, f"Gateway:ACCESS_DENIED:The token '{masked_token}' is invalid!"

    return True, normalized_token


def validate_token(request: Request, task_id: str = "") -> tuple[bool, str]:
    """Verify X-NLS-Token header"""
    _ = task_id
    token = extract_header_token(request)
    return _validate_resolved_token(token, "Missing X-NLS-Token header")


def validate_openai_token(request: Request, task_id: str = "") -> tuple[bool, str]:
    """Verify OpenAI compatible interface token (Bearer/X-NLS-Token)."""
    _ = task_id
    token = extract_openai_token(request)
    return _validate_resolved_token(token, "Missing Authorization Bearer or X-NLS-Token header")


def validate_token_websocket(token: str, task_id: str = "") -> tuple[bool, str]:
    """Verify token in WebSocket connection"""
    _ = task_id
    return _validate_resolved_token(token, "Missing token parameter")


def validate_websocket_token(websocket, task_id: str = "") -> tuple[bool, str]:
    """Verify WebSocket connection token (header/query parameters)."""
    _ = task_id
    token = extract_websocket_token(websocket)
    return _validate_resolved_token(
        token,
        "Missing authentication information, please pass via X-NLS-Token header or token/x_nls_token query parameter",
    )
