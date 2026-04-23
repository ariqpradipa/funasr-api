# -*- coding: utf-8 -*-
"""
Secure file download endpoint - authenticated temporary file access.
Prevents unauthorized access to temporary files.
"""

import os
import logging
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from typing import Optional

from ..core.config import settings
from ..core.security import validate_openai_token
from ..core.exceptions import create_error_response

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Secure File Access"])


@router.get("/secure-file/{filename}")
async def download_secure_file(
    filename: str,
    request: Request,
    task_id: Optional[str] = None,
):
    """Secure download of temporary files (authentication required).

    This endpoint provides authenticated temporary file download, replacing the
    previously public /tmp static file mount.

    ## Authentication
    - Header: `Authorization: Bearer <API_KEY>` or `X-NLS-Token: <API_KEY>`
    - If the API_KEY environment variable is not set, authentication is not required

    ## Security Restrictions
    - Only files under settings.TEMP_DIR are served
    - Filenames are strictly validated to prevent path traversal attacks
    - All download requests are logged for auditing

    ## Parameters
    - filename: temporary filename (path component excluded)

    ## Returns
    - File content (binary stream), or
    - Error response (401 unauthorized, 403 forbidden, 404 file not found)
    """
    from ..core.security import normalize_token, get_expected_api_key
    
    # Verify authentication (if API_KEY is configured)
    expected_token = get_expected_api_key()
    if expected_token:
        # Extract token from request headers
        auth_header = request.headers.get("Authorization", "")
        x_nls_token = request.headers.get("X-NLS-Token", "")
        
        # Extract Bearer token
        bearer_token = None
        if auth_header.startswith("Bearer "):
            bearer_token = auth_header[7:].strip()
        
        # Use whichever token is provided
        provided_token = normalize_token(bearer_token or x_nls_token)
        
        if not provided_token or provided_token != expected_token:
            logger.warning(f"[{task_id or 'unknown'}] Unauthorized file access attempt: {filename}")
            return create_error_response(
                error_code="AUTHENTICATION_FAILED",
                message="Invalid or missing authentication token",
                task_id=task_id or "",
            )
    
    # Security validation: prevent path traversal attacks
    # Only allow plain filenames; path separators and .. are rejected
    if not filename or '..' in filename or '/' in filename or '\\' in filename:
        logger.warning(f"[{task_id or 'unknown'}] Suspicious filename: {filename}")
        return create_error_response(
            error_code="INVALID_PARAMETER",
            message="Invalid filename",
            task_id=task_id or "",
        )
    
    # Build full file path
    temp_dir = os.path.abspath(settings.TEMP_DIR)
    file_path = os.path.abspath(os.path.join(temp_dir, filename))
    
    # Ensure file is inside TEMP_DIR (defensive check)
    if not file_path.startswith(temp_dir):
        logger.error(f"[{task_id or 'unknown'}] Path traversal attempt: {file_path}")
        return create_error_response(
            error_code="INVALID_PARAMETER",
            message="Access denied",
            task_id=task_id or "",
        )
    
    # Check if file exists
    if not os.path.exists(file_path):
        logger.info(f"[{task_id or 'unknown'}] File not found: {filename}")
        return create_error_response(
            error_code="DEFAULT_CLIENT_ERROR",
            message=f"File not found",
            task_id=task_id or "",
        )
    
    # Log audit trail
    logger.info(f"[{task_id or 'unknown'}] File download: {filename}")
    
    # Return file (caching disabled to prevent sensitive data leakage)
    return FileResponse(
        path=file_path,
        media_type="application/octet-stream",
        filename=filename,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, private",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )
