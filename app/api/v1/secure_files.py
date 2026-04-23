# -*- coding: utf-8 -*-
"""
安全文件下载端点 - 认证后的临时文件访问
防止未授权访问临时文件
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
    """安全下载临时文件（需要认证）
    
    此端点提供认证后的临时文件下载服务，替代之前公开的 /tmp 静态文件挂载。
    
    ## 认证要求
    - Header: `Authorization: Bearer <API_KEY>` 或 `X-NLS-Token: <API_KEY>`
    - 如果未设置 API_KEY 环境变量，则此端点也无需认证
    
    ## 安全限制
    - 仅允许下载 settings.TEMP_DIR 目录下的文件
    - 文件名经过严格验证，防止路径遍历攻击
    - 记录所有下载请求到审计日志
    
    ## 参数
    - filename: 临时文件名（不包含路径）
    
    ## 返回
    - 文件内容（二进制流）
    - 或错误响应（401 未认证，403 禁止访问，404 文件不存在）
    """
    from ..core.security import normalize_token, get_expected_api_key
    
    # 验证认证（如果配置了 API_KEY）
    expected_token = get_expected_api_key()
    if expected_token:
        # 从请求头部提取 token
        auth_header = request.headers.get("Authorization", "")
        x_nls_token = request.headers.get("X-NLS-Token", "")
        
        # 提取 Bearer token
        bearer_token = None
        if auth_header.startswith("Bearer "):
            bearer_token = auth_header[7:].strip()
        
        # 使用任一 token
        provided_token = normalize_token(bearer_token or x_nls_token)
        
        if not provided_token or provided_token != expected_token:
            logger.warning(f"[{task_id or 'unknown'}] 未授权的文件访问尝试：{filename}")
            return create_error_response(
                error_code="AUTHENTICATION_FAILED",
                message="Invalid or missing authentication token",
                task_id=task_id or "",
            )
    
    # 安全验证：防止路径遍历攻击
    # 只允许纯文件名，不允许包含路径分隔符或 ..
    if not filename or '..' in filename or '/' in filename or '\\' in filename:
        logger.warning(f"[{task_id or 'unknown'}] 可疑的文件名：{filename}")
        return create_error_response(
            error_code="INVALID_PARAMETER",
            message="Invalid filename",
            task_id=task_id or "",
        )
    
    # 构建完整路径
    temp_dir = os.path.abspath(settings.TEMP_DIR)
    file_path = os.path.abspath(os.path.join(temp_dir, filename))
    
    # 确保文件在 TEMP_DIR 目录内（防御性检查）
    if not file_path.startswith(temp_dir):
        logger.error(f"[{task_id or 'unknown'}] 路径遍历尝试：{file_path}")
        return create_error_response(
            error_code="INVALID_PARAMETER",
            message="Access denied",
            task_id=task_id or "",
        )
    
    # 检查文件是否存在
    if not os.path.exists(file_path):
        logger.info(f"[{task_id or 'unknown'}] 文件不存在：{filename}")
        return create_error_response(
            error_code="DEFAULT_CLIENT_ERROR",
            message=f"File not found",
            task_id=task_id or "",
        )
    
    # 记录审计日志
    logger.info(f"[{task_id or 'unknown'}] 文件下载：{filename}")
    
    # 返回文件（禁用缓存，防止敏感信息泄露）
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
