# -*- coding: utf-8 -*-
"""
SSRF 防护工具 - URL 安全验证
防止服务器端请求伪造攻击
"""

from urllib.parse import urlparse
import ipaddress
import socket
from typing import List


def is_safe_url(url: str) -> bool:
    """验证 URL 是否安全（阻止内网/元数据端点访问）
    
    Args:
        url: 待验证的 URL 字符串
        
    Returns:
        bool: URL 是否安全
        
    安全检查包括:
    - 仅允许 HTTP/HTTPS 协议
    - 阻止私有 IP 地址 (10.x.x.x, 172.16-31.x.x, 192.168.x.x)
    - 阻止回环地址 (127.x.x.x)
    - 阻止链路本地地址 (169.254.x.x - AWS/GCP 元数据)
    - 阻止多播地址
    - 阻止保留地址
    """
    parsed = urlparse(url)
    
    # 仅允许 HTTP/HTTPS
    if parsed.scheme not in ('http', 'https'):
        return False
    
    hostname = parsed.hostname
    if not hostname:
        return False
    
    try:
        # 检查是否为 IP 地址直接访问
        try:
            ip = ipaddress.ip_address(hostname)
            ips_to_check: List[ipaddress.IPv4Address | ipaddress.IPv6Address] = [ip]
        except ValueError:
            # 域名，解析后检查所有 IP
            try:
                ip_addresses = socket.getaddrinfo(hostname, None)
                ips_to_check = [
                    ipaddress.ip_address(addr[4][0]) 
                    for addr in ip_addresses
                ]
            except (socket.gaierror, OSError):
                return False
        
        # 验证每个 IP 是否安全
        for ip in ips_to_check:
            if (ip.is_private or ip.is_loopback or 
                ip.is_link_local or ip.is_multicast or
                ip.is_reserved or str(ip).startswith('169.254.')):
                return False
        
        return True
    except Exception:
        return False
