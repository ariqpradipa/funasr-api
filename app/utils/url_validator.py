# -*- coding: utf-8 -*-
"""
SSRF Protection Utilities - URL Security Validation
Prevent Server-Side Request Forgery attacks
"""

from urllib.parse import urlparse
import ipaddress
import socket
from typing import List


def is_safe_url(url: str) -> bool:
    """Validate whether URL is safe (block internal network/metadata endpoint access)
    
    Args:
        url: URL string to validate
        
    Returns:
        bool: Whether URL is safe
        
    Security checks include:
    - Only allow HTTP/HTTPS protocols
    - Block private IP addresses (10.x.x.x, 172.16-31.x.x, 192.168.x.x)
    - Block loopback addresses (127.x.x.x)
    - Block link-local addresses (169.254.x.x - AWS/GCP metadata)
    - Block multicast addresses
    - Block reserved addresses
    """
    parsed = urlparse(url)
    
    # Only allow HTTP/HTTPS
    if parsed.scheme not in ('http', 'https'):
        return False
    
    hostname = parsed.hostname
    if not hostname:
        return False
    
    try:
        # Check if direct IP address access
        try:
            ip = ipaddress.ip_address(hostname)
            ips_to_check: List[ipaddress.IPv4Address | ipaddress.IPv6Address] = [ip]
        except ValueError:
            # Domain name, resolve and check all IPs
            try:
                ip_addresses = socket.getaddrinfo(hostname, None)
                ips_to_check = [
                    ipaddress.ip_address(addr[4][0]) 
                    for addr in ip_addresses
                ]
            except (socket.gaierror, OSError):
                return False
        
        # Validate each IP for safety
        for ip in ips_to_check:
            if (ip.is_private or ip.is_loopback or 
                ip.is_link_local or ip.is_multicast or
                ip.is_reserved or str(ip).startswith('169.254.')):
                return False
        
        return True
    except Exception:
        return False
