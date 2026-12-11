"""
icsi/security.py — Shared request-hardening helpers for the ICSI API gateway.

- require_admin:       constant-time X-Admin-Token check for destructive / admin endpoints.
- validate_stream_url: SSRF guard for the CCTV proxy (/api/proxy-stream).
- resolve_video_path:  confines server-side video paths to approved directories.
- safe_upload_name:    strips client-controlled path components from upload filenames.
"""
from __future__ import annotations

import hmac
import ipaddress
import logging
import os
import socket
import uuid
from typing import List, Optional
from urllib.parse import urlparse

from fastapi import Header, HTTPException

from icsi.paths import PROJECT_ROOT, data_path

logger = logging.getLogger("icsi.security")

UPLOAD_DIR = data_path("uploads")
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

_WEAK_ADMIN_TOKENS = {"admin", "admin123", "password", "changeme", "your_secure_admin_token_here"}


# ── Admin authentication ──────────────────────────────────────────────────────

def require_admin(x_admin_token: Optional[str] = Header(None)) -> bool:
    """FastAPI dependency: require X-Admin-Token to match the ADMIN_TOKEN env var."""
    expected = os.environ.get("ADMIN_TOKEN")
    if not expected:
        raise HTTPException(status_code=403, detail="ADMIN_TOKEN not configured on server")
    if not x_admin_token or not hmac.compare_digest(x_admin_token.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Invalid admin token")
    return True


def warn_if_weak_admin_token() -> None:
    token = os.environ.get("ADMIN_TOKEN", "")
    if token and (token.lower() in _WEAK_ADMIN_TOKENS or len(token) < 12):
        logger.warning(
            "ADMIN_TOKEN is a default or short value. Set a long random ADMIN_TOKEN in .env "
            "(e.g. python -c \"import secrets; print(secrets.token_urlsafe(32))\")."
        )


# ── SSRF guard for the camera stream proxy ────────────────────────────────────

def _allowed_stream_hosts() -> List[str]:
    raw = os.environ.get("ICSI_STREAM_ALLOWED_HOSTS", "")
    return [h.strip().lower() for h in raw.split(",") if h.strip()]


def _is_forbidden_ip(ip: ipaddress._BaseAddress) -> bool:
    # Private LAN ranges stay allowed on purpose: IP cameras normally live on the site LAN.
    return (
        ip.is_loopback
        or ip.is_link_local      # includes 169.254.169.254 cloud metadata endpoints
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_stream_url(url: str) -> str:
    """
    Validate a camera stream URL before the server fetches it.

    Rules:
      - scheme must be http or https;
      - if ICSI_STREAM_ALLOWED_HOSTS is set, the hostname must be in that list;
      - every address the hostname resolves to must not be loopback, link-local
        (cloud metadata), multicast, reserved or unspecified.
    Raises HTTPException(400) when the URL is not allowed. Returns the URL unchanged.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise HTTPException(status_code=400, detail="Stream URL must use http or https.")
    host = (parsed.hostname or "").lower()
    if not host:
        raise HTTPException(status_code=400, detail="Stream URL has no host.")

    allowed = _allowed_stream_hosts()
    if allowed and host not in allowed:
        raise HTTPException(status_code=400, detail="Stream host is not in ICSI_STREAM_ALLOWED_HOSTS.")

    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror:
        raise HTTPException(status_code=400, detail="Stream host could not be resolved.")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if _is_forbidden_ip(ip):
            raise HTTPException(status_code=400, detail="Stream host resolves to a forbidden address.")
    return url


# ── Video file paths ──────────────────────────────────────────────────────────

def _video_roots() -> List[str]:
    roots = [UPLOAD_DIR, os.path.join(PROJECT_ROOT, "tests", "data")]
    extra = os.environ.get("ICSI_VIDEO_DIRS", "")
    roots += [d.strip() for d in extra.split(os.pathsep) if d.strip()]
    return [os.path.realpath(r) for r in roots]


def resolve_video_path(path: str) -> str:
    """
    Resolve a client-supplied video path and confine it to approved directories
    (data/uploads, tests/data, plus ICSI_VIDEO_DIRS). Relative paths are resolved
    against the project root. Raises HTTPException(400/404) when not allowed.
    """
    candidate = path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)
    real = os.path.realpath(candidate)
    if os.path.splitext(real)[1].lower() not in VIDEO_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported video file type.")
    if not any(os.path.commonpath([real, root]) == root for root in _video_roots()):
        raise HTTPException(
            status_code=400,
            detail="Video path must be inside data/uploads, tests/data or a directory listed in ICSI_VIDEO_DIRS.",
        )
    if not os.path.isfile(real):
        raise HTTPException(status_code=404, detail="Video file not found.")
    return real


def safe_upload_name(filename: str) -> str:
    """Return a collision-free, path-free filename for an uploaded video."""
    base = os.path.basename(filename.replace("\\", "/"))
    stem, ext = os.path.splitext(base)
    if ext.lower() not in VIDEO_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported video file type.")
    stem = "".join(c if c.isalnum() or c in "-_ " else "_" for c in stem).strip() or "video"
    return f"{uuid.uuid4().hex[:8]}_{stem[:80]}{ext.lower()}"
