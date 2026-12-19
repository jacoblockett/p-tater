"""Shared streaming HTTP download and SHA-256 verification helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
import urllib.request


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def stream_download(
    url: str,
    dest: Path,
    *,
    user_agent: str,
    timeout: float = 120.0,
    expected_sha256: str | None = None,
    headers: dict[str, str] | None = None,
) -> str:
    """Stream an HTTP(S) resource to dest and optionally verify its SHA-256 digest.

    Returns the computed lowercase hexadecimal SHA-256 digest.
    """
    req_headers: dict[str, str] = {"User-Agent": user_agent}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    hasher = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            hasher.update(chunk)
    actual = hasher.hexdigest().lower()
    if expected_sha256 and actual != expected_sha256.strip().lower():
        raise RuntimeError(f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}")
    return actual
