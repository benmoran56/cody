"""Image helpers for the ``image_read`` tool and multimodal request building.

Stdlib-only. Handles validation, cheap dimension sniffing (no PIL), base64
data-URI encoding, and the OpenAI-style content-parts shape that llama.cpp's
OpenAI-compatible ``/v1/chat/completions`` accepts for vision models.

The session transcript never stores image bytes: ``image_read`` returns a
metadata string and the agent keeps only the resolved file *path* as a
pending reference, re-reading and re-encoding at request-build time. That
keeps session JSON small and resume-compatible with text-only sessions.
"""

from __future__ import annotations

import base64
import struct
from pathlib import Path
from typing import Any

# Extensions we accept, mapped to their MIME type. Keep this list tight:
# llama.cpp's mmproj path understands these raster formats.
IMAGE_MIME: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}

# Pixel budget for attached images. Vision models (Qwen-VL and friends) cap
# images by pixel count, not bytes — Qwen4-35B-A3B's preprocessor allows up
# to 16,777,216 px (~4096²) and downsamples anything larger. Enforced in
# read_image against the sniffed dimensions.
IMAGE_MAX_PIXELS = 16_777_216


def image_mime(path: Path) -> str | None:
    """MIME type for ``path`` by extension, or None if unsupported."""
    return IMAGE_MIME.get(path.suffix.lower())


def sniff_dimensions(path: Path) -> tuple[int, int] | None:
    """Best-effort pixel dimensions by reading image headers.

    Handles PNG, JPEG, GIF, BMP, and WEBP with stdlib struct parsing — no
    imaging library. Returns ``(width, height)`` or None when the format is
    unrecognized or the header is truncated.
    """
    try:
        head = path.read_bytes()[:64]
    except OSError:
        return None
    if len(head) < 8:
        return None
    # PNG: 8-byte signature, then IHDR chunk with width/height at offset 16.
    if head.startswith(b"\x89PNG\r\n\x1a\n") and len(head) >= 24:
        w, h = struct.unpack(">II", head[16:24])
        return (w, h)
    # GIF: "GIF87a"/"GIF89a", little-endian width/height at offset 6.
    if head.startswith((b"GIF87a", b"GIF89a")) and len(head) >= 10:
        w, h = struct.unpack("<HH", head[6:10])
        return (w, h)
    # BMP: 14-byte file header; width/height are 4-byte LE at offsets 18/22.
    if head.startswith(b"BM") and len(head) >= 26:
        w = struct.unpack("<i", head[18:22])[0]
        h = struct.unpack("<i", head[22:26])[0]
        return (abs(w), abs(h))
    # WEBP: "RIFF"...."WEBP" then a chunk; VP8/VP8L/VP8X carry dimensions.
    if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
        return _sniff_webp(head)
    # JPEG: scan SOF markers for dimensions.
    if head.startswith(b"\xff\xd8"):
        return _sniff_jpeg(path)
    return None


def _sniff_webp(head: bytes) -> tuple[int, int] | None:
    """Parse a WEBP header (already confirmed RIFF/WEBP) for dimensions."""
    # VP8X (extended) format: chunk at offset 12, canvas dims at +24/+20.
    if head[12:16] == b"VP8X" and len(head) >= 30:
        w = (head[24] | (head[25] << 8) | (head[26] << 16)) + 1
        h = (head[27] | (head[28] << 8) | (head[29] << 16)) + 1
        return (w, h)
    # Lossy VP8 : chunk at offset 12, frame dims at +26/+24 (14-bit each).
    if head[12:16] == b"VP8 " and len(head) >= 30:
        w = struct.unpack("<H", head[26:28])[0] & 0x3FFF
        h = struct.unpack("<H", head[28:30])[0] & 0x3FFF
        return (w, h)
    # Lossless VP8L: chunk at offset 12; dims packed in a 32-bit LE word.
    if head[12:16] == b"VP8L" and len(head) >= 25:
        bits = struct.unpack("<I", head[21:25])[0]
        w = (bits & 0x3FFF) + 1
        h = ((bits >> 14) & 0x3FFF) + 1
        return (w, h)
    return None


def _sniff_jpeg(path: Path) -> tuple[int, int] | None:
    """Walk JPEG markers to the Start-of-Frame segment for dimensions."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    i = 2  # skip SOI
    n = len(data)
    while i < n - 1:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        # Standalone markers (no length payload).
        if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        if i + 4 > n:
            break
        seg_len = struct.unpack(">H", data[i + 2:i + 4])[0]
        # SOF0-SOF15 (except DHT/CUG/etc): height at +5, width at +7.
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if i + 9 <= n:
                h = struct.unpack(">H", data[i + 5:i + 7])[0]
                w = struct.unpack(">H", data[i + 7:i + 9])[0]
                return (w, h)
        i += 2 + seg_len
    return None


def encode_image(path: Path) -> str | None:
    """Return an OpenAI ``data:`` URI for the image, or None if unreadable."""
    mime = image_mime(path)
    if mime is None:
        return None
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def human_size(n: int) -> str:
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.1f} MiB"
    if n >= 1024:
        return f"{n / 1024:.0f} KiB"
    return f"{n} B"


def build_multimodal_content(
    text: str, image_uri: str
) -> list[dict[str, Any]]:
    """Build an OpenAI content-parts array carrying text + one image.

    llama.cpp's OpenAI endpoint accepts ``content`` as a list of parts for
    vision models. Text goes first, then the image.
    """
    parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
    if image_uri:
        parts.append({"type": "image_url", "image_url": {"url": image_uri}})
    return parts


def content_text(content: Any) -> str:
    """Extract the plain-text portion of a message ``content`` value.

    Handles both a plain string and an OpenAI parts array (concatenating the
    ``text`` parts). Used by estimation and projection paths that only care
    about text length.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                t = part.get("text")
                if isinstance(t, str):
                    chunks.append(t)
        return "\n".join(chunks)
    return ""
