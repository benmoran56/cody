"""Tests for image support: sniffing, encoding, validation, and the
image_read tool + multimodal request attachment."""

from __future__ import annotations

import base64
import struct
import zlib
from pathlib import Path


from cody import images
from cody.tools import ToolRegistry


def _png_bytes(width: int = 4, height: int = 3) -> bytes:
    """Build a minimal valid PNG (1x1-style) with the given dimensions."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit RGB
    idat_raw = zlib.compress(b"\x00" + b"\x00\x00\x00" * width)  # filter byte + pixels (row 0 only)
    idat = chunk(b"IDAT", idat_raw)
    iend = chunk(b"IEND", b"")
    return sig + chunk(b"IHDR", ihdr) + idat + iend


def test_sniff_png_dimensions(tmp_path: Path):
    p = tmp_path / "img.png"
    p.write_bytes(_png_bytes(7, 5))
    assert images.sniff_dimensions(p) == (7, 5)


def test_sniff_gif_dimensions(tmp_path: Path):
    p = tmp_path / "img.gif"
    # GIF89a header + logical screen descriptor (width/height LE at offset 6).
    header = b"GIF89a" + struct.pack("<HH", 11, 9) + b"\x00\x00\x00"
    p.write_bytes(header)
    assert images.sniff_dimensions(p) == (11, 9)


def test_sniff_bmp_dimensions(tmp_path: Path):
    p = tmp_path / "img.bmp"
    # "BM" + file size (4) + reserved (4) + offset (4) + DIB header...
    dib_width = struct.pack("<i", 13)
    dib_height = struct.pack("<i", 8)
    bmp = b"BM" + struct.pack("<IHHI", 1000, 0, 0, 54)
    bmp += b"\x28\x00\x00\x00" + dib_width + dib_height
    p.write_bytes(bmp)
    assert images.sniff_dimensions(p) == (13, 8)


def test_sniff_unsupported_returns_none(tmp_path: Path):
    p = tmp_path / "img.tiff"
    p.write_bytes(b"II*\x00" + b"\x00" * 20)
    assert images.sniff_dimensions(p) is None


def test_image_mime():
    assert images.image_mime(Path("a.PNG")) == "image/png"
    assert images.image_mime(Path("a.jpeg")) == "image/jpeg"
    assert images.image_mime(Path("a.txt")) is None


def test_encode_image_data_uri(tmp_path: Path):
    p = tmp_path / "img.png"
    raw = _png_bytes(2, 2)
    p.write_bytes(raw)
    uri = images.encode_image(p)
    assert uri is not None
    assert uri.startswith("data:image/png;base64,")
    decoded = base64.b64decode(uri.split(",", 1)[1])
    assert decoded == raw


def test_encode_image_unsupported(tmp_path: Path):
    p = tmp_path / "a.txt"
    p.write_text("hello")
    assert images.encode_image(p) is None


def test_human_size():
    assert images.human_size(500) == "500 B"
    assert images.human_size(2048) == "2 KiB"
    assert images.human_size(5 * 1024 * 1024) == "5.0 MiB"


def test_build_multimodal_content():
    parts = images.build_multimodal_content("describe this", "data:image/png;base64,AAA")
    assert parts[0] == {"type": "text", "text": "describe this"}
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"] == "data:image/png;base64,AAA"


def test_content_text_extracts_from_parts():
    assert images.content_text("plain") == "plain"
    parts = [
        {"type": "text", "text": "a"},
        {"type": "image_url", "image_url": {"url": "x"}},
        {"type": "text", "text": "b"},
    ]
    assert images.content_text(parts) == "a\nb"
    assert images.content_text(123) == ""


class TestImageReadTool:
    def test_reads_png_and_records_pending(self, tmp_path: Path):
        (tmp_path / "photo.png").write_bytes(_png_bytes(6, 4))
        reg = ToolRegistry(tmp_path, mode="build")
        out = reg.dispatch("image_read", {"path": "photo.png"})
        assert "Image attached: photo.png" in out
        assert "image/png" in out
        assert "6x4" in out  # dimensions sniffed
        assert len(reg.pending_images) == 1
        assert reg.pending_images[0].name == "photo.png"

    def test_rejects_unsupported_extension(self, tmp_path: Path):
        (tmp_path / "doc.txt").write_text("not an image")
        reg = ToolRegistry(tmp_path, mode="build")
        out = reg.dispatch("image_read", {"path": "doc.txt"})
        assert "Unsupported image type" in out
        assert reg.pending_images == []

    def test_rejects_too_many_pixels(self, tmp_path: Path):
        # 5000x5000 = 25M px, over the 16,777,216 budget.
        (tmp_path / "big.png").write_bytes(_png_bytes(5000, 5000))
        reg = ToolRegistry(tmp_path, mode="build")
        out = reg.dispatch("image_read", {"path": "big.png"})
        assert "too large" in out
        assert "pixels" in out
        assert reg.pending_images == []

    def test_rejects_missing(self, tmp_path: Path):
        reg = ToolRegistry(tmp_path, mode="build")
        out = reg.dispatch("image_read", {"path": "nope.png"})
        assert "Error" in out
        assert reg.pending_images == []

    def test_rejects_path_escape(self, tmp_path: Path):
        (tmp_path / "img.png").write_bytes(_png_bytes(2, 2))
        reg = ToolRegistry(tmp_path, mode="build")
        out = reg.dispatch("image_read", {"path": "../../etc/passwd.png"})
        assert "Error" in out

    def test_dedupes_pending_images(self, tmp_path: Path):
        (tmp_path / "a.png").write_bytes(_png_bytes(2, 2))
        reg = ToolRegistry(tmp_path, mode="build")
        reg.dispatch("image_read", {"path": "a.png"})
        reg.dispatch("image_read", {"path": "a.png"})
        assert len(reg.pending_images) == 1
