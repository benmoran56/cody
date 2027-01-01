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
# ---------------------------------------------------------------------------
# Batch 3 (test audit): WEBP/JPEG header sniffing, vision-gated advertisement,
# and the per-turn pending_images lifecycle (M5).
# ---------------------------------------------------------------------------


def _jpeg_bytes(width: int = 6, height: int = 4) -> bytes:
    """Build a minimal JPEG carrying an SOF0 segment with the given dimensions."""
    import struct

    # A valid-enough header for the SOF0 walker: SOI, APP0(JFIF) with a length,
    # then SOF0 whose height/width live at fixed offsets in the marker segment.
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00" + b"\x00" * 11
    sof0_payload = (
        b"\x08"                       # precision
        + struct.pack(">H", height)   # height
        + struct.pack(">H", width)    # width
        + b"\x03"                     # 3 components
        + b"\x00" * 6
    )
    return b"\xff\xd8" + app0 + b"\xff\xc0" + struct.pack(">H", len(sof0_payload) + 2) + sof0_payload


def _webp_vpx_bytes(width: int = 8, height: int = 5) -> bytes:
    """Build a VP8X WEBP header carrying the canvas dimensions."""
    import struct

    # RIFF size (ignored by the sniffer) + "WEBP" + VP8X chunk with a 10-byte
    # payload: flags(4) + canvas width-1(3) + canvas height-1(3).
    flags = 0x18  # width and height present
    payload = struct.pack("<I", flags) + struct.pack("<I", width - 1)[:3] + struct.pack("<I", height - 1)[:3]
    return b"RIFF" + struct.pack("<I", 4 + 8 + len(payload)) + b"WEBP" + b"VP8X" + struct.pack("<I", len(payload)) + payload


class TestHeaderSniffing:
    def test_sniffs_jpeg_dimensions(self, tmp_path: Path):
        from cody.images import sniff_dimensions

        p = tmp_path / "photo.jpg"
        p.write_bytes(_jpeg_bytes(6, 4))
        assert sniff_dimensions(p) == (6, 4)

    def test_sniffs_jpeg_extension(self, tmp_path: Path):
        from cody.images import sniff_dimensions

        p = tmp_path / "photo.jpeg"
        p.write_bytes(_jpeg_bytes(11, 9))
        assert sniff_dimensions(p) == (11, 9)

    def test_sniffs_webp_vpx_dimensions(self, tmp_path: Path):
        from cody.images import sniff_dimensions

        p = tmp_path / "anim.webp"
        p.write_bytes(_webp_vpx_bytes(8, 5))
        assert sniff_dimensions(p) == (8, 5)

    def test_sniff_returns_none_for_unrecognized(self, tmp_path: Path):
        from cody.images import sniff_dimensions

        p = tmp_path / "mystery.bin"
        p.write_bytes(b"\x00\x01\x02\x03" * 8)
        assert sniff_dimensions(p) is None

    def test_sniff_returns_none_for_truncated_header(self, tmp_path: Path):
        from cody.images import sniff_dimensions

        p = tmp_path / "trunc.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\n")  # magic only
        assert sniff_dimensions(p) is None


class _VisionStubLLM:
    """Bare LLM stand-in: Agent.__init__ introspects llm.chat, so a real
    attribute is required even when the stub is never called."""

    def chat(self, **kwargs):  # pragma: no cover - never called in these tests
        raise AssertionError("vision-gating tests must not call the LLM")


class TestVisionGating:
    """Gating lives on the Agent, not the registry: image_read is always
    registered, but is only advertised (and only dispatched) when the loaded
    model is detected vision-capable."""

    def test_image_read_hidden_from_specs_without_vision(self, tmp_path: Path):
        from cody.agent import Agent

        for detection in (False, None):
            agent = Agent(llm=_VisionStubLLM(),
                          tools=ToolRegistry(tmp_path, mode="build"),
                          model="test-model", vision_supported=detection)
            names = {s["function"]["name"] for s in agent._advertised_tools()}
            assert "image_read" not in names, f"vision={detection!r}"

    def test_image_read_advertised_with_vision(self, tmp_path: Path):
        from cody.agent import Agent

        agent = Agent(llm=_VisionStubLLM(),
                      tools=ToolRegistry(tmp_path, mode="build"),
                      model="test-model", vision_supported=True)
        names = {s["function"]["name"] for s in agent._advertised_tools()}
        assert "image_read" in names

    def test_stale_image_read_call_refused_without_vision(self, tmp_path: Path):
        """A stale image_read from a saved/older session is refused, not run.

        The registry still knows the tool, so the guard has to live at dispatch.
        """
        from cody.agent import Agent

        (tmp_path / "photo.png").write_bytes(_png_bytes(2, 2))
        reg = ToolRegistry(tmp_path, mode="build")
        agent = Agent(llm=_VisionStubLLM(), tools=reg, model="test-model",
                      vision_supported=False)
        msg = agent._handle_tool_call({
            "id": "call_1",
            "function": {"name": "image_read", "arguments": '{"path": "photo.png"}'},
        })
        assert "vision" in msg["content"].lower()
        assert reg.pending_images == [], "a refused call must not attach an image"

    def test_stale_image_read_call_allowed_with_vision(self, tmp_path: Path):
        from cody.agent import Agent

        (tmp_path / "photo.png").write_bytes(_png_bytes(2, 2))
        reg = ToolRegistry(tmp_path, mode="build")
        agent = Agent(llm=_VisionStubLLM(), tools=reg, model="test-model",
                      vision_supported=True)
        msg = agent._handle_tool_call({
            "id": "call_1",
            "function": {"name": "image_read", "arguments": '{"path": "photo.png"}'},
        })
        assert "Image attached" in msg["content"]
        assert len(reg.pending_images) == 1


class TestPendingImagesLifecycle:
    def test_run_clears_pending_images_per_turn(self, tmp_path: Path):
        """run() empties pending_images so images never leak into the next turn.

        Images attached during a run persist across its steps but must not be
        re-attached (or leak) on a later turn.
        """
        from types import SimpleNamespace

        from cody.agent import Agent

        (tmp_path / "photo.png").write_bytes(_png_bytes(2, 2))
        reg = ToolRegistry(tmp_path, mode="build")
        reg.dispatch("image_read", {"path": "photo.png"})
        assert len(reg.pending_images) == 1

        class OneShotLLM:
            def __init__(self):
                self.calls = 0

            def chat(self, **kwargs):
                self.calls += 1
                return SimpleNamespace(
                    message=SimpleNamespace(
                        role="assistant", content="done", tool_calls=None,
                        reasoning_content=None, finish_reason="stop"),
                    raw={"streamed": False}, usage=None, elapsed_s=1.0)

        agent = Agent(llm=OneShotLLM(), tools=reg, model="test-model")
        agent.run([{"role": "user", "content": "look"}])

        assert reg.pending_images == [], "pending_images must be cleared per turn"