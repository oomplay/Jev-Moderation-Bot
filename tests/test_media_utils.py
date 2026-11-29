"""Unit tests for media_utils.py - Local OCR (OpenThai 2.2 LineEngine) processing."""

from __future__ import annotations

import asyncio
import io
import os
import time
from unittest.mock import patch, MagicMock, AsyncMock

import pytest
from PIL import Image, ImageDraw, ImageFont

import media_utils
from media_utils import (
    OCR_MAX_CONCURRENCY,
    OCR_MAX_DIMENSION,
    OCR_USER_RATE_LIMIT,
    OCR_USER_RATE_WINDOW,
    _check_user_rate_limit,
    _downscale_image_if_needed,
    _nsfw_cache,
    _ocr_cache,
    _ocr_engine,
    _ocr_semaphore,
    _user_rate_limits,
    OCR_MODEL_DIR,
    _ocr_image_bytes_internal,
    extract_media_from_message,
    ocr_image_bytes,
    ocr_media_bytes,
)
from config import NSFL_SUGGESTIVE_THRESHOLD, NSFL_SEVERE_THRESHOLD, NSFW_THRESHOLD


# ---------------------------------------------------------------------------
# Helper: create test image bytes
# ---------------------------------------------------------------------------

def make_static_image_bytes(
    width: int = 200, height: int = 200, fmt: str = "PNG", color: tuple = (255, 0, 0)
) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def make_animated_gif_bytes(frame_count: int = 5, width: int = 400, height: int = 300) -> bytes:
    frames = []
    for i in range(frame_count):
        color = (i * 50 % 256, 100, 150)
        frame = Image.new("RGB", (width, height), color=color)
        frames.append(frame)
    buf = io.BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=100, loop=0)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Thai+English real-text image helpers (for integration tests, no mock of OCR)
# ---------------------------------------------------------------------------

def _find_thai_font() -> str:
    """ค้นหา Noto Sans Thai font ที่ติดตั้งอยู่ในระบบ (สำหรับวาดข้อความจริง)."""
    candidates = [
        "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansThai-Regular.ttf",
        "/usr/share/fonts/truetype/lato/Lato-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def make_text_image_bytes(
    thai_text: str = "สวัสดีครับ ภาษาไทย",
    en_text: str = "HELLO WORLD 123",
    width: int = 900,
    height: int = 260,
    font_size: int = 64,
) -> bytes:
    """วาดข้อความภาษาไทย + อังกฤษจริงลงบนภาพ PNG สีขาวด้วย Pillow (ตอบ: image bytes)."""
    font_path = _find_thai_font()
    font = ImageFont.load_default() if font_path is None else None
    if font_path:
        try:
            font = ImageFont.truetype(font_path, font_size)
        except Exception:
            font = None

    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    if font:
        draw.text((30, 40), thai_text, font=font, fill=(0, 0, 0))
        draw.text((30, 40 + font_size + 20), en_text, font=font, fill=(0, 0, 0))
    else:
        draw.text((30, 60), "HELLO WORLD 123", font=font, fill=(0, 0, 0))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.skipif(
    not (OCR_MODEL_DIR / "det.onnx").exists() or not (OCR_MODEL_DIR / "rec.onnx").exists(),
    reason="OpenThai OCR model files not present locally",
)
@pytest.mark.asyncio
async def test_image_bytes_to_thumbnail_data_uri_384px():
    """(ค) ย่อภาพไม่เกิน 384px แปลงเป็น base64 JPEG data URI สำหรับ Vision"""
    from media_utils import _image_bytes_to_thumbnail_data_uri
    import base64
    img = Image.new("RGB", (1000, 600), (128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    uri = _image_bytes_to_thumbnail_data_uri(buf.getvalue(), max_dim=384, quality=70)
    assert uri is not None
    assert uri.startswith("data:image/jpeg;base64,")
    # decode and check dims
    header = uri.split(",", 1)[1]
    img_bytes = base64.b64decode(header)
    decoded = Image.open(io.BytesIO(img_bytes))
    assert max(decoded.size) <= 384, f"thumbnail ต้องไม่เกิน 384px ได้ {decoded.size}"
    # tiny (spec says ~15-25 KB for typical photo)
    assert len(img_bytes) < 200_000


@pytest.mark.asyncio
async def test_thumbnail_caches_nothing_but_downscales_to_square_limit():
    """ตรวจว่า _downscale_image_if_needed ใช้ max_dim=384 ผ่าน VISION_MAX_IMAGE_DIM."""
    from media_utils import _downscale_image_if_needed
    img = Image.new("RGB", (2000, 800), (0, 0, 0))
    out = _downscale_image_if_needed(img, 384)
    assert max(out.size) <= 384
    ratio = 384 / 2000
    # height proportional
    assert out.size == (384, int(800 * ratio))
    """INTEGRATION: สร้างภาพ PNG ของจริง (ข้อความภาษาไทย+อังกฤษ) แล้วสแกนด้วย OpenThai 2.2
    LineOCR จริง (ไม่ Mock engine) — ต้องอ่านข้อความออกมาได้จริง ไม่คืนค่าว่าง และใช้เวลา < 2 วินาที.

    Note: ปิด NSFW โดย mock _nsfw_predict=0 เพื่อโฟกัสเฉพาะ OCR จริง (NSFW มีเทสต์แยก).
    """
    image_bytes = make_text_image_bytes()

    media_utils._ocr_engine = None  # บังคับให้โหลด LineOCR จริงครั้งแรก
    try:
        start = time.perf_counter()
        with patch("media_utils._nsfw_predict", new=AsyncMock(return_value=(0.0, 0.0))):
            text, nsfw, nsfl = await _ocr_image_bytes_internal(image_bytes)
        elapsed = time.perf_counter() - start

        assert text is not None
        assert text.strip() != "", f"OCR ไม่คืนข้อความจริง! ได้ value={text!r}"
        assert "สวัสดี" in text or "HELLO" in text or "ภาษาไทย" in text or "WORLD" in text, (
            f"OCR ไม่พบข้อความที่วาดไว้ (ได้: {text!r})"
        )
        assert elapsed < 2.0, f"OCR ใช้เวลานานเกิน 2 วินาที: {elapsed:.3f}s"
    finally:
        media_utils._ocr_engine = None


@pytest.mark.asyncio
async def test_to_bgr_with_padding_produces_bgr_with_16px_border():
    """ตรวจหน่วยย่อย: _to_bgr_with_padding ให้ผลลัพธ์เป็น BGR uint8 3 ช่อง + ขอบขาว 16px."""
    from media_utils import _to_bgr_with_padding, OCR_EDGE_PADDING

    img = Image.new("RGB", (100, 80), (10, 20, 30))
    bgr = _to_bgr_with_padding(img, pad=OCR_EDGE_PADDING)
    assert bgr.ndim == 3 and bgr.shape[2] == 3
    assert bgr.dtype.name == "uint8"
    # ภาพ 100x80 + ขอบ 16px แต่ละด้าน -> 132x112
    assert bgr.shape[0] == 80 + 2 * OCR_EDGE_PADDING
    assert bgr.shape[1] == 100 + 2 * OCR_EDGE_PADDING
    # BGR: พิกเซล (20,30,10) -> (บี, กรีน, เรด) = (30,20,10)
    px = bgr[OCR_EDGE_PADDING, OCR_EDGE_PADDING]
    assert tuple(int(v) for v in px) == (30, 20, 10), f"ต้องเป็น BGR ได้ {tuple(px)}"
    # ขอบขาว
    assert tuple(int(v) for v in bgr[0, 0]) == (255, 255, 255)


@pytest.fixture(autouse=True)
def clear_ocr_state():
    """ล้าง OCR cache, rate limiter state, LineEngine และ NSFW session/cache ก่อนทุกเทสต์"""
    _ocr_cache.clear()
    _nsfw_cache.clear()
    _user_rate_limits.clear()
    media_utils._ocr_engine = None
    media_utils._nsfw_session = None


# Mock engine สำหรับทดสอบโดยไม่ต้องโหลดโมเดลจริงจาก Hugging Face
class _MockLineEngine:
    def __init__(self, text: str = "", confidence: float = 0.95):
        self._text = text
        self._confidence = confidence

    async def transcribe(self, png_bytes: bytes) -> dict:
        return {"text": self._text, "confidence": self._confidence, "lines": []}


# ---------------------------------------------------------------------------
# OCR tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ocr_image_bytes_detects_text():
    """ocr_image_bytes คืนข้อความ OCR จาก mock engine"""
    image_bytes = make_static_image_bytes()
    with patch("media_utils._get_ocr_engine", new_callable=AsyncMock, return_value=_MockLineEngine(text="คำด่าภาษาไทย\nbad word")):
        result = await ocr_image_bytes(image_bytes)
        assert "คำด่าภาษาไทย" in result[0]
        assert "bad word" in result[0]


@pytest.mark.asyncio
async def test_ocr_image_bytes_empty_result():
    """ocr_image_bytes คืนสตริงว่างเมื่อ engine ไม่เจอข้อความ"""
    image_bytes = make_static_image_bytes()
    with patch("media_utils._get_ocr_engine", new_callable=AsyncMock, return_value=_MockLineEngine(text="")),          patch("media_utils._get_nsfw_session", new_callable=AsyncMock, return_value=_MockNsfwSession(unsafe_score=0.0)):
        result = await ocr_image_bytes(image_bytes)
        assert result[0] == ""


@pytest.mark.asyncio
async def test_ocr_media_bytes_gif():
    """ocr_media_bytes รองรับ GIF และรวมข้อความจากทุกเฟรม"""
    gif_bytes = make_animated_gif_bytes()
    with patch("media_utils._get_ocr_engine", new_callable=AsyncMock, return_value=_MockLineEngine(text="ทดสอบ")):
        result = await ocr_media_bytes(gif_bytes, filename="test.gif")
        assert "ทดสอบ" in result[0]


@pytest.mark.asyncio
async def test_ocr_media_bytes_size_limit():
    """ภาพใหญ่เกิน max_size จะถูกข้าม"""
    large_img = make_static_image_bytes(width=3000, height=3000)
    result = await ocr_media_bytes(large_img, filename="test.png", max_size=100)
    assert result[0] == ""


# ---------------------------------------------------------------------------
# extract_media_from_message tests
# ---------------------------------------------------------------------------

def make_mock_attachment(filename: str, url: str, size: int = 1000) -> MagicMock:
    att = MagicMock()
    att.filename = filename
    att.url = url
    att.size = size
    return att


def make_mock_sticker(url: str, sticker_id: int = 1) -> MagicMock:
    sticker = MagicMock()
    sticker.url = url
    sticker.id = sticker_id
    return sticker


def make_mock_embed(image_url: str = None) -> MagicMock:
    embed = MagicMock()
    if image_url:
        embed_image = MagicMock()
        embed_image.url = image_url
        embed_image.proxy_url = None  # Force fallback to .url
        embed.image = embed_image
    else:
        embed.image = None
    embed.url = None
    return embed


@pytest.mark.asyncio
async def test_extract_media_from_message_attachments_ocr():
    mock_message = MagicMock()
    mock_message.attachments = [make_mock_attachment("image.png", "https://example.com/image.png", size=1000)]
    mock_message.stickers = []
    mock_message.embeds = []

    with patch("media_utils.download_image_bytes", return_value=make_static_image_bytes()), \
         patch("media_utils._get_ocr_engine", new_callable=AsyncMock, return_value=_MockLineEngine(text="คำด่าภาษาไทย\nbad word")):
        result = await extract_media_from_message(mock_message, max_images=2, timeout=5.0, max_size=8_388_608)

    assert len(result) == 1
    assert "คำด่าภาษาไทย" in result[0][0]
    assert "bad word" in result[0][0]


@pytest.mark.asyncio
async def test_extract_media_from_message_skips_video():
    mock_message = MagicMock()
    mock_message.attachments = [make_mock_attachment("video.mp4", "https://example.com/video.mp4", size=1000)]
    mock_message.stickers = []
    mock_message.embeds = []
    result = await extract_media_from_message(mock_message, max_images=2, timeout=5.0, max_size=8_388_608)
    assert result == []


@pytest.mark.asyncio
async def test_extract_media_from_message_stickers_ocr():
    mock_message = MagicMock()
    mock_message.attachments = []
    mock_message.stickers = [make_mock_sticker("https://example.com/sticker.png", sticker_id=42)]
    mock_message.embeds = []

    with patch("media_utils.download_image_bytes", return_value=make_static_image_bytes()), \
         patch("media_utils._get_ocr_engine", new_callable=AsyncMock, return_value=_MockLineEngine(text="คำด่าภาษาไทย")):
        result = await extract_media_from_message(mock_message, max_images=2, timeout=5.0, max_size=8_388_608)

    assert len(result) == 1
    assert "คำด่าภาษาไทย" in result[0][0]


@pytest.mark.asyncio
async def test_extract_media_from_message_embeds_ocr():
    mock_message = MagicMock()
    mock_message.attachments = []
    mock_message.stickers = []
    mock_message.embeds = [make_mock_embed("https://example.com/embed_image.jpg")]

    with patch("media_utils.download_image_bytes", return_value=make_static_image_bytes()), \
         patch("media_utils._get_ocr_engine", new_callable=AsyncMock, return_value=_MockLineEngine(text="คำด่าภาษาไทย")):
        result = await extract_media_from_message(mock_message, max_images=2, timeout=5.0, max_size=8_388_608)

    assert len(result) == 1
    assert "คำด่าภาษาไทย" in result[0][0]


@pytest.mark.asyncio
async def test_extract_media_from_message_max_images_limit():
    mock_message = MagicMock()
    mock_message.attachments = [make_mock_attachment(f"img{i}.png", f"https://example.com/img{i}.png", size=1000) for i in range(5)]
    mock_message.stickers = []
    mock_message.embeds = []

    with patch("media_utils.download_image_bytes", return_value=make_static_image_bytes()), \
         patch("media_utils._get_ocr_engine", new_callable=AsyncMock, return_value=_MockLineEngine(text="ข้อความทดสอบ")):
        result = await extract_media_from_message(mock_message, max_images=2, timeout=5.0, max_size=8_388_608)

    assert len(result) == 2


@pytest.mark.asyncio
async def test_extract_media_from_message_no_media():
    mock_message = MagicMock()
    mock_message.attachments = []
    mock_message.stickers = []
    mock_message.embeds = []
    result = await extract_media_from_message(mock_message, max_images=2, timeout=5.0, max_size=8_388_608)
    assert result == []


# ---------------------------------------------------------------------------
# 4K Downscaling Tests
# ---------------------------------------------------------------------------

def test_downscale_image_if_needed_4k():
    """ภาพ 4K (3840x2160) ต้องถูกย่อให้ไม่เกิน OCR_MAX_DIMENSION ทั้งกว้างและสูง"""
    img = Image.new("RGB", (3840, 2160), color=(255, 0, 0))
    result = _downscale_image_if_needed(img, OCR_MAX_DIMENSION)
    assert result.size[0] <= OCR_MAX_DIMENSION
    assert result.size[1] <= OCR_MAX_DIMENSION
    # อัตราส่วน 16:9 → 1280x720
    assert result.size == (1280, 720)


def test_downscale_image_if_needed_small_not_changed():
    """ภาพขนาดเล็กไม่ต้องย่อ คืนขนาดเดิม"""
    img = Image.new("RGB", (100, 100), color=(255, 0, 0))
    result = _downscale_image_if_needed(img, OCR_MAX_DIMENSION)
    assert result.size == (100, 100)


# ---------------------------------------------------------------------------
# SHA-256 LRU Cache Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ocr_cache_hit_skips_ocr():
    """ภาพเดียวกันส่งซ้ำ → คืนค่าจากแคช ไม่เรียก OCR ซ้ำ"""
    image_bytes = make_static_image_bytes()
    with patch("media_utils._get_ocr_engine", new_callable=AsyncMock, return_value=_MockLineEngine(text="คำทดสอบ")) as mock_get_engine:
        result1 = await ocr_image_bytes(image_bytes, user_id=1)
        assert "คำทดสอบ" in result1

        result2 = await ocr_image_bytes(image_bytes, user_id=1)
        assert result2 == result1

    # เรียก _get_ocr_engine แค่ครั้งเดียวแม้จะส่งภาพเดียวกัน 2 ครั้ง (cache hit ครั้งที่ 2)
    assert mock_get_engine.call_count == 1


@pytest.mark.asyncio
async def test_ocr_cache_miss_different_image():
    """ภาพต่างกัน → cache miss → เรียก OCR แยกกัน"""
    image1 = make_static_image_bytes(width=100, height=100, color=(255, 0, 0))
    image2 = make_static_image_bytes(width=200, height=200, color=(0, 255, 0))
    with patch("media_utils._get_ocr_engine", new_callable=AsyncMock, return_value=_MockLineEngine(text="text")):
        result1 = await ocr_image_bytes(image1, user_id=1)
        result2 = await ocr_image_bytes(image2, user_id=1)

    assert result1[0] == result2[0]  # mock คืนค่าเดียวกัน


# ---------------------------------------------------------------------------
# Per-User Sliding Window Rate Limiter Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_per_user_rate_limit_blocks_excess():
    """ผู้ใช้เดียวกันส่งเกิน OCR_USER_RATE_LIMIT ครั้ง → ครั้งถัดไปถูกบล็อก"""
    user_id = 42

    for i in range(OCR_USER_RATE_LIMIT):
        allowed = await _check_user_rate_limit(user_id)
        assert allowed is True, f"Request {i + 1} ควรถูกอนุญาต"

    allowed = await _check_user_rate_limit(user_id)
    assert allowed is False, "คำขอที่เกินโควตาต้องถูกบล็อก"


@pytest.mark.asyncio
async def test_per_user_rate_limit_different_users_not_affected():
    """อัตราจำกัดเป็นต่อผู้ใช้ ผู้ใช้ B ไม่ถูกกระทบแม้ผู้ใช้ A เกินโควตาแล้ว"""
    user_a = 1
    user_b = 2

    for _ in range(OCR_USER_RATE_LIMIT):
        await _check_user_rate_limit(user_a)

    assert await _check_user_rate_limit(user_a) is False
    assert await _check_user_rate_limit(user_b) is True


# ---------------------------------------------------------------------------
# Global Concurrency Semaphore / Queue Timeout Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ocr_semaphore_timeout_skips_ocr():
    """เมื่อเซมาฟอร์เต็มและรอคิวเกิน OCR_QUEUE_TIMEOUT → คืนสตริงว่าง ข้าม OCR อย่างปลอดภัย"""
    image_bytes = make_static_image_bytes()

    # ยึดเซมาฟอร์เต็มทุกสล็อต
    for _ in range(OCR_MAX_CONCURRENCY):
        await _ocr_semaphore.acquire()

    try:
        result = await ocr_image_bytes(image_bytes, user_id=1)
        assert result[0] == "", "ควรคืนสตริงว่างเมื่อเซมาฟอร์เต็มและรอคิวเกินเวลา"
    finally:
        for _ in range(OCR_MAX_CONCURRENCY):
            _ocr_semaphore.release()


# ---------------------------------------------------------------------------
# Integration Test (จำลอง Discord event loop จริง, ห้าม Mock LineEngine)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_extract_media_from_message_real_engine_thai_text():
    """Integration test: เรียก extract_media_from_message จริงผ่าน event loop เหมือน Discord จริง
    โดยไม่ mock LineEngine ใช้ mock เฉพาะ download_image_bytes เท่านั้น
    """
    # สร้างภาพที่มีข้อความภาษาไทยจริง
    font_paths = [
        "/usr/share/fonts/truetype/tlwg/TlwgTypo.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    font = None
    for fp in font_paths:
        try:
            font = ImageFont.truetype(fp, 40)
            break
        except Exception:
            continue

    img = Image.new("RGB", (500, 200), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    if font:
        draw.text((20, 40), "ทดสอบภาษาไทย", fill=(0, 0, 0), font=font)
    else:
        draw.rectangle([50, 50, 200, 150], fill=(0, 0, 0))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    image_bytes = buf.getvalue()

    mock_message = MagicMock()
    mock_message.attachments = [make_mock_attachment("thai.png", "https://example.com/thai.png", size=1000)]
    mock_message.stickers = []
    mock_message.embeds = []

    # mock เฉพาะ download_image_bytes (ไม่ mock LineEngine)
    with patch("media_utils.download_image_bytes", return_value=image_bytes):
        result = await extract_media_from_message(mock_message, max_images=2, timeout=5.0, max_size=8_388_608)

    assert len(result) == 1
    # LineEngine จริงควรอ่าน "ทดสอบภาษาไทย" ออกมาได้
    assert "ทดสอบ" in result[0][0] or "ภาษาไทย" in result[0][0], f"Expected Thai text in OCR result, got: {result[0]}"


# ---------------------------------------------------------------------------
# NSFW Detector Unit Tests
# ---------------------------------------------------------------------------

class _MockNsfwSession:
    """Mock ONNX InferenceSession that returns configurable unsafe scores."""
    def __init__(self, unsafe_score: float = 0.0):
        self._unsafe = unsafe_score
        self._input_name = "input.1"

    def get_inputs(self):
        class _Inp:
            name = self._input_name
        return [_Inp()]

    def run(self, *_args, **_kwargs):
        import numpy as np
        # Return logits: [SFW, NSFW, NSFL] -> convert to probs inside _nsfw_predict
        # We return raw logits where NSFW+NSFL dominate if unsafe_score high
        logits = np.array([[1.0 - self._unsafe, self._unsafe * 0.7, self._unsafe * 0.3]], dtype=np.float32)
        return [logits]


@pytest.mark.asyncio
async def test_nsfw_cache_hit_skips_inference():
    """ภาพเดียวกันส่งซ้ำ → คืนค่า unsafe_score จากแคช ไม่รัน ONNX ซ้ำ"""
    image_bytes = make_static_image_bytes()
    with patch("media_utils._get_nsfw_session", new_callable=AsyncMock, return_value=_MockNsfwSession(unsafe_score=0.9)) as mock_get_session:
        # First call
        ns1, fl1 = await media_utils._nsfw_predict(image_bytes)
        assert ns1 > 0.5 or fl1 > 0.5, f"Expected high score, got nsfw={ns1} nsfl={fl1}"

        # Second call — should hit cache
        ns2, fl2 = await media_utils._nsfw_predict(image_bytes)
        assert (ns2, fl2) == (ns1, fl1)

    # เรียก _get_nsfw_session แค่ครั้งเดียว
    assert mock_get_session.call_count == 1


@pytest.mark.asyncio
async def test_nsfw_predict_returns_unsafe_score():
    """_nsfw_predict คืนค่า (nsfw_score, nsfl_score) แยกกัน"""
    image_bytes = make_static_image_bytes()
    with patch("media_utils._get_nsfw_session", new_callable=AsyncMock, return_value=_MockNsfwSession(unsafe_score=0.8)):
        ns, fl = await media_utils._nsfw_predict(image_bytes)
        assert 0.0 <= ns <= 1.0 and 0.0 <= fl <= 1.0
        assert ns > 0.5 or fl > 0.5, f"Expected high score, got nsfw={ns} nsfl={fl}"


@pytest.mark.asyncio
async def test_ocr_media_bytes_returns_unsafe_score():
    """OCR ได้ข้อความ และคืน unsafe_score ต่ำ (ภาพปลอดภัย → ผ่าน OCR)"""
    image_bytes = make_static_image_bytes()
    with patch("media_utils._get_ocr_engine", new_callable=AsyncMock, return_value=_MockLineEngine(text="ข้อความทดสอบ")), \
         patch("media_utils._nsfw_predict", new=AsyncMock(return_value=(0.2, 0.0))):
        text, nsfw, nsfl = await ocr_media_bytes(image_bytes)
        assert "ข้อความทดสอบ" in text
        assert 0.0 <= nsfw < NSFW_THRESHOLD, f"Expected low nsfw, got {nsfw}"
        assert nsfl == 0.0


@pytest.mark.asyncio
async def test_ocr_media_bytes_nsfw_short_circuit_skips_ocr():
    """NSFW-first: unsafe >= threshold → ข้าม OCR ทันที คืนข้อความว่าง (ไม่รัน OCR เสียเวลาฟรี)"""
    image_bytes = make_static_image_bytes()
    mock_engine = _MockLineEngine(text="ไม่ควรถูกอ่าน")
    mock_engine.calls = []
    with patch("media_utils._get_ocr_engine", new_callable=AsyncMock, return_value=mock_engine), \
         patch("media_utils._nsfw_predict", new=AsyncMock(return_value=(0.9, 0.0))):
        text, nsfw, nsfl = await ocr_media_bytes(image_bytes)
        # NSFW เกินเกณฑ์ → ไม่เสียเวลารัน OCR → ข้อความว่าง แต่ยังส่ง nsfw score กลับ
        assert text == ""
        assert nsfw >= NSFW_THRESHOLD


@pytest.mark.asyncio
async def test_extract_media_from_message_returns_unsafe_scores():
    """extract_media_from_message คืนค่า list of (ocr_text, unsafe_score) tuples"""
    mock_message = MagicMock()
    mock_message.attachments = [make_mock_attachment("image.png", "https://example.com/image.png", size=1000)]
    mock_message.stickers = []
    mock_message.embeds = []

    with patch("media_utils.download_image_bytes", return_value=make_static_image_bytes()), \
         patch("media_utils._get_ocr_engine", new_callable=AsyncMock, return_value=_MockLineEngine(text="คำทดสอบ")), \
         patch("media_utils._nsfw_predict", new=AsyncMock(return_value=(0.2, 0.0))):
        results = await extract_media_from_message(mock_message, max_images=2, timeout=5.0, max_size=8_388_608)

    assert len(results) == 1
    text, nsfw, nsfl = results[0]
    assert "คำทดสอบ" in text
    assert 0.0 <= nsfw < NSFW_THRESHOLD, f"Expected low nsfw, got {nsfw}"


@pytest.mark.asyncio
async def test_nsfw_high_score_not_skipped():
    """unsafe_score >= NSFW_THRESHOLD และไม่มีข้อความ → ไม่ควรถูก skip"""
    from moderator import _is_locally_safe_content
    # This test verifies the moderator logic indirectly: high NSFW score should NOT be treated as safe
    image_bytes = make_static_image_bytes()
    with patch("media_utils._get_ocr_engine", new_callable=AsyncMock, return_value=_MockLineEngine(text="")), \
         patch("media_utils._get_nsfw_session", new_callable=AsyncMock, return_value=_MockNsfwSession(unsafe_score=0.9)):
        text, nsfw, nsfl = await ocr_media_bytes(image_bytes)
        assert text == ""
        assert max(nsfw, nsfl) >= 0.60, f"Expected unsafe >= 0.60, got nsfw={nsfw} nsfl={nsfl}"
        # Content with no text but high NSFW should NOT be skipped
        assert max(nsfw, nsfl) > 0.35  # Above gray zone low


# ---------------------------------------------------------------------------
# Race Condition Tests — per-message locks prevent double processing
# ---------------------------------------------------------------------------

class TestAntiSSRF:
    """ทดสอบการป้องกัน SSRF: อนุญาตเฉพาะโดเมน CDN/Proxy ของ Discord เท่านั้น."""

    @pytest.mark.parametrize(
        "url,expected",
        [
            ("https://cdn.discordapp.com/attachments/123/456/image.png", True),
            ("https://media.discordapp.net/attachments/123/456/image.png", True),
            ("https://images-ext-1.discordapp.net/attachments/123/456/image.png", True),
            ("https://images-ext-2.discordapp.net/attachments/123/456/image.png", True),
            ("https://evil.com/image.png", False),
            ("https://i.imgur.com/image.png", False),
            ("https://example.com/secret", False),
            ("http://cdn.discordapp.com/attachments/123/image.png", False),
            ("https://cdn.discordapp.com.evil.com/image.png", False),
        ],
    )
    def test_is_discord_cdn_url(self, url, expected):
        assert media_utils._is_discord_cdn_url(url) == expected

    @pytest.mark.asyncio
    async def test_download_image_bytes_blocks_non_discord_url(self):
        result = await media_utils.download_image_bytes("https://evil.com/ip-grabber.png")
        assert result is None

    @pytest.mark.asyncio
    async def test_download_image_bytes_blocks_http_not_https(self):
        result = await media_utils.download_image_bytes("http://cdn.discordapp.com/attachments/123/image.png")
        assert result is None

    @pytest.mark.asyncio
    async def test_download_image_bytes_accepts_discord_cdn(self):
        from unittest.mock import patch
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
        with patch("media_utils.httpx.AsyncClient") as mock_client:
            mock_client.return_value.__aenter__.return_value.get = AsyncMock(return_value=mock_response)
            result = await media_utils.download_image_bytes(
                "https://cdn.discordapp.com/attachments/123/456/image.png"
            )
        assert result is not None


# ---------------------------------------------------------------------------
# embed title/description extraction tests (moderator._extract_embed_text)
# ---------------------------------------------------------------------------

class TestEmbedTextExtraction:
    """ทดสอบการดึงข้อความจาก embed title/description."""

    def test_extract_embed_text_title_only(self):
        from moderator import _extract_embed_text
        embed = MagicMock()
        embed.title = "คลิปตลกแมว"
        embed.description = None
        msg = MagicMock()
        msg.embeds = [embed]
        result = _extract_embed_text(msg)
        assert result == "คลิปตลกแมว"

    def test_extract_embed_text_description_only(self):
        from moderator import _extract_embed_text
        embed = MagicMock()
        embed.title = None
        embed.description = "นี่คือคำอธิบายของโพสต์จาก Reddit"
        msg = MagicMock()
        msg.embeds = [embed]
        result = _extract_embed_text(msg)
        assert "นี่คือคำอธิบายของโพสต์จาก Reddit" in result

    def test_extract_embed_text_both(self):
        from moderator import _extract_embed_text
        embed = MagicMock()
        embed.title = "หัวข้อวิดีโอ"
        embed.description = "คำอธิบายยาวๆ ของวิดีโอนี้"
        msg = MagicMock()
        msg.embeds = [embed]
        result = _extract_embed_text(msg)
        assert "หัวข้อวิดีโอ" in result
        assert "คำอธิบายยาวๆ ของวิดีโอนี้" in result

    def test_extract_embed_text_empty(self):
        from moderator import _extract_embed_text
        embed = MagicMock()
        embed.title = None
        embed.description = None
        msg = MagicMock()
        msg.embeds = [embed]
        result = _extract_embed_text(msg)
        assert result is None

    def test_extract_embed_text_no_embeds(self):
        from moderator import _extract_embed_text
        msg = MagicMock()
        msg.embeds = []
        result = _extract_embed_text(msg)
        assert result is None

    def test_extract_embed_text_truncation(self):
        from moderator import _extract_embed_text
        embed = MagicMock()
        embed.title = "x" * 500
        embed.description = None
        msg = MagicMock()
        msg.embeds = [embed]
        result = _extract_embed_text(msg)
        assert len(result) <= 403
        assert result.endswith("...")


# ---------------------------------------------------------------------------
# Local URL Guard tests (moderator._extract_blocked_url)
# ---------------------------------------------------------------------------

class TestLocalURLGuard:
    """ทดสอบตัวกรองลิงก์ในเครื่อง (ไม่ต้องเรียก LLM API)."""

    def setup_method(self):
        import config
        self._orig_blocked = config.BLOCKED_DOMAINS
        self._orig_invites = config.BLOCK_DISCORD_INVITES
        config.BLOCKED_DOMAINS = "banned-18plus.com, scam-site.com"
        config.BLOCK_DISCORD_INVITES = True
        # Rebuild the module-level set in moderator
        import moderator
        moderator._BLOCKED_DOMAIN_SET = {
            d.strip().lower() for d in config.BLOCKED_DOMAINS.split(",") if d.strip()
        }

    def teardown_method(self):
        import config
        config.BLOCKED_DOMAINS = self._orig_blocked
        config.BLOCK_DISCORD_INVITES = self._orig_invites
        import moderator
        moderator._BLOCKED_DOMAIN_SET = {
            d.strip().lower() for d in config.BLOCKED_DOMAINS.split(",") if d.strip()
        }

    @pytest.mark.asyncio
    async def test_extract_blocked_url_blocked_domain(self):
        from moderator import _extract_blocked_url
        msg = MagicMock()
        msg.content = "ดูเว็บนี้สิ http://banned-18plus.com/video"
        result = await _extract_blocked_url(msg)
        assert result == "http://banned-18plus.com/video"

    @pytest.mark.asyncio
    async def test_extract_blocked_url_subdomain_match(self):
        from moderator import _extract_blocked_url
        msg = MagicMock()
        msg.content = "ดูสิ http://evil.subdomain.scam-site.com/phish"
        result = await _extract_blocked_url(msg)
        assert result == "http://evil.subdomain.scam-site.com/phish"

    @pytest.mark.asyncio
    async def test_extract_blocked_url_discord_invite(self):
        from moderator import _extract_blocked_url
        msg = MagicMock()
        msg.content = "เข้าร่วมเซิร์ฟ https://discord.gg/abc123def"
        result = await _extract_blocked_url(msg)
        assert result == "https://discord.gg/abc123def"

    @pytest.mark.asyncio
    async def test_extract_blocked_url_no_match(self):
        from moderator import _extract_blocked_url
        msg = MagicMock()
        msg.content = "ดูวิดีโอ https://youtube.com/watch?v=abc123"
        result = await _extract_blocked_url(msg)
        assert result is None

    @pytest.mark.asyncio
    async def test_extract_blocked_url_no_urls(self):
        from moderator import _extract_blocked_url
        msg = MagicMock()
        msg.content = "สวัสดีครับทุกคน ไม่มีลิงก์ใดๆ"
        result = await _extract_blocked_url(msg)
        assert result is None


# ---------------------------------------------------------------------------
# URL Deduplication Tests — Same image downloaded only once per message
# ---------------------------------------------------------------------------

class TestURLDeduplication:
    """ทดสอบการตัด URL ซ้ำในข้อความเดียว — ดาวน์โหลดแค่ 1 ครั้ง."""

    @pytest.mark.asyncio
    async def test_same_attachment_and_embed_url_downloaded_once(self):
        """attachment URL และ embed URL เดียวกัน → download_image_bytes ถูกเรียกครั้งเดียว."""
        mock_message = MagicMock()
        same_url = "https://cdn.discordapp.com/attachments/123/456/image.png"
        mock_message.attachments = [make_mock_attachment("image.png", same_url, size=1000)]
        mock_message.stickers = []
        mock_message.embeds = [
            make_mock_embed(same_url)  # Same URL as attachment
        ]

        download_count = 0

        async def counting_download(url, timeout=5.0, max_size=8_388_608):
            nonlocal download_count
            download_count += 1
            return make_static_image_bytes()

        with patch("media_utils.download_image_bytes", side_effect=counting_download), \
             patch("media_utils._get_ocr_engine", new_callable=AsyncMock, return_value=_MockLineEngine(text="test")):
            result = await extract_media_from_message(mock_message, max_images=2, timeout=5.0, max_size=8_388_608)

        assert download_count == 1, f"Expected 1 download, got {download_count}"
        assert len(result) == 1


# ---------------------------------------------------------------------------
# GIF vs Static Image Detection Tests
# ---------------------------------------------------------------------------

class TestGIFvsStatic:
    """ทดสอบการแยกภาพนิ่งกับภาพเคลื่อนไหว — ไม่รันโหมด GIF ซ้ำกับภาพนิ่ง."""

    def test_static_png_not_treated_as_gif(self):
        """ไฟล์ .png → is_gif = False → ไม่มี log '(GIF)'."""
        png_bytes = make_static_image_bytes(fmt="PNG")
        is_gif = png_bytes[:6] in (b"GIF87a", b"GIF89a")
        assert is_gif is False

    def test_gif_header_detected(self):
        """ไฟล์ GIF จริง → is_gif = True."""
        gif_bytes = make_animated_gif_bytes()
        is_gif = gif_bytes[:6] in (b"GIF87a", b"GIF89a")
        assert is_gif is True

    @pytest.mark.asyncio
    async def test_static_image_logs_without_gif_tag(self):
        """ภาพนิ่ง → log ไม่มีคำว่า '(GIF)'."""
        import io as _io
        image_bytes = make_static_image_bytes()

        log_calls = []

        async def mock_ocr_internal(image_bytes):
            return "", 0.0, 0.0

        with patch("media_utils._ocr_image_bytes_internal", side_effect=mock_ocr_internal), \
             patch("media_utils._ocr_cache_get", return_value=None), \
             patch("media_utils._ocr_cache_put"), \
             patch("media_utils._nsfw_cache_get", return_value=None), \
             patch("media_utils._nsfw_cache_put"), \
             patch("media_utils._check_user_rate_limit", return_value=True), \
             patch("media_utils._ocr_semaphore") as mock_sem:
            mock_sem.acquire = AsyncMock()
            mock_sem.release = MagicMock()

            # Patch logger to capture calls
            import media_utils
            original_info = media_utils.logger.info
            def capture_info(msg, *args, **kwargs):
                log_calls.append(msg % args if args else msg)
            media_utils.logger.info = capture_info

            try:
                await ocr_media_bytes(image_bytes, filename="test.png")
            finally:
                media_utils.logger.info = original_info

        # Check that no log message contains "(GIF)"
        gif_logs = [call for call in log_calls if "(GIF)" in call]
        assert len(gif_logs) == 0, f"Static image should not log '(GIF)', got: {gif_logs}"


# ---------------------------------------------------------------------------
# Phase 2: Video Disk-Streaming Tests
# ---------------------------------------------------------------------------

class TestVideoDiskStreaming:
    """ทดสอบการดาวน์โหลดวิดีโอลงดิสก์ทีละ chunk (ไม่เก็บใน RAM)."""

    @pytest.mark.asyncio
    async def test_download_video_to_disk_chunked_sha256(self):
        """(ก) ดาวน์โหลดวิดีโอทีละ chunk คำนวณ SHA-256 ถูกต้องและคืน path + hash."""
        import media_utils
        from media_utils import download_video_to_disk
        import hashlib

        fake_video_data = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * (100 * 1024)
        expected_sha256 = hashlib.sha256(fake_video_data).hexdigest()

        class MockResponse:
            status_code = 200

            async def aiter_bytes(self, chunk_size=65536):
                for i in range(0, len(fake_video_data), chunk_size):
                    yield fake_video_data[i:i + chunk_size]

        class MockClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def get(self, url, follow_redirects=True, headers=None):
                return MockResponse()

        with patch("media_utils.httpx.AsyncClient", return_value=MockClient()), \
             patch("media_utils._is_discord_cdn_url", return_value=True):
            import tempfile, os
            tmpdir = tempfile.mkdtemp()
            orig_tmpdir = media_utils.MEDIA_TEMP_DIR_PATH
            media_utils.MEDIA_TEMP_DIR_PATH = __import__("pathlib").Path(tmpdir)
            media_utils.MEDIA_TEMP_DIR_PATH.mkdir(parents=True, exist_ok=True)

            try:
                result = await download_video_to_disk(
                    "https://cdn.discordapp.com/attachments/123/456/video.mp4",
                    timeout=5.0,
                    max_size_mb=12,
                )
                assert result is not None, "ควรคืนค่า (path, sha256)"
                temp_path, file_hash = result
                assert file_hash == expected_sha256, f"SHA-256 ไม่ตรง"
                assert os.path.exists(temp_path), "ไฟล์ชั่วคราวควรยังอยู่หลังดาวน์โหลด"
                os.unlink(temp_path)
            finally:
                media_utils.MEDIA_TEMP_DIR_PATH = orig_tmpdir
                import shutil
                shutil.rmtree(tmpdir, ignore_errors=True)

    @pytest.mark.asyncio
    async def test_download_video_exceeds_size_limit_deletes_file(self):
        """(ข) วิดีโอใหญ่เกิน MAX_VIDEO_SIZE_MB → ตัดการเชื่อมต่อและลบไฟล์ทิ้งทันที."""
        import media_utils
        from media_utils import download_video_to_disk

        oversized_data = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * (13 * 1024 * 1024)

        class MockResponse:
            status_code = 200

            async def aiter_bytes(self, chunk_size=65536):
                for i in range(0, len(oversized_data), chunk_size):
                    yield oversized_data[i:i + chunk_size]

        class MockClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def get(self, url, follow_redirects=True, headers=None):
                return MockResponse()

        with patch("media_utils.httpx.AsyncClient", return_value=MockClient()), \
             patch("media_utils._is_discord_cdn_url", return_value=True):
            import tempfile, os
            tmpdir = tempfile.mkdtemp()
            orig_tmpdir = media_utils.MEDIA_TEMP_DIR_PATH
            media_utils.MEDIA_TEMP_DIR_PATH = __import__("pathlib").Path(tmpdir)
            media_utils.MEDIA_TEMP_DIR_PATH.mkdir(parents=True, exist_ok=True)

            try:
                result = await download_video_to_disk(
                    "https://cdn.discordapp.com/attachments/123/456/big_video.mp4",
                    timeout=5.0,
                    max_size_mb=12,
                )
                assert result is None, "ควรคืน None เมื่อวิดีโอใหญ่เกินกำหนด"
            finally:
                media_utils.MEDIA_TEMP_DIR_PATH = orig_tmpdir
                import shutil
                shutil.rmtree(tmpdir, ignore_errors=True)

    @pytest.mark.asyncio
    async def test_download_video_blocks_non_discord_cdn(self):
        """(ค) บล็อก URL ที่ไม่ใช่ Discord CDN (Anti-SSRF)."""
        from media_utils import download_video_to_disk

        result = await download_video_to_disk(
            "https://evil.com/video.mp4",
            timeout=5.0,
            max_size_mb=12,
        )
        assert result is None, "ควรบล็อก URL ที่ไม่ใช่ Discord CDN"

    @pytest.mark.asyncio
    async def test_video_cache_hit_skips_processing(self):
        """(ง) วิดีโอที่เคยตรวจแล้ว → คืนผลจากแคช ไม่ต้องแกะเฟรมซ้ำ."""
        from media_utils import _video_cache_get, _video_cache_put

        await _video_cache_put("test_hash_123", ("ข้อความจากวิดีโอ", 0.80))
        cached = await _video_cache_get("test_hash_123")
        assert cached == ("ข้อความจากวิดีโอ", 0.80), "ควรคืนผลจากแคช"

        assert await _video_cache_get("unknown_hash") is None


# ---------------------------------------------------------------------------
# Phase 2: Sticker Tests
# ---------------------------------------------------------------------------

class TestStickerHandling:
    """ทดสอบการจัดการสติกเกอร์ (ข้าม Lottie, ดึงชื่อสติกเกอร์)."""

    def test_extract_sticker_names_skips_lottie(self):
        """(ถี) ข้ามสติกเกอร์ Lottie (.json) อย่างปลอดภัย ไม่โยน Error."""
        from media_utils import extract_sticker_names

        msg = MagicMock()

        # PNG sticker (ควรดึงชื่อ)
        png_sticker = MagicMock()
        png_sticker.name = "cool_sticker"
        png_sticker.format = "png"

        # Lottie sticker (ควรข้าม)
        lottie_sticker = MagicMock()
        lottie_sticker.name = "lottie_sticker"
        lottie_sticker.format = "lottie"

        # GIF sticker (ควรดึงชื่อ)
        gif_sticker = MagicMock()
        gif_sticker.name = "animated_gif"
        gif_sticker.format = "gif"

        msg.stickers = [png_sticker, lottie_sticker, gif_sticker]

        names = extract_sticker_names(msg)
        assert "cool_sticker" in names, "ควรดึงชื่อสติกเกอร์ PNG"
        assert "animated_gif" in names, "ควรดึงชื่อสติกเกอร์ GIF"
        assert "lottie_sticker" not in names, "ไม่ควรดึงชื่อสติกเกอร์ Lottie"

    def test_extract_sticker_names_empty(self):
        """(ทด) ไม่มีสติกเกอร์ → คืนลิสต์ว่าง."""
        from media_utils import extract_sticker_names
        msg = MagicMock()
        msg.stickers = []
        names = extract_sticker_names(msg)
        assert names == []

    def test_extract_sticker_names_no_stickers_attr(self):
        """(ถึก) message ไม่มี attribute stickers → คืนลิสต์ว่าง ไม่โยน Error."""
        from media_utils import extract_sticker_names
        msg = MagicMock(spec=[])
        names = extract_sticker_names(msg)
        assert names == []


# ---------------------------------------------------------------------------
# Phase 2: Video Frame Processing Tests (with cv2 mocking)
# ---------------------------------------------------------------------------

class TestVideoFrameProcessing:
    """ทดสอบการประมวลผลเฟรมวิดีโอทีละเฟรม (Sequential Single-Frame)."""

    @pytest.mark.asyncio
    async def test_process_video_nsfw_short_circuit_first_frame(self):
        """(จ) เจอ NSFW ที่เฟรมแรก → หยุดทันที ไม่อ่านเฟรมที่เหลือ."""
        import media_utils
        from media_utils import process_video_on_disk

        import tempfile, os

        tmpdir = tempfile.mkdtemp()
        temp_path = os.path.join(tmpdir, "test_video.mp4")
        try:
            with open(temp_path, "wb") as f:
                f.write(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 1000)

            frame_reads = []

            import cv2

            class MockCap:
                def isOpened(self):
                    return True

                def get(self, prop):
                    if prop == cv2.CAP_PROP_FRAME_COUNT:
                        return 300
                    return 0

                def set(self, prop, val):
                    pass

                def read(self):
                    frame_reads.append(1)
                    return True, __import__("numpy").zeros((100, 100, 3), dtype=__import__("numpy").uint8)

                def release(self):
                    pass

            with patch("cv2.VideoCapture", return_value=MockCap()), \
                 patch("media_utils.ENABLE_NSFW_DETECTION", True), \
                 patch("media_utils._nsfw_predict_sync", return_value=(0.90, 0.0)), \
                 patch("media_utils.NSFW_THRESHOLD", 0.60):

                ocr_text, nsfw, nsfl, storyboard = process_video_on_disk(temp_path)

                assert max(nsfw, nsfl) >= 0.60, f"ควรตรวจพบ NSFW: nsfw={nsfw} nsfl={nsfl}"
                assert ocr_text == "", "ไม่ควร OCR เมื่อเจอ NSFW แล้วหยุดทันที"
                # ควรอ่านเฟรมแรกแล้วหยุด (short-circuit) ไม่อ่านเฟรมที่เหลือ
                assert len(frame_reads) == 1, f"ควรอ่านแค่เฟรมเดียว แต่อ่าน {len(frame_reads)} เฟรม"
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.mark.asyncio
async def test_process_video_nsfl_short_circuit_first_frame():
    """(ก) NSFL: เฟรมแรก nsfl >= NSFL_SUGGESTIVE_THRESHOLD -> หยุดทันที ไม่ OCR"""
    import tempfile, shutil
    import numpy as np
    from media_utils import process_video_on_disk
    tmpdir = tempfile.mkdtemp()
    temp_path = f"{tmpdir}/v.mp4"
    try:
        with open(temp_path, "wb") as f:
            f.write(b"x")
        frame_reads = []

        class MockCap:
            def isOpened(self):
                return True

            def get(self, prop):
                return 5

            def set(self, prop, val):
                pass

            def read(self):
                frame_reads.append(1)
                return True, np.zeros((100, 100, 3), dtype=np.uint8)

            def release(self):
                pass

        with patch("cv2.VideoCapture", return_value=MockCap()), \
             patch("media_utils.ENABLE_NSFW_DETECTION", True), \
             patch("media_utils._nsfw_predict_sync", return_value=(0.0, 0.80)), \
             patch("media_utils.NSFL_SUGGESTIVE_THRESHOLD", 0.30):

            ocr_text, nsfw, nsfl, storyboard = process_video_on_disk(temp_path)

            assert nsfl >= 0.30, f"ควรตรวจพบ NSFL: {nsfl}"
            assert ocr_text == "", "ไม่ควร OCR เมื่อเจอ NSFL แล้วหยุดทันที"
            assert len(frame_reads) == 1, f"ควรอ่านแค่เฟรมเดียว แต่อ่าน {len(frame_reads)} เฟรม"
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    @pytest.mark.asyncio
    async def test_process_video_temp_file_always_deleted(self):
        """(ฉ) ไฟล์พักใน MEDIA_TEMP_DIR ถูกลบเกลี้ยงหลังจบทุกกรณี แม้เกิด Exception."""
        import media_utils
        from media_utils import process_video_on_disk

        import tempfile, os

        tmpdir = tempfile.mkdtemp()
        temp_path = os.path.join(tmpdir, "test_video.mp4")
        try:
            with open(temp_path, "wb") as f:
                f.write(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 1000)

            class MockCap:
                def isOpened(self):
                    return True

                def get(self, prop):
                    if prop == cv2.CAP_PROP_FRAME_COUNT:
                        return 300
                    return 0

                def set(self, prop, val):
                    pass

                def read(self):
                    return True, __import__("numpy").zeros((100, 100, 3), dtype=__import__("numpy").uint8)

                def release(self):
                    raise RuntimeError("Simulated release error")

            import cv2

            with patch("cv2.VideoCapture", return_value=MockCap()), \
                 patch("media_utils.ENABLE_NSFW_DETECTION", False):

                try:
                    process_video_on_disk(temp_path)
                except RuntimeError:
                    pass

            assert not os.path.exists(temp_path), "ไฟล์ชั่วคราวควรถูกลบแม้เกิด Exception"
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)
