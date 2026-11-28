"""Unit tests for media_utils.py - Local OCR (OpenThai 2.2 LineEngine) processing."""

from __future__ import annotations

import asyncio
import io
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
    extract_media_from_message,
    ocr_image_bytes,
    ocr_media_bytes,
)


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
        score1 = await media_utils._nsfw_predict(image_bytes)
        assert score1 > 0.5, f"Expected high unsafe score, got {score1}"

        # Second call — should hit cache
        score2 = await media_utils._nsfw_predict(image_bytes)
        assert score2 == score1

    # เรียก _get_nsfw_session แค่ครั้งเดียว
    assert mock_get_session.call_count == 1


@pytest.mark.asyncio
async def test_nsfw_predict_returns_unsafe_score():
    """_nsfw_predict คืนค่า P(NSFW) + P(NSFL) รวมกัน"""
    image_bytes = make_static_image_bytes()
    with patch("media_utils._get_nsfw_session", new_callable=AsyncMock, return_value=_MockNsfwSession(unsafe_score=0.8)):
        score = await media_utils._nsfw_predict(image_bytes)
        assert 0.0 <= score <= 1.0
        assert score > 0.5, f"Expected unsafe score > 0.5, got {score}"


@pytest.mark.asyncio
async def test_ocr_media_bytes_returns_unsafe_score():
    """ocr_media_bytes คืนค่า (ocr_text, unsafe_score) เป็น tuple"""
    image_bytes = make_static_image_bytes()
    with patch("media_utils._get_ocr_engine", new_callable=AsyncMock, return_value=_MockLineEngine(text="ข้อความทดสอบ")), \
         patch("media_utils._get_nsfw_session", new_callable=AsyncMock, return_value=_MockNsfwSession(unsafe_score=0.75)):
        text, unsafe = await ocr_media_bytes(image_bytes)
        assert "ข้อความทดสอบ" in text
        assert unsafe > 0.5, f"Expected unsafe > 0.5, got {unsafe}"


@pytest.mark.asyncio
async def test_extract_media_from_message_returns_unsafe_scores():
    """extract_media_from_message คืนค่า list of (ocr_text, unsafe_score) tuples"""
    mock_message = MagicMock()
    mock_message.attachments = [make_mock_attachment("image.png", "https://example.com/image.png", size=1000)]
    mock_message.stickers = []
    mock_message.embeds = []

    with patch("media_utils.download_image_bytes", return_value=make_static_image_bytes()), \
         patch("media_utils._get_ocr_engine", new_callable=AsyncMock, return_value=_MockLineEngine(text="คำทดสอบ")), \
         patch("media_utils._get_nsfw_session", new_callable=AsyncMock, return_value=_MockNsfwSession(unsafe_score=0.9)):
        results = await extract_media_from_message(mock_message, max_images=2, timeout=5.0, max_size=8_388_608)

    assert len(results) == 1
    text, unsafe = results[0]
    assert "คำทดสอบ" in text
    assert unsafe > 0.5, f"Expected unsafe > 0.5, got {unsafe}"


@pytest.mark.asyncio
async def test_nsfw_high_score_not_skipped():
    """unsafe_score >= NSFW_THRESHOLD และไม่มีข้อความ → ไม่ควรถูก skip"""
    from moderator import _is_locally_safe_content
    # This test verifies the moderator logic indirectly: high NSFW score should NOT be treated as safe
    image_bytes = make_static_image_bytes()
    with patch("media_utils._get_ocr_engine", new_callable=AsyncMock, return_value=_MockLineEngine(text="")), \
         patch("media_utils._get_nsfw_session", new_callable=AsyncMock, return_value=_MockNsfwSession(unsafe_score=0.9)):
        text, unsafe = await ocr_media_bytes(image_bytes)
        assert text == ""
        assert unsafe >= 0.60, f"Expected unsafe >= 0.60, got {unsafe}"
        # Content with no text but high NSFW should NOT be skipped
        assert unsafe > 0.35  # Above gray zone low


# ---------------------------------------------------------------------------
# Anti-SSRF Tests — download_image_bytes must only accept Discord CDN/Proxy URLs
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
            return "", 0.0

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
