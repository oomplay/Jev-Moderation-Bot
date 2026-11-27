"""Media utilities for image/GIF/sticker processing with Local OCR.

Provides async downloading of media from Discord messages, EasyOCR-based
text extraction (Thai + English) running in a thread pool to avoid blocking
the Discord event loop, and returns OCR text strings for the Text Moderation API.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import time
from collections import OrderedDict
from typing import List, Optional, Tuple

import httpx
from PIL import Image

from config import (
    OCR_MAX_CONCURRENCY,
    OCR_MAX_DIMENSION,
    OCR_QUEUE_TIMEOUT,
    OCR_USER_RATE_LIMIT,
    OCR_USER_RATE_WINDOW,
)

logger = logging.getLogger("media_utils")

# Supported image extensions (video formats excluded)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}

# OCR confidence threshold (0.0–1.0)
OCR_CONFIDENCE_THRESHOLD = 0.25

# EasyOCR singleton (lazy initialization)
_ocr_reader = None
_ocr_reader_lock = asyncio.Lock()

# ---------------------------------------------------------------------------
# SHA-256 LRU Cache (max 256 entries) — คืนค่าจากแคชทันทีเมื่อภาพซ้ำ
# โดยไม่ต้องรัน EasyOCR ซ้ำและไม่หักโควตา Rate Limit
# ---------------------------------------------------------------------------
_ocr_cache: "OrderedDict[str, str]" = OrderedDict()
_ocr_cache_lock = asyncio.Lock()
OCR_CACHE_MAX_ENTRIES = 256


def _compute_sha256(image_bytes: bytes) -> str:
    """คำนวณค่า SHA-256 จากไบต์ของไฟล์ภาพสำหรับใช้เป็นคีย์แคช"""
    return hashlib.sha256(image_bytes).hexdigest()


async def _ocr_cache_get(key: str) -> Optional[str]:
    async with _ocr_cache_lock:
        if key in _ocr_cache:
            _ocr_cache.move_to_end(key)  # mark as most recently used
            return _ocr_cache[key]
        return None


async def _ocr_cache_put(key: str, value: str) -> None:
    async with _ocr_cache_lock:
        if key in _ocr_cache:
            _ocr_cache.move_to_end(key)
            _ocr_cache[key] = value
            return
        _ocr_cache[key] = value
        if len(_ocr_cache) > OCR_CACHE_MAX_ENTRIES:
            _ocr_cache.popitem(last=False)  # LRU eviction


# ---------------------------------------------------------------------------
# Per-User Sliding Window Rate Limiter — ล้างข้อมูลเก่าอัตโนมัติป้องกัน Memory Leak
# ---------------------------------------------------------------------------
_user_rate_limits: "dict[int, list[float]]" = {}
_user_rate_lock = asyncio.Lock()


async def _check_user_rate_limit(user_id: int) -> bool:
    """เช็คโควตา OCR ต่อผู้ใช้แบบ Sliding Window.

    คืนค่า True ถ้าอนุญาต, False ถ้าเกินโควตา (จะมี logger.warning).
    ล้างแทมสแตมป์ที่เกินหน้าต่างเวลาออกโดยอัตโนมัติในทุกครั้งที่เช็ค.
    """
    now = time.monotonic()
    window_start = now - OCR_USER_RATE_WINDOW

    async with _user_rate_lock:
        timestamps = _user_rate_limits.get(user_id, [])
        # ล้างแทมสแตมป์เก่าที่อยู่นอกหน้าต่างเวลา
        timestamps = [t for t in timestamps if t > window_start]

        if len(timestamps) >= OCR_USER_RATE_LIMIT:
            _user_rate_limits[user_id] = timestamps
            logger.warning(
                "OCR rate limit exceeded for user %s: %d requests in %.fs",
                user_id,
                len(timestamps),
                OCR_USER_RATE_WINDOW,
            )
            return False

        timestamps.append(now)
        _user_rate_limits[user_id] = timestamps
        return True


# ---------------------------------------------------------------------------
# Global Concurrency Semaphore + Queue Timeout
# ---------------------------------------------------------------------------
_ocr_semaphore = asyncio.Semaphore(OCR_MAX_CONCURRENCY)


# ---------------------------------------------------------------------------
# Image Downscaling (4K → 1280px max, รักษาสัดส่วนภาพ)
# ---------------------------------------------------------------------------
def _downscale_image_if_needed(
    img: Image.Image, max_dimension: int = OCR_MAX_DIMENSION
) -> Image.Image:
    """ย่อภาพถ้าความกว้างหรือสูงเกิน max_dimension โดยรักษาสัดส่วนภาพ"""
    width, height = img.size
    if width <= max_dimension and height <= max_dimension:
        return img

    ratio = min(max_dimension / width, max_dimension / height)
    new_width = int(width * ratio)
    new_height = int(height * ratio)

    logger.info(
        "Downscaling image %dx%d → %dx%d (max_dimension=%d)",
        width,
        height,
        new_width,
        new_height,
        max_dimension,
    )
    return img.resize((new_width, new_height), Image.Resampling.LANCZOS)


def _has_image_extension(filename: Optional[str]) -> bool:
    """Check if a filename has a supported image extension."""
    if not filename:
        return False
    lower = filename.lower()
    return any(lower.endswith(ext) for ext in IMAGE_EXTENSIONS)


def _is_video_extension(filename: Optional[str]) -> bool:
    """Check if a filename is a video format that should be skipped."""
    if not filename:
        return False
    lower = filename.lower()
    return any(lower.endswith(ext) for ext in (".mp4", ".mov", ".webm", ".avi", ".mkv"))


async def _get_ocr_reader():
    """Lazy-initialize and return a singleton easyocr.Reader (CPU-only, Thai+English).

    Uses an asyncio lock so only one coroutine triggers model loading.
    The Reader is loaded once and reused for all subsequent OCR calls.
    """
    global _ocr_reader
    if _ocr_reader is not None:
        return _ocr_reader

    async with _ocr_reader_lock:
        # Double-check after acquiring lock
        if _ocr_reader is not None:
            return _ocr_reader

        logger.info("Loading EasyOCR Reader (languages: th, en, gpu=False) — this may take a few seconds on first use.")
        # easyocr.Reader() is a blocking CPU-heavy call; run it in a thread
        reader = await asyncio.to_thread(
            lambda: __import__("easyocr").Reader(["th", "en"], gpu=False, verbose=False)
        )
        _ocr_reader = reader
        logger.info("EasyOCR Reader loaded successfully.")
        return _ocr_reader


def _ocr_image_sync(image_bytes: bytes) -> List[Tuple[str, float]]:
    """Run EasyOCR on image bytes (blocking, intended for asyncio.to_thread).

    Uses the singleton EasyOCR Reader loaded by _get_ocr_reader().
    Returns a list of (text, confidence) tuples with confidence > OCR_CONFIDENCE_THRESHOLD.
    """
    try:
        reader = _ocr_reader
        if reader is None:
            reader = __import__("easyocr").Reader(["th", "en"], gpu=False, verbose=False)
        result = reader.readtext(image_bytes)
        texts: List[Tuple[str, float]] = []
        for bbox, text, confidence in result:
            if confidence >= OCR_CONFIDENCE_THRESHOLD:
                texts.append((text.strip(), float(confidence)))
        return texts
    except Exception as exc:
        logger.warning("EasyOCR readtext failed: %s", exc)
        return []


async def _ocr_image_bytes_internal(image_bytes: bytes) -> str:
    """OCR ภายใน: ย่อภาพถ้าจำเป็นแล้วรัน EasyOCR (ไม่มี cache / rate-limit / semaphore)

    ใช้สำหรับเรียกซ้ำภายใน ocr_media_bytes (เฟรมของ GIF) โดยที่
    cache/rate-limit/semaphore ถูกจัดการในระดับบนแล้ว
    """
    img = _load_image_from_bytes(image_bytes)
    if img is None:
        return ""
    img = _downscale_image_if_needed(img, OCR_MAX_DIMENSION)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    downscaled_bytes = buf.read()

    detections = await asyncio.to_thread(_ocr_image_sync, downscaled_bytes)
    if not detections:
        return ""
    combined = " ".join(text for text, _conf in detections)
    logger.info("Local OCR result: %s", combined)
    return combined


async def ocr_image_bytes(image_bytes: bytes, user_id: Optional[int] = None) -> str:
    """Extract text from image bytes using EasyOCR (non-blocking via asyncio.to_thread).

    Pipeline (production hardening):
      1. SHA-256 cache lookup → คืนค่าจากแคชทันทีถ้าภาพซ้ำ (ไม่เช็ค rate limit, ไม่ใช้ semaphore)
      2. Per-user sliding window rate limit → ข้ามถ้าเกินโควตา
      3. Global concurrency semaphore with queue timeout → ข้ามถ้ารอคิวเกินเวลา
      4. Downscale ภาพถ้าจำเป็น (4K → 1280px max)
      5. รัน EasyOCR
      6. เก็บผลลัพธ์ในแคช
      7. คืนข้อความ OCR ที่รวมแล้ว

    Returns ข้อความ OCR รวมกัน, หรือสตริงว่างถ้าไม่เจอข้อความ / ถูกข้าม
    """
    # Step 1: Cache lookup
    cache_key = _compute_sha256(image_bytes)
    cached = await _ocr_cache_get(cache_key)
    if cached is not None:
        logger.info(
            "OCR cache hit (sha256=%s), returning cached result", cache_key[:16]
        )
        return cached

    # Step 2: Per-user rate limit check
    if user_id is not None:
        if not await _check_user_rate_limit(user_id):
            return ""

    # Step 3: Global concurrency semaphore with queue timeout
    try:
        await asyncio.wait_for(
            _ocr_semaphore.acquire(), timeout=OCR_QUEUE_TIMEOUT
        )
    except asyncio.TimeoutError:
        logger.warning(
            "OCR semaphore queue timeout (%.fs) — skipping OCR", OCR_QUEUE_TIMEOUT
        )
        return ""

    try:
        # Step 4-5: Downscale + EasyOCR
        result = await _ocr_image_bytes_internal(image_bytes)

        # Step 6: Store in cache
        await _ocr_cache_put(cache_key, result)

        return result
    finally:
        _ocr_semaphore.release()


async def download_image_bytes(
    url: str,
    timeout: float = 5.0,
    max_size: int = 8_388_608,
) -> Optional[bytes]:
    """Download image bytes from a URL with size limit."""
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(url, follow_redirects=True)
            if resp.status_code != 200:
                logger.warning("Failed to download image %s: HTTP %d", url, resp.status_code)
                return None
            content = resp.content
            if len(content) > max_size:
                logger.warning("Image %s exceeds size limit (%d bytes)", url, len(content))
                return None
            return content
    except Exception as exc:
        logger.warning("Error downloading image %s: %s", url, exc)
        return None


def _load_image_from_bytes(image_bytes: bytes) -> Optional[Image.Image]:
    """Load image bytes into a PIL Image, handling transparency."""
    try:
        img = Image.open(io.BytesIO(image_bytes))
        if img.mode in ("RGBA", "LA", "P"):
            background = Image.new("RGB", img.size, (255, 255, 255))
            if img.mode == "P":
                img = img.convert("RGBA")
            background.paste(img, mask=img.split()[-1] if img.mode == "RGBA" else None)
            img = background
        else:
            img = img.convert("RGB")
        return img
    except Exception as exc:
        logger.warning("Error loading image from bytes: %s", exc)
        return None


def _extract_frames_from_gif(image_bytes: bytes) -> List[Image.Image]:
    """Extract up to 3 key frames (start, middle, end) from an animated GIF."""
    try:
        img = Image.open(io.BytesIO(image_bytes))
        if not getattr(img, "is_animated", False):
            single = _load_image_from_bytes(image_bytes)
            return [single] if single else []

        n_frames = getattr(img, "n_frames", 1)
        if n_frames < 1:
            single = _load_image_from_bytes(image_bytes)
            return [single] if single else []

        # Select 3 key frames: start (0%), middle (50%), end (85%)
        if n_frames == 1:
            indices = [0]
        elif n_frames == 2:
            indices = [0, 1]
        else:
            indices = [0, n_frames // 2, int(n_frames * 0.85)]

        frames: List[Image.Image] = []
        for i in indices:
            try:
                img.seek(i)
                frame = img.copy()
                buf = io.BytesIO()
                frame.save(buf, format="PNG")
                buf.seek(0)
                pil_frame = Image.open(buf)
                frames.append(pil_frame)
            except Exception:
                continue
        return frames
    except Exception as exc:
        logger.warning("Error extracting GIF frames: %s", exc)
        return []


async def ocr_media_bytes(
    image_bytes: bytes,
    filename: Optional[str] = None,
    user_id: Optional[int] = None,
    max_size: int = 8_388_608,
) -> str:
    """Run OCR on image bytes (static image or animated GIF).

    For GIFs, extracts 3 key frames and OCRs each, combining all detected text.
    Cache / rate-limit / semaphore ถูกจัดการครั้งเดียวต่อ media item (ไม่ใช่ต่อเฟรม).

    Returns combined OCR text string or empty string.
    """
    if len(image_bytes) > max_size:
        logger.warning("Image exceeds size limit (%d bytes)", len(image_bytes))
        return ""

    # Step 1: Cache lookup on original bytes (คืนทันทีถ้าภาพซ้ำ)
    cache_key = _compute_sha256(image_bytes)
    cached = await _ocr_cache_get(cache_key)
    if cached is not None:
        return cached

    # Step 2: Per-user rate limit (ครั้งเดียวต่อ media item)
    if user_id is not None:
        if not await _check_user_rate_limit(user_id):
            return ""

    # Step 3: Global concurrency semaphore with queue timeout (ครั้งเดียวต่อ media item)
    try:
        await asyncio.wait_for(
            _ocr_semaphore.acquire(), timeout=OCR_QUEUE_TIMEOUT
        )
    except asyncio.TimeoutError:
        logger.warning(
            "OCR semaphore queue timeout (%.fs) — skipping OCR", OCR_QUEUE_TIMEOUT
        )
        return ""

    try:
        is_gif = image_bytes[:6] in (b"GIF87a", b"GIF89a") or (
            filename and filename.lower().endswith(".gif")
        )

        if is_gif:
            frames = _extract_frames_from_gif(image_bytes)
            if not frames:
                await _ocr_cache_put(cache_key, "")
                return ""
            all_texts: List[str] = []
            for frame in frames:
                buf = io.BytesIO()
                frame.save(buf, format="PNG")
                buf.seek(0)
                frame_bytes = buf.read()
                text = await _ocr_image_bytes_internal(frame_bytes)
                if text:
                    all_texts.append(text)
            combined = " ".join(all_texts)
        else:
            combined = await _ocr_image_bytes_internal(image_bytes)

        await _ocr_cache_put(cache_key, combined)
        if combined:
            logger.info("Local OCR result (GIF): %s", combined)
        return combined
    finally:
        _ocr_semaphore.release()


async def extract_media_from_message(
    message,
    max_images: int = 2,
    timeout: float = 5.0,
    max_size: int = 8_388_608,
    user_id: Optional[int] = None,
) -> List[str]:
    """Extract up to max_images OCR text strings from a Discord message.

    Checks in order:
      (a) message.attachments - image files (png, jpg, jpeg, webp, gif), skip video
      (b) message.stickers - sticker images
      (c) message.embeds - image URLs from embeds (Tenor/Giphy thumbnails, etc.)

    Returns a list of OCR text strings (one per image, empty string if no text detected).
    """
    ocr_texts: List[str] = []

    # (a) Attachments
    try:
        attachments = getattr(message, "attachments", []) or []
        for attachment in attachments:
            if len(ocr_texts) >= max_images:
                break
            filename = getattr(attachment, "filename", "") or ""
            if _is_video_extension(filename):
                continue
            if not _has_image_extension(filename):
                continue
            size = getattr(attachment, "size", 0) or 0
            if size > max_size:
                continue
            url = getattr(attachment, "url", None)
            if not url:
                continue
            image_bytes = await download_image_bytes(url, timeout=timeout, max_size=max_size)
            if image_bytes:
                text = await ocr_media_bytes(
                    image_bytes, filename=filename, user_id=user_id, max_size=max_size
                )
                ocr_texts.append(text)
    except Exception as exc:
        logger.warning("Error processing attachments: %s", exc)

    # (b) Stickers
    try:
        stickers = getattr(message, "stickers", []) or []
        for sticker in stickers:
            if len(ocr_texts) >= max_images:
                break
            sticker_url = getattr(sticker, "url", None) or getattr(sticker, "image_url", None)
            if not sticker_url:
                continue
            image_bytes = await download_image_bytes(sticker_url, timeout=timeout, max_size=max_size)
            if image_bytes:
                text = await ocr_media_bytes(
                    image_bytes,
                    filename=f"sticker_{getattr(sticker, 'id', 'unknown')}",
                    user_id=user_id,
                    max_size=max_size,
                )
                ocr_texts.append(text)
    except Exception as exc:
        logger.warning("Error processing stickers: %s", exc)

    # (c) Embeds - image URLs
    try:
        embeds = getattr(message, "embeds", []) or []
        for embed in embeds:
            if len(ocr_texts) >= max_images:
                break
            embed_image = getattr(embed, "image", None)
            if embed_image and getattr(embed_image, "url", None):
                url = embed_image.url
            else:
                url = getattr(embed, "url", None)
                if url and not _has_image_extension(url):
                    continue
            if not url:
                continue
            image_bytes = await download_image_bytes(url, timeout=timeout, max_size=max_size)
            if image_bytes:
                text = await ocr_media_bytes(
                    image_bytes, filename="embed_image", user_id=user_id, max_size=max_size
                )
                ocr_texts.append(text)
    except Exception as exc:
        logger.warning("Error processing embeds: %s", exc)

    return ocr_texts
