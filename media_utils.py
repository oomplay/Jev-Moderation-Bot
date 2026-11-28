"""Media utilities for image/GIF/sticker processing with Local OCR + NSFW Detection.

Provides async downloading of media from Discord messages, OpenThai 2.2 OCR-based
text extraction (Thai) running in a thread pool to avoid blocking
the Discord event loop, and returns OCR text strings + NSFW safety scores
for the Text Moderation API.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import os
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import List, Optional, Tuple
from urllib.parse import urlparse

import httpx
import numpy as np
import onnxruntime as ort
from PIL import Image

# cv2 is imported lazily inside process_video_on_disk to avoid heavy module load

from config import (
    ENABLE_NSFW_DETECTION,
    ENABLE_IMAGE_MODERATION,
    MAX_VIDEO_SIZE_MB,
    MEDIA_TEMP_DIR,
    NSFW_GRAY_ZONE_LOW,
    NSFW_SEVERE_THRESHOLD,
    NSFW_THRESHOLD,
    OCR_MAX_CONCURRENCY,
    OCR_MAX_DIMENSION,
    OCR_QUEUE_TIMEOUT,
    OCR_USER_RATE_LIMIT,
    OCR_USER_RATE_WINDOW,
    OCR_WORKERS,
    STICKER_MODERATION_ENABLED,
    VIDEO_MODERATION_ENABLED,
    VIDEO_SAMPLE_FRAMES,
)

logger = logging.getLogger("media_utils")

# Supported image extensions (video formats excluded)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}

# OCR confidence threshold (0.0–1.0)
OCR_CONFIDENCE_THRESHOLD = 0.25

# OpenThai 2.2 LineEngine singleton (lazy initialization)
_ocr_engine = None
_ocr_engine_lock = asyncio.Lock()

# Model directory (gitignored — never committed to public repo)
# Use absolute path based on this file's location so CWD changes never break it.
OCR_MODEL_DIR = Path(__file__).resolve().parent / ".models" / "openthai_ocr_text"
OCR_REPO_ID = "iapp/OpenThai2.2-OCR-Text-20261127"

# ---------------------------------------------------------------------------
# NSFW / Suggestive Image Detection — Lightweight INT8 ONNX on CPU
# ---------------------------------------------------------------------------
NSFW_MODEL_DIR = Path(__file__).resolve().parent / ".models" / "nsfw_detector"
NSFW_REPO_ID = "OwenElliott/image-safety-classifier-s"
NSFW_MODEL_FILENAME = "image-safety-classifier-s.onnx"
NSFW_INT8_FILENAME = "image-safety-classifier-s_int8.onnx"
NSFW_LABELS = ["NSFL", "NSFW", "SFW"]  # order matches config.json label_names (index 0=NSFL, 1=NSFW, 2=SFW)

# ---------------------------------------------------------------------------
# Anti-SSRF: Allowed Discord CDN / Proxy domains for image downloading
# Only these hosts may be fetched — blocks IP grabbers and SSRF attacks
# ---------------------------------------------------------------------------
DISCORD_CDN_DOMAINS = {
    "cdn.discordapp.com",
    "media.discordapp.net",
    "images-ext-1.discordapp.net",
    "images-ext-2.discordapp.net",
}


def _is_discord_cdn_url(url: str) -> bool:
    """ตรวจสอบว่า URL อยู่ในโดเมน CDN/Proxy ของ Discord เท่านั้น (Anti-SSRF).

    อนุญาตเฉพาะ:
      • cdn.discordapp.com
      • media.discordapp.net
      • images-ext-*.discordapp.net (proxy URLs ของ embed/attachment)
    ห้ามยิง HTTP ไปยังโดเมนภายนอกโดยเด็ดขาด
    """
    try:
        parsed = urlparse(url)
        if parsed.scheme != "https":
            return False
        host = parsed.hostname or ""
        if host in DISCORD_CDN_DOMAINS:
            return True
        # images-ext-1.discordapp.net, images-ext-2.discordapp.net, etc.
        if host.endswith(".discordapp.net") and host.startswith("images-ext-"):
            return True
        return False
    except Exception:
        return False


_nsfw_session = None
_nsfw_session_lock = asyncio.Lock()


def _make_onnx_session_options() -> ort.SessionOptions:
    """สร้าง ONNX Runtime SessionOptions แบบประหยัด RAM สูงสุดสำหรับ CPU."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    return so


def _ensure_ocr_deps() -> bool:
    """ตรวจสอบว่าแพ็กเกจที่จำเป็นสำหรับ OpenThai OCR ติดตั้งครบหรือไม่.

    ถ้าขาดแพ็กเกจใดให้ log error พร้อมแนะนำให้รันด้วย .venv/bin/python main.py
    และคืนค่า False ให้เรียกผู้จัดการหยุดการโหลดโมเดลอย่างปลอดภัย
    """
    missing: List[str] = []
    for module_name, package_name in [
        ("onnxruntime", "onnxruntime"),
        ("cv2", "opencv-python-headless"),
        ("pyclipper", "pyclipper"),
        ("huggingface_hub", "huggingface_hub"),
    ]:
        try:
            __import__(module_name)
        except ImportError:
            missing.append(package_name)

    if missing:
        logger.error(
            "Missing OCR dependency package(s): %s. "
            "Please install requirements first (.venv/bin/python -m pip install -r requirements.txt) "
            "and run the bot with: .venv/bin/python main.py",
            ", ".join(missing),
        )
        return False
    return True


def _ensure_nsfw_deps() -> bool:
    """ตรวจสอบว่าแพ็กเกจที่จำเป็นสำหรับ NSFW ONNX Detection ติดตั้งครบหรือไม่."""
    missing: List[str] = []
    for module_name, package_name in [
        ("onnxruntime", "onnxruntime"),
        ("numpy", "numpy"),
        ("huggingface_hub", "huggingface_hub"),
    ]:
        try:
            __import__(module_name)
        except ImportError:
            missing.append(package_name)

    if missing:
        logger.error(
            "Missing NSFW dependency package(s): %s. "
            "Please install requirements first (.venv/bin/python -m pip install -r requirements.txt) "
            "and run the bot with: .venv/bin/python main.py",
            ", ".join(missing),
        )
        return False
    return True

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
# NSFW SHA-256 LRU Cache (max 256 entries) — คืนค่าจากแคชทันทีเมื่อภาพซ้ำ
# โดยไม่ต้องรัน ONNX inference ซ้ำ
# ---------------------------------------------------------------------------
_nsfw_cache: "OrderedDict[str, float]" = OrderedDict()
_nsfw_cache_lock = asyncio.Lock()
NSFW_CACHE_MAX_ENTRIES = 256


async def _nsfw_cache_get(key: str) -> Optional[float]:
    async with _nsfw_cache_lock:
        if key in _nsfw_cache:
            _nsfw_cache.move_to_end(key)
            return _nsfw_cache[key]
        return None


async def _nsfw_cache_put(key: str, value: float) -> None:
    async with _nsfw_cache_lock:
        if key in _nsfw_cache:
            _nsfw_cache.move_to_end(key)
            _nsfw_cache[key] = value
            return
        _nsfw_cache[key] = value
        if len(_nsfw_cache) > NSFW_CACHE_MAX_ENTRIES:
            _nsfw_cache.popitem(last=False)  # LRU eviction


# ---------------------------------------------------------------------------
# Video SHA-256 Cache — คืนผลจากแคชเมื่อวิดีโอซ้ำ (ไม่ต้องแกะเฟรมซ้ำ)
# ---------------------------------------------------------------------------
_video_cache: "OrderedDict[str, Tuple[str, float]]" = OrderedDict()
_video_cache_lock = asyncio.Lock()
VIDEO_CACHE_MAX_ENTRIES = 256


async def _video_cache_get(key: str) -> Optional[Tuple[str, float]]:
    async with _video_cache_lock:
        if key in _video_cache:
            _video_cache.move_to_end(key)
            return _video_cache[key]
        return None


async def _video_cache_put(key: str, value: Tuple[str, float]) -> None:
    async with _video_cache_lock:
        if key in _video_cache:
            _video_cache.move_to_end(key)
            _video_cache[key] = value
            return
        _video_cache[key] = value
        if len(_video_cache) > VIDEO_CACHE_MAX_ENTRIES:
            _video_cache.popitem(last=False)  # LRU eviction


# ---------------------------------------------------------------------------
# Media Temp Directory — พักไฟล์สื่อบน Disk (ไม่แตะ /tmp ของ Container)
# ---------------------------------------------------------------------------
MEDIA_TEMP_DIR_PATH = Path(__file__).resolve().parent / MEDIA_TEMP_DIR


async def _init_media_temp_dir() -> None:
    """สร้างโฟลเดอร์พักไฟล์สื่อชั่วคราว และล้างไฟล์ค้างเก่าทั้งหมดตอนเปิดบอท."""
    MEDIA_TEMP_DIR_PATH.mkdir(parents=True, exist_ok=True)
    for f in MEDIA_TEMP_DIR_PATH.iterdir():
        if f.is_file():
            try:
                f.unlink()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Video Semaphore — บังคับให้แกะวิดีโอทีละ 1 คลิป (ประหยัด RAM สูงสุด)
# ---------------------------------------------------------------------------
_video_semaphore = asyncio.Semaphore(1)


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


async def _get_ocr_engine():
    """Lazy-initialize and return a singleton LineEngine from OpenThai 2.2 OCR Text.

    Downloads model files from Hugging Face on first use, adds the model
    directory to sys.path, imports LineEngine from runtime.line_engine, and
    creates a single reused instance (workers=2, threads=1).
    """
    global _ocr_engine
    if _ocr_engine is not None:
        return _ocr_engine

    async with _ocr_engine_lock:
        # Double-check after acquiring lock
        if _ocr_engine is not None:
            return _ocr_engine

        # Verify required OCR dependency packages are installed before downloading model
        if not _ensure_ocr_deps():
            raise ImportError(
                "Required OCR dependency packages are missing; see error log above."
            )

        logger.info(
            "Downloading OpenThai 2.2 OCR Text model (%s) — this may take a few seconds on first use.",
            OCR_REPO_ID,
        )
        # snapshot_download is blocking; run it in a thread
        try:
            model_path = await asyncio.to_thread(
                lambda: __import__("huggingface_hub").snapshot_download(
                    repo_id=OCR_REPO_ID,
                    local_dir=str(OCR_MODEL_DIR),
                )
            )
        except Exception as e:
            logger.exception("Failed to download OpenThai OCR model repo_id=%s: %s", OCR_REPO_ID, e)
            raise

        # Add model dir to sys.path so 'runtime.line_engine' can be imported
        model_dir_str = str(OCR_MODEL_DIR)
        if model_dir_str not in sys.path:
            sys.path.insert(0, model_dir_str)

        # Import LineEngine and create instance (blocking, run in a thread)
        def _load_engine() -> object:
            from runtime.line_engine import LineEngine

            return LineEngine(model_dir_str, workers=OCR_WORKERS, threads=1)

        try:
            engine = await asyncio.to_thread(_load_engine)
        except Exception as e:
            logger.exception(
                "Failed to initialize OpenThai LineEngine from %s: %s", model_dir_str, e
            )
            raise
        _ocr_engine = engine
        logger.info("OpenThai 2.2 LineEngine loaded successfully.")
        return _ocr_engine


async def _get_nsfw_session():
    """Lazy-initialize and return a singleton ONNX Runtime InferenceSession for NSFW detection.

    Downloads only the required ONNX file from Hugging Face (not the whole repo),
    quantizes to INT8 on first run and caches model_int8.onnx locally,
    creates an InferenceSession with memory-saving SessionOptions.
    """
    global _nsfw_session
    if _nsfw_session is not None:
        return _nsfw_session

    async with _nsfw_session_lock:
        if _nsfw_session is not None:
            return _nsfw_session

        # Verify required NSFW dependency packages are installed before downloading model
        if not _ensure_nsfw_deps():
            raise ImportError(
                "Required NSFW dependency packages are missing; see error log above."
            )

        NSFW_MODEL_DIR.mkdir(parents=True, exist_ok=True)

        model_path = NSFW_MODEL_DIR / NSFW_MODEL_FILENAME
        int8_path = NSFW_MODEL_DIR / NSFW_INT8_FILENAME

        # Download only the single ONNX file we need (not snapshot_download of whole repo)
        if not model_path.exists():
            logger.info(
                "Downloading NSFW ONNX model (%s/%s) — this may take a few seconds on first use.",
                NSFW_REPO_ID,
                NSFW_MODEL_FILENAME,
            )
            try:
                downloaded = await asyncio.to_thread(
                    lambda: __import__("huggingface_hub").hf_hub_download(
                        repo_id=NSFW_REPO_ID,
                        filename=f"onnx/{NSFW_MODEL_FILENAME}",
                        local_dir=str(NSFW_MODEL_DIR),
                        local_dir_use_symlinks=False,
                    )
                )
                import shutil

                src = Path(downloaded)
                if src != model_path:
                    shutil.move(str(src), str(model_path))
            except Exception as e:
                logger.exception("Failed to download NSFW model %s/%s: %s", NSFW_REPO_ID, NSFW_MODEL_FILENAME, e)
                raise

        # Quantize to INT8 on first run if int8 file does not exist
        if not int8_path.exists():
            logger.info(
                "Quantizing NSFW model to INT8 (first run only) — saved to %s",
                int8_path,
            )
            try:
                await asyncio.to_thread(
                    lambda: __import__("onnxruntime.quantization").quantize_dynamic(
                        model_input=str(model_path),
                        model_output=str(int8_path),
                        op_types_to_quantize=["MatMul", "Add", "Gemm", "Conv", "Relu"],
                    )
                )
            except Exception as e:
                # If quantization fails (unsupported node), fall back to FP32 model
                logger.warning(
                    "INT8 quantization failed (%s) — falling back to FP32 model %s", e, model_path
                )
                int8_path = model_path

        # Create ONNX Runtime InferenceSession with memory-saving options
        try:
            session = await asyncio.to_thread(
                lambda: ort.InferenceSession(str(int8_path), sess_options=_make_onnx_session_options(), providers=["CPUExecutionProvider"])
            )
        except Exception as e:
            logger.exception("Failed to create ONNX InferenceSession for NSFW model: %s", e)
            raise

        _nsfw_session = session
        logger.info("NSFW INT8 ONNX session loaded successfully from %s", int8_path)
        return _nsfw_session


async def _ocr_image_bytes_internal(image_bytes: bytes) -> Tuple[str, float]:
    """OCR ภายใน + NSFW predict: ย่อภาพแล้วรัน LineEngine.transcribe + ONNX NSFW predict.

    คืนค่า (ocr_text, unsafe_score) โดย unsafe_score = P(NSFW) + P(NSFL)
    ไม่สร้าง nested event loop ซ้อน: ย่อภาพ + แปลงเป็น PNG bytes ผ่าน asyncio.to_thread
    (blocking I/O เท่านั้น) แล้วค่อย await engine.transcribe(png_bytes) โดยตรงใน event loop
    เดียวกับที่เรียกมา (เช่น discord.py event loop หรือ asyncio.run ของเทสต์)

    ใช้สำหรับเรียกซ้ำภายใน ocr_media_bytes (เฟรมของ GIF) โดยที่
    cache/rate-limit/semaphore ถูกจัดการในระดับบนแล้ว
    """
    engine = await _get_ocr_engine()
    if engine is None:
        logger.warning("OpenThai 2.2 LineEngine not loaded; cannot OCR.")
        return "", 0.0

    # เตรียมภาพสำหรับ OCR (ย่อ + PNG bytes) ใน worker thread (blocking I/O เท่านั้น, ไม่มี event loop)
    def _prepare_png_bytes() -> Optional[bytes]:
        try:
            img = _load_image_from_bytes(image_bytes)
            if img is None:
                return None
            img = _downscale_image_if_needed(img, OCR_MAX_DIMENSION)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
        except Exception as exc:
            logger.warning("Error preparing image bytes for OCR: %s", exc)
            return None

    png_bytes = await asyncio.to_thread(_prepare_png_bytes)
    if png_bytes is None:
        return "", 0.0

    # เรียก LineEngine.transcribe สำหรับ OCR (โดยตรงใน async context เดียวกัน)
    try:
        result = await engine.transcribe(png_bytes)
    except Exception as exc:
        logger.exception("OpenThai 2.2 LineEngine.transcribe failed: %s", exc)
        return "", 0.0

    # result is expected to be a dict with key "text"
    if isinstance(result, dict):
        text = result.get("text", "")
    elif isinstance(result, str):
        text = result
    else:
        text = str(result)

    ocr_text = text.strip() if text and text.strip() else ""

    # รัน NSFW detection ONNX (ถ้าฟีเจอร์เปิดอยู่)
    unsafe_score = 0.0
    if ENABLE_NSFW_DETECTION:
        try:
            unsafe_score = await _nsfw_predict(png_bytes)
        except Exception as exc:
            logger.exception("NSFW prediction failed: %s", exc)
            unsafe_score = 0.0

    if ocr_text:
        logger.info("Local OCR result: %s", ocr_text)
    if unsafe_score > 0:
        logger.info("NSFW unsafe_score: %.4f", unsafe_score)

    return ocr_text, unsafe_score


async def _nsfw_predict(png_bytes: bytes) -> float:
    """รัน ONNX NSFW inference บน PNG bytes คืนค่า unsafe_score = P(NSFW) + P(NSFL)."""
    # Cache lookup first
    cache_key = _compute_sha256(png_bytes)
    cached = await _nsfw_cache_get(cache_key)
    if cached is not None:
        return cached

    session = await _get_nsfw_session()
    if session is None:
        return 0.0

    def _run_inference() -> float:
        try:
            img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
            # NOTE: OwenElliott/image-safety-classifier-s ONNX graph already
            # contains its own normalization layer. Feed raw 0-255 uint8 pixels
            # (no /255, no ImageNet mean/std). Feeding normalized values caused
            # constant ~0.75 unsafe scores for ALL images.
            img = img.resize((224, 224), Image.Resampling.BICUBIC)
            arr = np.array(img, dtype=np.float32)  # raw 0-255
            arr = arr.transpose(2, 0, 1)[None, ...]  # NCHW [1, 3, 224, 224]
            input_name = session.get_inputs()[0].name
            outputs = session.run(None, {input_name: arr})
            # ONNX graph output name "probabilities" — softmax already applied in graph.
            probs = outputs[0].flatten()  # shape [3]: [NSFL, NSFW, SFW]
            # unsafe = P(NSFW) + P(NSFL) = index 1 + index 0
            unsafe = float(probs[1] + probs[0]) if len(probs) >= 3 else float(probs[1])
            return max(0.0, min(1.0, unsafe))
        except Exception as exc:
            logger.exception("NSFW ONNX inference failed: %s", exc)
            return 0.0

    unsafe = await asyncio.to_thread(_run_inference)
    # Store in cache (outside worker thread, has event loop)
    await _nsfw_cache_put(cache_key, unsafe)
    return unsafe


async def ocr_image_bytes(image_bytes: bytes, user_id: Optional[int] = None) -> Tuple[str, float]:
    """Extract text + NSFW score from image bytes using OpenThai 2.2 LineEngine (non-blocking via asyncio.to_thread).

    Pipeline (production hardening):
      1. SHA-256 cache lookup → คืนค่าจากแคชทันทีถ้าภาพซ้ำ (ไม่เช็ค rate limit, ไม่ใช้ semaphore)
      2. Per-user sliding window rate limit → ข้ามถ้าเกินโควตา
      3. Global concurrency semaphore with queue timeout → ข้ามถ้ารอคิวเกินเวลา
      4. Downscale ภาพถ้าจำเป็น (4K → 1280px max)
      5. รัน LineEngine (OpenThai 2.2) + NSFW ONNX predict
      6. เก็บผลลัพธ์ในแคช (ocr_text และ unsafe_score แยกกัน)
      7. คืน (ocr_text, unsafe_score)

    Returns (ocr_text, unsafe_score) or ("", 0.0) ถ้าไม่เจอข้อความ / ถูกข้าม
    """
    # Step 1: Cache lookup (on both OCR text and NSFW score)
    cache_key = _compute_sha256(image_bytes)
    cached_ocr = await _ocr_cache_get(cache_key)
    cached_nsfw = await _nsfw_cache_get(cache_key)
    if cached_ocr is not None and cached_nsfw is not None:
        logger.info(
            "OCR+NSFW cache hit (sha256=%s), returning cached result", cache_key[:16]
        )
        return cached_ocr, cached_nsfw

    # Step 2: Per-user rate limit check
    if user_id is not None:
        if not await _check_user_rate_limit(user_id):
            return "", 0.0

    # Step 3: Global concurrency semaphore with queue timeout
    try:
        await asyncio.wait_for(
            _ocr_semaphore.acquire(), timeout=OCR_QUEUE_TIMEOUT
        )
    except asyncio.TimeoutError:
        logger.warning(
            "OCR semaphore queue timeout (%.fs) — skipping OCR", OCR_QUEUE_TIMEOUT
        )
        return "", 0.0

    try:
        # Step 4-5: Downscale + LineEngine + NSFW predict
        ocr_text, unsafe_score = await _ocr_image_bytes_internal(image_bytes)

        # Step 6: Store in cache (both OCR text and NSFW score)
        await _ocr_cache_put(cache_key, ocr_text)
        await _nsfw_cache_put(cache_key, unsafe_score)

        return ocr_text, unsafe_score
    finally:
        _ocr_semaphore.release()


async def download_image_bytes(
    url: str,
    timeout: float = 5.0,
    max_size: int = 8_388_608,
) -> Optional[bytes]:
    """Download image bytes from a URL with size limit.

    Anti-SSRF: Only Discord CDN/Proxy domains are allowed. Any other URL
    (including user-supplied links, IP grabbers, or external hosts) is
    rejected immediately without making an HTTP request.
    """
    if not _is_discord_cdn_url(url):
        logger.warning("Blocked non-Discord-CDN URL (Anti-SSRF): %s", url)
        return None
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


# ---------------------------------------------------------------------------
# Video Disk-Streaming Download — อ่านทีละ 64 KB chunk เขียนลงดิสก์โดยตรง
# ห้ามเก็บไบต์วิดีโอทั้งก้อนไว้ใน RAM เด็ดขาด
# ---------------------------------------------------------------------------
async def download_video_to_disk(
    url: str,
    timeout: float = 5.0,
    max_size_mb: int = 12,
) -> Optional[Tuple[str, str]]:
    """ดาวน์โหลดวิดีโอจาก Discord CDN ลงไฟล์ชั่วคราวบนดิสก์ทีละ chunk.

    อ่านข้อมูลทีละ 64 KB ผ่าน httpx stream เขียนลงไฟล์ใน MEDIA_TEMP_DIR
    โดยตรง พร้อมอัปเดตค่า hashlib.sha256() ทีละ chunk ไปพร้อมกัน.
    หากยอดรวมไบต์เกิน max_size_mb ให้ตัดการเชื่อมต่อและลบไฟล์ทิ้งทันที.

    คืนค่า (temp_file_path, sha256_hash) หรือ None ถ้าล้มเหลว / เกินขนาด / ไม่ใช่ Discord CDN.
    """
    if not _is_discord_cdn_url(url):
        logger.warning("Blocked non-Discord-CDN video URL (Anti-SSRF): %s", url)
        return None

    max_size_bytes = max_size_mb * 1024 * 1024
    chunk_size = 65536  # 64 KB

    temp_filename = f"video_{hashlib.sha256(url.encode()).hexdigest()[:16]}.tmp"
    temp_path = MEDIA_TEMP_DIR_PATH / temp_filename

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(url, follow_redirects=True)
            if resp.status_code != 200:
                logger.warning("Failed to download video %s: HTTP %d", url, resp.status_code)
                return None

            sha256 = hashlib.sha256()
            total_bytes = 0

            with open(temp_path, "wb") as f:
                async for chunk in resp.aiter_bytes(chunk_size):
                    f.write(chunk)
                    sha256.update(chunk)
                    total_bytes += len(chunk)
                    if total_bytes > max_size_bytes:
                        logger.warning(
                            "Video %s exceeds size limit (%d MB) — aborting download and deleting file",
                            url, max_size_mb,
                        )
                        f.close()
                        temp_path.unlink(missing_ok=True)
                        return None

            file_hash = sha256.hexdigest()
            logger.info(
                "Video downloaded to disk: %s (%.1f MB, sha256=%s)",
                temp_path, total_bytes / (1024 * 1024), file_hash[:16],
            )
            return str(temp_path), file_hash
    except Exception as exc:
        logger.warning("Error downloading video %s: %s", url, exc)
        temp_path.unlink(missing_ok=True)
        return None


# ---------------------------------------------------------------------------
# Synchronous inference helpers — เรียกจากภายใน asyncio.to_thread thread
# (ไม่สามารถใช้ await ได้ใน thread จึงต้องมีเวอร์ชัน sync แยกต่างหาก)
# ---------------------------------------------------------------------------
def _nsfw_predict_sync(png_bytes: bytes) -> float:
    """Synchronous NSFW prediction — เรียกจากภายใน process_video_on_disk thread."""
    global _nsfw_session
    if _nsfw_session is None:
        logger.warning("NSFW session not initialized before video processing")
        return 0.0

    try:
        img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        img = img.resize((224, 224), Image.Resampling.BICUBIC)
        arr = np.array(img, dtype=np.float32)
        arr = arr.transpose(2, 0, 1)[None, ...]  # NCHW [1, 3, 224, 224]
        input_name = _nsfw_session.get_inputs()[0].name
        outputs = _nsfw_session.run(None, {input_name: arr})
        probs = outputs[0].flatten()  # shape [3]: [NSFL, NSFW, SFW]
        unsafe = float(probs[1] + probs[0]) if len(probs) >= 3 else float(probs[1])
        return max(0.0, min(1.0, unsafe))
    except Exception as exc:
        logger.exception("NSFW sync inference failed: %s", exc)
        return 0.0


def _ocr_predict_sync(png_bytes: bytes) -> str:
    """Synchronous OCR prediction — เรียกจากภายใน process_video_on_disk thread."""
    global _ocr_engine
    if _ocr_engine is None:
        logger.warning("OCR engine not initialized before video processing")
        return ""

    try:
        img = _load_image_from_bytes(png_bytes)
        if img is None:
            return ""
        img = _downscale_image_if_needed(img, OCR_MAX_DIMENSION)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        prepared_png = buf.getvalue()

        result = _ocr_engine.transcribe(prepared_png)
        if isinstance(result, dict):
            text = result.get("text", "")
        elif isinstance(result, str):
            text = result
        else:
            text = str(result)
        return text.strip() if text and text.strip() else ""
    except Exception as exc:
        logger.warning("OCR sync inference failed: %s", exc)
        return ""


def process_video_on_disk(temp_path: str) -> Tuple[str, float]:
    """ประมวลผลวิดีโอจากไฟล์บนดิสก์แบบทีละเฟรม (รันใน asyncio.to_thread).

    เปิดอ่านด้วย cv2.VideoCapture, วนลูปอ่านทีละ 1 ตำแหน่งเฟรม
    (15%, 50%, 85% ของเฟรมทั้งหมด):
      • ย่อเฟรมให้ด้านยาวสุดไม่เกิน 960px
      • ตรวจ NSFW ทันที — ถ้า >= NSFW_THRESHOLD ให้หยุดลูปทันที (short-circuit)
      • ถ้าผ่าน NSFW ให้รัน OCR บนเฟรมนั้น เก็บเฉพาะข้อความ แล้วปล่อยภาพทิ้ง

    ในบล็อก finally: cap.release() และลบไฟล์ชั่วคราวเสมอ 100%.

    คืนค่า (ocr_text, max_unsafe_score).
    """
    import cv2  # lazy import inside thread

    combined_texts: List[str] = []
    max_unsafe = 0.0

    cap = cv2.VideoCapture(temp_path)
    if not cap.isOpened():
        logger.warning("Cannot open video file: %s", temp_path)
        return "", 0.0

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            return "", 0.0

        num_frames = min(VIDEO_SAMPLE_FRAMES, total_frames)
        if num_frames == 1:
            frame_indices = [0]
        elif num_frames == 2:
            frame_indices = [0, total_frames - 1]
        else:
            frame_indices = [
                int(total_frames * 0.15),
                int(total_frames * 0.50),
                int(total_frames * 0.85),
            ]

        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            h, w = frame.shape[:2]
            max_dim = 960
            if max(h, w) > max_dim:
                ratio = min(max_dim / w, max_dim / h)
                frame = cv2.resize(
                    frame, (int(w * ratio), int(h * ratio)), interpolation=cv2.INTER_AREA
                )

            _, buf = cv2.imencode(".png", frame)
            frame_bytes = buf.tobytes()

            if ENABLE_NSFW_DETECTION:
                unsafe = _nsfw_predict_sync(frame_bytes)
                if unsafe > max_unsafe:
                    max_unsafe = unsafe
                if unsafe >= NSFW_THRESHOLD:
                    logger.info(
                        "Video NSFW short-circuit at frame %d (score=%.4f >= %.2f) — stopping frame read",
                        idx, unsafe, NSFW_THRESHOLD,
                    )
                    break

            text = _ocr_predict_sync(frame_bytes)
            if text:
                combined_texts.append(text)

            del frame
            del frame_bytes

        return " ".join(combined_texts), max_unsafe
    finally:
        try:
            cap.release()
        except Exception:
            pass
        try:
            os.unlink(temp_path)
        except OSError:
            pass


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
) -> Tuple[str, float]:
    """Run OCR + NSFW on image bytes (static image or animated GIF).

    For GIFs, extracts 3 key frames and OCRs each, combining all detected text.
    NSFW unsafe_score คือค่าสูงสุดจากทุกเฟรม.
    Cache / rate-limit / semaphore ถูกจัดการครั้งเดียวต่อ media item (ไม่ใช่ต่อเฟรม).

    Returns (ocr_text, unsafe_score) or ("", 0.0).
    """
    if len(image_bytes) > max_size:
        logger.warning("Image exceeds size limit (%d bytes)", len(image_bytes))
        return "", 0.0

    # Step 1: Cache lookup on original bytes (คืนทันทีถ้าภาพซ้ำ)
    cache_key = _compute_sha256(image_bytes)
    cached_ocr = await _ocr_cache_get(cache_key)
    cached_nsfw = await _nsfw_cache_get(cache_key)
    if cached_ocr is not None and cached_nsfw is not None:
        return cached_ocr, cached_nsfw

    # Step 2: Per-user rate limit (ครั้งเดียวต่อ media item)
    if user_id is not None:
        if not await _check_user_rate_limit(user_id):
            return "", 0.0

    # Step 3: Global concurrency semaphore with queue timeout (ครั้งเดียวต่อ media item)
    try:
        await asyncio.wait_for(
            _ocr_semaphore.acquire(), timeout=OCR_QUEUE_TIMEOUT
        )
    except asyncio.TimeoutError:
        logger.warning(
            "OCR semaphore queue timeout (%.fs) — skipping OCR", OCR_QUEUE_TIMEOUT
        )
        return "", 0.0

    try:
        is_gif = image_bytes[:6] in (b"GIF87a", b"GIF89a") or (
            filename and filename.lower().endswith(".gif")
        )

        if is_gif:
            frames = _extract_frames_from_gif(image_bytes)
            if not frames:
                await _ocr_cache_put(cache_key, "")
                await _nsfw_cache_put(cache_key, 0.0)
                return "", 0.0
            all_texts: List[str] = []
            max_unsafe = 0.0
            for frame in frames:
                buf = io.BytesIO()
                frame.save(buf, format="PNG")
                buf.seek(0)
                frame_bytes = buf.read()
                text, unsafe = await _ocr_image_bytes_internal(frame_bytes)
                if text:
                    all_texts.append(text)
                max_unsafe = max(max_unsafe, unsafe)
            combined = " ".join(all_texts)
        else:
            combined, max_unsafe = await _ocr_image_bytes_internal(image_bytes)

        await _ocr_cache_put(cache_key, combined)
        await _nsfw_cache_put(cache_key, max_unsafe)
        gif_tag = " (GIF)" if is_gif else ""
        if combined:
            logger.info("Local OCR result%s: %s", gif_tag, combined)
        if max_unsafe > 0:
            logger.info("NSFW unsafe_score%s: %.4f", gif_tag, max_unsafe)
        return combined, max_unsafe
    finally:
        _ocr_semaphore.release()


# ---------------------------------------------------------------------------
# Extract video from Discord message (disk-streaming architecture)
# ---------------------------------------------------------------------------
async def extract_video_from_message(
    message,
    timeout: float = 5.0,
    max_size_mb: int = 12,
    user_id: Optional[int] = None,
) -> List[Tuple[str, float]]:
    """ดึงวิดีโอจาก message.attachments, ดาวน์โหลดลงดิสก์, ประมวลผลเฟรมทีละเฟรม.

    คืนค่า list of (ocr_text, unsafe_score) — หนึ่งรายการต่อวิดีโอ.
    ใช้ disk-streaming architecture: ไม่เก็บไบต์วิดีโอทั้งก้อนใน RAM.
    """
    if not VIDEO_MODERATION_ENABLED:
        return []

    results: List[Tuple[str, float]] = []

    try:
        attachments = getattr(message, "attachments", []) or []
        for attachment in attachments:
            filename = getattr(attachment, "filename", "") or ""
            if not _is_video_extension(filename):
                continue

            content_type = getattr(attachment, "content_type", "") or ""
            if content_type and not content_type.startswith("video/"):
                continue

            size = getattr(attachment, "size", 0) or 0
            max_size_bytes = max_size_mb * 1024 * 1024
            if size > max_size_bytes:
                logger.warning(
                    "Video attachment %s exceeds size limit (%d MB) — skipping",
                    filename, max_size_mb,
                )
                continue

            url = getattr(attachment, "url", None)
            if not url:
                continue

            download_result = await download_video_to_disk(
                url, timeout=timeout, max_size_mb=max_size_mb
            )
            if download_result is None:
                continue

            temp_path, file_hash = download_result

            cached = await _video_cache_get(file_hash)
            if cached is not None:
                Path(temp_path).unlink(missing_ok=True)
                results.append(cached)
                continue

            async with _video_semaphore:
                ocr_text, unsafe_score = await asyncio.to_thread(
                    process_video_on_disk, temp_path
                )

            await _video_cache_put(file_hash, (ocr_text, unsafe_score))
            results.append((ocr_text, unsafe_score))

    except Exception as exc:
        logger.warning("Error processing video attachments: %s", exc)

    return results


__all__ = [
    "OCR_MAX_CONCURRENCY",
    "OCR_MAX_DIMENSION",
    "OCR_WORKERS",
    "OCR_QUEUE_TIMEOUT",
    "OCR_USER_RATE_LIMIT",
    "OCR_USER_RATE_WINDOW",
    "OCR_CONFIDENCE_THRESHOLD",
    "OCR_MODEL_DIR",
    "OCR_REPO_ID",
    "_ocr_engine",
    "_ocr_cache",
    "_ocr_cache_get",
    "_ocr_cache_put",
    "_check_user_rate_limit",
    "_downscale_image_if_needed",
    "_load_image_from_bytes",
    "_extract_frames_from_gif",
    "_ocr_image_bytes_internal",
    "ocr_image_bytes",
    "ocr_media_bytes",
    "extract_media_from_message",
    "download_image_bytes",
    "_is_discord_cdn_url",
    "DISCORD_CDN_DOMAINS",
    # NSFW
    "NSFW_MODEL_DIR",
    "NSFW_REPO_ID",
    "NSFW_MODEL_FILENAME",
    "NSFW_INT8_FILENAME",
    "NSFW_LABELS",
    "_nsfw_session",
    "_nsfw_cache",
    "_nsfw_cache_get",
    "_nsfw_cache_put",
    "_make_onnx_session_options",
    "_ensure_nsfw_deps",
    "_get_nsfw_session",
    "_nsfw_predict",
    # Video (Phase 2)
    "_init_media_temp_dir",
    "_video_semaphore",
    "_video_cache_get",
    "_video_cache_put",
    "download_video_to_disk",
    "_nsfw_predict_sync",
    "_ocr_predict_sync",
    "process_video_on_disk",
    "extract_video_from_message",
    "extract_sticker_names",
]
async def extract_media_from_message(
    message,
    max_images: int = 2,
    timeout: float = 5.0,
    max_size: int = 8_388_608,
    user_id: Optional[int] = None,
) -> List[Tuple[str, float]]:
    """Extract up to max_images (ocr_text, unsafe_score) tuples from a Discord message.

    Checks in order:
      (a) message.attachments - image files (png, jpg, jpeg, webp, gif), skip video
      (b) message.stickers - sticker images
      (c) message.embeds - image URLs from embeds (Tenor/Giphy thumbnails, etc.)

    URLs are deduplicated within the message so the same attachment/embed URL
    is never downloaded twice (Anti-redundancy + Anti-SSRF efficiency).

    Returns a list of (ocr_text, unsafe_score) tuples — one per image.
    unsafe_score = P(NSFW) + P(NSFL) from ONNX NSFW detector (0.0 = clean).
    """
    ocr_results: List[Tuple[str, float]] = []
    seen_urls: set[str] = set()

    async def _process_image_bytes(url: str, filename: str) -> bool:
        """Download + OCR+NSFW a single image URL. Returns True if processed."""
        if url in seen_urls:
            logger.debug("Skipping duplicate URL in message: %s", url)
            return False
        seen_urls.add(url)

        image_bytes = await download_image_bytes(url, timeout=timeout, max_size=max_size)
        if not image_bytes:
            return False
        text, unsafe = await ocr_media_bytes(
            image_bytes, filename=filename, user_id=user_id, max_size=max_size
        )
        ocr_results.append((text, unsafe))
        return True

    # (a) Attachments
    try:
        attachments = getattr(message, "attachments", []) or []
        for attachment in attachments:
            if len(ocr_results) >= max_images:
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
            await _process_image_bytes(url, filename)
    except Exception as exc:
        logger.warning("Error processing attachments: %s", exc)

    # (b) Stickers — ข้ามสติกเกอร์ Lottie (.json) อย่างปลอดภัย ไม่โยน Error
    try:
        stickers = getattr(message, "stickers", []) or []
        for sticker in stickers:
            if len(ocr_results) >= max_images:
                break
            # ข้ามสติกเกอร์ Lottie (รูปแบบ JSON) — ไม่มีภาพให้สแกน
            sticker_format = getattr(sticker, "format", None)
            if sticker_format is not None:
                format_str = str(sticker.format).lower()
                if "lottie" in format_str or "json" in format_str:
                    logger.debug("Skipping Lottie sticker %s (format=%s)", getattr(sticker, "name", "unknown"), format_str)
                    continue
            sticker_url = getattr(sticker, "url", None) or getattr(sticker, "image_url", None)
            if not sticker_url:
                continue
            await _process_image_bytes(
                sticker_url, f"sticker_{getattr(sticker, 'id', 'unknown')}"
            )
    except Exception as exc:
        logger.warning("Error processing stickers: %s", exc)

    # (c) Embeds - image URLs (prefer Discord proxy_url for Anti-SSRF)
    try:
        embeds = getattr(message, "embeds", []) or []
        for embed in embeds:
            if len(ocr_results) >= max_images:
                break
            embed_image = getattr(embed, "image", None)
            url = None
            if embed_image:
                # Prefer proxy_url (Discord CDN proxy) over raw url
                url = getattr(embed_image, "proxy_url", None) or getattr(embed_image, "url", None)
            if not url:
                url = getattr(embed, "url", None)
                if url and not _has_image_extension(url):
                    continue
            if not url:
                continue
            await _process_image_bytes(url, "embed_image")
    except Exception as exc:
        logger.warning("Error processing embeds: %s", exc)

    return ocr_results


def extract_sticker_names(message) -> List[str]:
    """ดึงชื่อสติกเกอร์จากข้อความสำหรับใส่ในบริบทภายใต้ [สติกเกอร์ที่แนบ].

    ข้ามสติกเกอร์ Lottie (.json) อย่างปลอดภัย.
    คืนค่ารายชื่อชื่อสติกเกอร์ (strings).
    """
    names: List[str] = []
    try:
        stickers = getattr(message, "stickers", []) or []
        for sticker in stickers:
            # ข้ามสติกเกอร์ Lottie (รูปแบบ JSON)
            sticker_format = getattr(sticker, "format", None)
            if sticker_format is not None:
                format_str = str(sticker.format).lower()
                if "lottie" in format_str or "json" in format_str:
                    continue
            name = getattr(sticker, "name", None)
            if name:
                names.append(name)
    except Exception as exc:
        logger.warning("Error extracting sticker names: %s", exc)
    return names
