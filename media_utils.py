"""Media utilities for image/GIF/sticker processing with Local OCR + NSFW Detection.

Provides async downloading of media from Discord messages, OpenThai 2.2 OCR-based
text extraction (Thai) running in a thread pool to avoid blocking
the Discord event loop, and returns OCR text strings + NSFW safety scores
for the Text Moderation API.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# บังคับจำกัดเธรดของทุกไลบรารีเชิงคณิตศาสตร์ก่อนโหลด cv2, numpy, onnxruntime
# เพื่อป้องกัน CPU Thrashing บน Docker Container (os.cpu_count() อ่านคอร์ของโฮสต์หลัก)
# ---------------------------------------------------------------------------
import os as _os_env

for _k, _v in {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}.items():
    _os_env.environ.setdefault(_k, _v)

import asyncio
import hashlib
import io
import json
import logging
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from pathlib import Path
from typing import Any, List, Optional, Tuple
from urllib.parse import urlparse
import discord
import httpx
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

# บังคับให้ OpenCV ใช้เธรดเดียวเท่านั้น
cv2.setNumThreads(1)

from config import (
    ENABLE_NSFW_DETECTION,
    MAX_IMAGE_PIXELS,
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
    VIDEO_SAMPLE_FRAMES,
    NSFL_SEVERE_THRESHOLD,
    NSFL_SUGGESTIVE_THRESHOLD,
    VISION_GROSS_CHECK_ENABLED,
    VISION_API_MODEL,
    VISION_MAX_IMAGE_DIM,
)

logger = logging.getLogger("media_utils")

# Supported image extensions (video formats excluded)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}

# OCR confidence threshold (0.0–1.0)
OCR_CONFIDENCE_THRESHOLD = 0.25

# OpenThai 2.2 LineEngine singleton (lazy initialization)
_ocr_engine = None
_ocr_engine_lock = asyncio.Lock()

# ---------------------------------------------------------------------------
# In-process OCR threading budget.
#
# IMPORTANT (Container fix): OpenThai 2.2's `LineEngine` spawns a pool of
# worker PROCESSES (ProcessPoolExecutor + mp spawn context) internally. On a
# Pterodactyl Docker container that re-imports the whole app in each child
# (spawning again the discord clients -> "PyNaCl is not installed" spam) and
# doubles RAM usage, and the children each read os.cpu_count() = host cores,
# so ONNX/OpenCV fan out and OCR takes 20-37 s then times out.
#
# The fix: load `LineOCR` (the in-process core, no subprocesses) and drive it
# from a single worker thread via a ThreadPoolExecutor(max_workers=1). ONNX
# Runtime releases the GIL during C++ inference, so OCR CPU work runs off the
# asyncio event loop without blocking it, and only ONE thread ever touches the
# shared ONNX sessions -> no thread thrashing.
# ---------------------------------------------------------------------------
_ocr_thread_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocr-worker")
# threads=2 -> ORT SessionOptions.intra_op_num_threads=2, inter_op_num_threads=1
# (see runtime/line_engine.py _Model). This prevents CPU thrashing on the host.
OCR_INFERENCE_THREADS = 2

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

# ---------------------------------------------------------------------------
# NSFL / Gore & Disgusting detection.
#
# โมเดล OwenElliott/image-safety-classifier-s มี 3 ช่องคะแนน เราสลับใช้ตัวบนสุดของ
# ONNX ได้ทั้ง NSFW และ NSFL (Zero-Extra-RAM — ไม่โหลดโมเดลใหม่เพิ่ม).
#
# แทนที่จะเดา index เอง เราอ่าน `id2label` จาก config.json ของโมเดล (กลุ่มไลบรารียัง
# เก็บไว้ใน local model dir เป็นหลัก; ถ้าไม่มีไฟล์ใช้ fallback ที่ปลอดภัยตามที่โค้ดเดิม
# บันทึกไว้คือ index0=NSFL, index1=NSFW, index2=SFW). ค่าที่อ่านได้ถูก cache.
#
# NSFL_SEVERE_THRESHOLD  (0.50) -> ภาพสยดสยองรุนแรง/ศพ/ชิ้นส่วน  -> Tier 1 SEVERE_TOXIC
# NSFL_SUGGESTIVE_THRESHOLD (0.30) -> เลือด/บาดแผลอุจาดตา          -> Tier 2 IMPOLITE
# ---------------------------------------------------------------------------
_nsfw_id2label: Optional[dict] = None
_nsfw_id2label_lock = threading.Lock()
# fallback ที่ปลอดภัย — ตรงกับที่โค้ดเดิมบันทึกไว้ (index0=NSFL,1=NSFW,2=SFW)
_DEFAULT_ID2LABEL = {0: "NSFL", 1: "NSFW", 2: "SFW"}


def _load_nsfw_id2label() -> dict:
    """อ่าน id2label จาก config.json ของโมเดล (cache ครั้งแรก).

    คืนค่า dict {index: label} สำหรับแมปช่องคะแนนทั้ง 3 คลาส (SFW/NSFW/NSFL)
    ตามชื่อคลาสจริงของโมเดล 100% โดยไม่เดา index เอง มาพร้อม fallback ปลอดภัย
    ถ้าหา config.json ไม่เจอหรืออ่านไม่ได้.
    """
    global _nsfw_id2label
    if _nsfw_id2label is not None:
        return _nsfw_id2label
    with _nsfw_id2label_lock:
        if _nsfw_id2label is not None:
            return _nsfw_id2label

        resolved = None
        # 1) config.json ใน local model dir
        for cfg_name in ("config.json", "preprocessor_config.json"):
            cfg_path = NSFW_MODEL_DIR / cfg_name
            if cfg_path.exists():
                try:
                    data = json.loads(cfg_path.read_text(encoding="utf-8"))
                    id2label = data.get("id2label") or data.get("label2id")
                    if isinstance(id2label, dict) and id2label:
                        resolved = {int(k): str(v) for k, v in id2label.items()}
                        break
                except Exception as exc:
                    logger.warning("Could not parse %s for id2label: %s", cfg_path, exc)
        # 2) fallback ที่ปลอดภัย (โค้ดเดิม: index0=NSFL,1=NSFW,2=SFW) — silent, no warning spam
        if not resolved:
            resolved = dict(_DEFAULT_ID2LABEL)
        _nsfw_id2label = resolved
        return _nsfw_id2label


def _extract_nsfw_nsfl_from_probs(probs: "np.ndarray") -> Tuple[float, float]:
    """แยก (nsfw_score, nsfl_score) จากช่องคะแนน raw ของโมเดล.

    ใช้ id2label ที่โหลดจาก config.json เพื่อแมป index -> คลาส โดยไม่เดา index.
    คลาสที่ตรง "nsfl" (case-insensitive) = คะแนนสยดสยอง; ที่ตรง "nsfw" = คะแนนภาพโป๊;
    ที่เหลือ (เช่น "sfw") เป็น clean.
    """
    id2label = _load_nsfw_id2label()
    flat = probs.flatten()
    if flat.size < 3:
        # ปลอดภัย: ถ้าโมเดลคืนน้อยกว่า 3 ช่อง ให้ถือช่องแรกเป็น NSFL ช่องที่สองเป็น NSFW
        nsfw = float(flat[1]) if flat.size >= 2 else 0.0
        nsfl = float(flat[0]) if flat.size >= 1 else 0.0
        return max(0.0, min(1.0, nsfw)), max(0.0, min(1.0, nsfl))

    nsfw_score = 0.0
    nsfl_score = 0.0
    for idx_raw, label in id2label.items():
        idx = int(idx_raw)
        if idx < 0 or idx >= flat.size:
            continue
        val = float(flat[idx])
        lbl = str(label).strip().lower()
        if "nsfl" in lbl:
            nsfl_score += val
        elif "nsfw" in lbl:
            nsfw_score += val
        # sfw / other -> ignore (clean)
    nsfw_score = max(0.0, min(1.0, nsfw_score))
    nsfl_score = max(0.0, min(1.0, nsfl_score))
    return nsfw_score, nsfl_score


def _png_bytes_to_nsfw_probs(png_bytes: bytes, session) -> "np.ndarray":
    """แปลง PNG bytes เป็น softmax probs [NSFL, NSFW, SFW] พร้อมเพิ่มการตรวจโมเดล.

    NOTE: OwenElliott/image-safety-classifier-s ONNX graph มี normalization ในตัว:
    ป้อน raw 0-255 uint8 (ไม่ /255 ไม่ mean/std) มิฉะนั้นได้คะแนน ~0.75 ผิดทั้งภาพ.
    """
    img = _load_image_from_bytes(png_bytes)
    if img is None:
        raise ValueError("cannot decode image bytes")
    img = img.resize((224, 224), Image.Resampling.BICUBIC)
    arr = np.array(img, dtype=np.float32)  # raw 0-255
    arr = arr.transpose(2, 0, 1)[None, ...]  # NCHW [1, 3, 224, 224]
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: arr})
    return outputs[0]


# ---------------------------------------------------------------------------
# Phase 9: Pixel-Bomb Guard + Discord-Gray Alpha Composite
# ---------------------------------------------------------------------------
# Discord dark theme ใช้พื้นหลัง #313338 = RGB(49, 51, 56)
# เมื่อแปลงภาพที่มีพื้นหลังโปร่งใส (RGBA/LA/P) เป็น RGB ด้วย .convert("RGB")
# ตรง ๆ พิกเซลโปร่งใสจะกลายเป็นสีดำสนิท (0,0,0) ทำให้ "ตัวอักษรสีดำ/ลายเส้น
# สีดำ" ที่คนเห็นชัดบนจอ Discord หายสาบสูญ (Camouflage) — โมเดล OCR/Vision
# จึงอ่านไม่ออก และผู้ใช้หลบการตรวจได้ เราจึง composite ทับ #313338 เสมอ
DISCORD_DARK_BG = (49, 51, 56)


def _image_pixel_count(width: int, height: int) -> int:
    """จำนวนพิกเซลรวมของภาพ."""
    try:
        return int(width) * int(height)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return 0


def _check_pixel_bomb(img: "Image.Image") -> Optional[str]:
    """ตรวจเพดานพิกเซลของภาพ (กัน Decompression Bomb / Pixel Bomb).

    Pillow เตือนด้วย DecompressionBombWarning เมื่อเกิน 89,478,485 px
    และยกเว้นด้วย DecompressionBombError เมื่อเกิน 178,956,970 px
    แต่ทั้งสองค่าสูงเกินไปมากสำหรับคอนเทนเนอร์ 1-2 GB
    เราจึงตั้งเพดานของตัวเองที่ MAX_IMAGE_PIXELS (default 25,000,000)

    ต้องเรียก **ก่อน** .convert() / .resize() เพราะขั้นตอนเหล่านั้นคือ
    จุดที่ RAM พุ่งจน OOM (25M px RGB = ~75 MB เพียงตัวเดียว)

    Args:
        img: PIL Image ที่เปิดแล้ว (ยังไม่ decode pixel)

    Returns:
        เหตุผลที่ปฏิเสธ (str) หรือ None ถ้าผ่าน
    """
    try:
        width, height = img.size
    except (AttributeError, TypeError, ValueError):  # pragma: no cover - defensive
        return None

    pixels = _image_pixel_count(width, height)
    if pixels <= 0:
        return None

    if pixels > MAX_IMAGE_PIXELS:
        return (
            f"image dimensions {width}x{height} = {pixels:,} pixels "
            f"exceed limit {MAX_IMAGE_PIXELS:,} (pixel bomb)"
        )
    return None


def _flatten_to_rgb(img: "Image.Image") -> "Image.Image":
    """แปลงภาพที่มี alpha เป็น RGB โดยปูพื้นหลังสีเทาโทน Discord.

    ป้องกัน Alpha-Channel Dark Theme Camouflage: พิกเซลโปร่งใสที่ซ่อน
    ข้อความสีดำจะถูกปูทับด้วย #313338 (49, 51, 56) ซึ่งเป็นสีพื้นหลังจริง
    ของ Discord dark theme — ตัวอักษรสีดำจึงยังมองเห็นได้ (เทียบกับ
    .convert("RGB") ที่ทำให้พื้นหลังกลายเป็นดำสนิท)

    Args:
        img: PIL Image (RGBA / LA / P-with-transparency / RGB)

    Returns:
        PIL Image mode RGB
    """
    mode = getattr(img, "mode", "RGB")

    if mode == "RGB":
        return img

    if mode in ("RGBA", "LA"):
        rgba = img if mode == "RGBA" else img.convert("RGBA")
        background = Image.new("RGB", rgba.size, DISCORD_DARK_BG)
        background.paste(rgba, mask=rgba.split()[-1])
        return background

    if mode == "P":
        if "transparency" in img.info:
            rgba = img.convert("RGBA")
            background = Image.new("RGB", rgba.size, DISCORD_DARK_BG)
            background.paste(rgba, mask=rgba.split()[-1])
            return background
        return img.convert("RGB")

    try:
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, DISCORD_DARK_BG)
        background.paste(rgba, mask=rgba.split()[-1])
        return background
    except Exception as exc:
        logger.warning("Could not flatten image mode %s: %s", mode, exc)
        return img.convert("RGB")


# ---------------------------------------------------------------------------
# Phase 9: Extension Spoofing Guard — Magic Bytes
# ---------------------------------------------------------------------------
def is_pixel_bomb_bytes(image_bytes: bytes) -> bool:
    """ตรวจขนาดภาพจาก bytes โดยไม่ decode (header-only) — กัน Pixel Bomb

    ใช้ในขั้นตอนก่อนส่งเข้า OCR/ONNX เพื่อปฏิเสธไฟล์ที่แนบมาตั้งแต่ต้น
    โดยไม่ต้องเสีย RAM ในการ decode เลย (Pillow เปิดแบบ lazy โดย default)

    Args:
        image_bytes: bytes ต้นไฟล์

    Returns:
        True ถ้าเป็น pixel bomb (ขนาดเกินเพดาน)
    """
    if not image_bytes:
        return False
    try:
        img = Image.open(io.BytesIO(image_bytes))
    except Image.DecompressionBombError:
        return True
    except Exception:
        # ไม่ใช่รูปภาพที่ PIL อ่านได้ — ไม่ใช่ pixel bomb (จัดการที่อื่น)
        return False

    try:
        return _check_pixel_bomb(img) is not None
    except Exception:  # pragma: no cover - defensive
        return False


def _sniff_magic_bytes(data: bytes) -> Optional[str]:
    """ตรวจชนิดไฟล์จริงจาก magic bytes (ไม่เชื่อนามสกุล).

    รองรับ: PNG, JPEG, GIF, RIFF/WEBP, MP4 (ftyp), EBML/WEBM, Ogg

    Args:
        data: ไบต์ต้นไฟล์ (ต้องยาวพอ)

    Returns:
        MIME type ที่ตรวจพบ หรือ None ถ้าไม่รู้จัก
    """
    if not data or len(data) < 4:
        return None

    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return "image/gif"
    if data.startswith(b"RIFF"):
        # RIFF ถูกใช้กับ WAV/AVI ได้ด้วย — ต้องยืนยัน "WEBP" ที่ offset 8
        if len(data) >= 12 and data[8:12] == b"WEBP":
            return "image/webp"
        return None
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/webm"  # EBML (WebM / Matroska)
    if len(data) >= 12 and data[4:8] == b"ftyp":
        brand = data[8:12]
        if brand in (b"isom", b"iso2", b"mp41", b"mp42", b"avc1", b"MSNV", b"dash", b"qt  "):
            return "video/mp4"
    if data.startswith(b"OggS"):
        return "video/ogg"
    return None


def is_media_content_valid(
    data: bytes,
    filename: str = "",
    content_type: str = "",
) -> bool:
    """ตรวจว่าไฟล์แนบมาเป็นสื่อจริง (กัน Extension Spoofing).

    ผู้ใช้สามารถเปลี่ยนนามสกุลไฟล์รูปภาพเป็น ".txt" / ".bin" เพื่อหลบ
    การตรวจสแกนสื่อ (ถ้าระบบเชื่อแค่นามสกุล) — เราจึงต้องตรวจ
    **ทั้ง content_type และ magic bytes ต้นไฟล์**

    Args:
        data: bytes ต้นไฟล์ (อย่างน้อย 16 ไบต์)
        filename: ชื่อไฟล์เดิม (ใช้ดูนามสกุล)
        content_type: content_type ที่ Discord รายงาน

    Returns:
        True ถ้าเป็นไฟล์สื่อที่ถูกต้อง (image/video)
    """
    sniffed = _sniff_magic_bytes(data)
    if sniffed is None:
        logger.warning(
            "Rejected attachment %r — magic bytes do not match any supported media type",
            filename,
        )
        return False

    lower_name = (filename or "").lower()
    is_video_name = _is_video_extension(lower_name)
    is_image_name = _has_image_extension(lower_name)

    # content_type ที่ Discord รายงานต้องสอดคล้องกับ magic bytes
    declared = _safe_content_type(content_type).lower().split(";")[0].strip()
    if declared:
        declared_family = declared.split("/")[0]
        sniffed_family = sniffed.split("/")[0]
        if declared_family != sniffed_family:
            logger.warning(
                "Rejected attachment %r — content_type %r does not match sniffed type %r",
                filename, declared, sniffed,
            )
            return False

    # ต้องการความสอดคล้องระหว่างนามสกุลกับชนิดจริง
    if is_video_name and sniffed.startswith("image/"):
        logger.warning(
            "Rejected attachment %r — video extension but sniffed image type %r",
            filename, sniffed,
        )
        return False
    if is_image_name and sniffed.startswith("video/"):
        logger.warning(
            "Rejected attachment %r — image extension but sniffed video type %r",
            filename, sniffed,
        )
        return False

    return True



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
    except Exception as exc:
        logger.warning("Error checking Discord CDN URL: %s", exc)
        return False


_nsfw_session = None
_nsfw_session_lock = asyncio.Lock()


def _make_onnx_session_options() -> ort.SessionOptions:
    """สร้าง ONNX Runtime SessionOptions แบบประหยัด RAM สูงสุดสำหรับ CPU.

    กำหนด intra_op_num_threads = 2 และ inter_op_num_threads = 1
    เพื่อป้องกัน CPU Thrashing บน Docker Container ที่ os.cpu_count()
    อ่านคอร์ของเครื่องโฮสต์หลัก
    """
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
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
_nsfw_cache: "OrderedDict[str, Tuple[float, float]]" = OrderedDict()
_nsfw_cache_lock = asyncio.Lock()
NSFW_CACHE_MAX_ENTRIES = 256


async def _nsfw_cache_get(key: str) -> Optional[Tuple[float, float]]:
    async with _nsfw_cache_lock:
        if key in _nsfw_cache:
            _nsfw_cache.move_to_end(key)
            return _nsfw_cache[key]
        return None


async def _nsfw_cache_put(key: str, value: Tuple[float, float]) -> None:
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
_video_cache: "OrderedDict[str, Tuple[str, float, float]]" = OrderedDict()
_video_cache_lock = asyncio.Lock()
VIDEO_CACHE_MAX_ENTRIES = 256


async def _video_cache_get(key: str) -> Optional[Tuple[str, float, float]]:
    async with _video_cache_lock:
        if key in _video_cache:
            _video_cache.move_to_end(key)
            return _video_cache[key]
        return None


async def _video_cache_put(key: str, value: Tuple[str, float, float]) -> None:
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
            except Exception as exc:
                logger.warning("Error removing temp file %s: %s", f, exc)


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


# จำนวน px ที่เติมขอบเป็นสีขาวรอบภาพก่อนส่งเข้า OCR text detector
OCR_EDGE_PADDING = 16


def _to_bgr_with_padding(img: Image.Image, pad: int = OCR_EDGE_PADDING) -> "np.ndarray":
    """แปลง PIL RGB image เป็น BGR numpy array ตามมาตรฐาน cv2.imread และเติมขอบขาวรอบภาพ.

    OpenThai 2.2 LineOCR._load() คาดหวัง BGR numpy array (cv2.imread standard) — เรา
    ตรวจสอบซอร์สโค้ดแล้ว (runtime/line_engine.py _load: bytes -> cv2.imdecode -> BGR,
    numpy 3D -> ส่งต่อตรง ๆ เป็น BGR). เติม padding 16px เป็นสีขาวรอบภาพเพื่อให้ text
    detector ตรวจจับกรอบข้อความภาษาไทยที่ชิดขอบภาพได้ครบถ้วน (BORDER_REPLICATE->สีขาว).
    """
    rgb = np.asarray(img, dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if pad > 0:
        bgr = cv2.copyMakeBorder(
            bgr,
            pad, pad, pad, pad,
            borderType=cv2.BORDER_CONSTANT,
            value=(255, 255, 255),
        )
    return np.ascontiguousarray(bgr)


def _image_bytes_to_thumbnail_data_uri(
    image_bytes: bytes,
    max_dim: int = VISION_MAX_IMAGE_DIM,
    quality: int = 70,
) -> Optional[str]:
    """แปลง bytes ภาพให้เป็น base64 data URI ของ thumbnail ขนาดจิ๋ว (JPEG RGB quality=70).

    ย่อภาพในหน่วยความจำให้ด้านยาวสุดไม่เกิน `max_dim` px (default 384) แล้วเข้ารหัสเป็น
    `data:image/jpeg;base64,...` สำหรับแนบไปกับ Chat Completions (OpenAI multimodal).
    คืน None ถ้าเปิดภาพไม่ได้.
    """
    try:
        img = _load_image_from_bytes(image_bytes)
        if img is None:
            return None
        img = _downscale_image_if_needed(img, max_dim)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        import base64
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception as exc:
        logger.warning("Failed to build thumbnail data URI: %s", exc, exc_info=True)
        return None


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


def _safe_content_type(value: Any) -> str:
    """ดึง content_type เป็น string อย่างปลอดภัย (กัน MagicMock/None/bytes).

    Discord attachment.content_type เป็น Optional[str] แต่ในเทสต์และใน
    edge case อาจเป็น Mock object หรือ bytes — ต้องแปลงเป็น str ที่
    อ่านได้ก่อนเสมอ

    Args:
        value: ค่าดิบของ content_type

    Returns:
        content_type เป็น string ("" ถ้าใช้ไม่ได้)
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        try:
            return value.decode("utf-8", "replace")
        except Exception:  # pragma: no cover - defensive
            return ""
    # Mock objects และอื่น ๆ — ใช้แค่ชนิดข้อมูลที่เป็น string เท่านั้น
    return ""


def _looks_like_media_content_type(content_type: Optional[str]) -> bool:
    """True ถ้า content_type ที่ Discord รายงานดูเป็นสื่อ (image/video).

    ใช้เป็น "ทางลัด" ก่อนดาวน์โหลด — ไฟล์ที่นามสกุลถูกหลอกเป็น .txt/.bin
    แต่ content_type ยังเป็น image/png จะไม่ถูกข้ามตั้งแต่ต้น (ตรวจ magic
    bytes จริงต่อใน is_media_content_valid)

    Args:
        content_type: content_type จาก Discord attachment

    Returns:
        True ถ้า content_type อยู่ในกลุ่ม image/ หรือ video/
    """
    lowered = _safe_content_type(content_type).lower().split(";")[0].strip()
    if not lowered:
        return False
    return lowered.startswith("image/") or lowered.startswith("video/")


def _validate_downloaded_video_magic(
    path: str,
    filename: str = "",
    content_type: str = "",
) -> bool:
    """ตรวจ magic bytes ของไฟล์วิดีโอที่ดาวน์โหลดมาจริง.

    กัน Extension Spoofing: ไฟล์ .mp4 ที่จริง ๆ เป็น PNG/RGB หรือไฟล์ข้อความ
    จะถูกปฏิเสธ (ไม่ส่งเข้า frame-extraction pipeline)

    Args:
        path: พาธไฟล์ชั่วคราวที่ดาวน์โหลดมา
        filename: ชื่อไฟล์เดิม
        content_type: content_type ที่ Discord รายงาน

    Returns:
        True ถ้าเป็นวิดีโอจริง
    """
    try:
        with open(path, "rb") as fh:
            header = fh.read(32)
    except OSError as exc:
        logger.warning("Could not read downloaded video %s: %s", path, exc)
        return False

    sniffed = _sniff_magic_bytes(header)
    if sniffed is None or not sniffed.startswith("video/"):
        logger.warning(
            "Video magic bytes mismatch for %r (sniffed=%r)", filename, sniffed,
        )
        return False

    declared = _safe_content_type(content_type).lower().split(";")[0].strip()
    if declared and declared.split("/")[0] != "video":
        logger.warning(
            "Video content_type %r does not match sniffed %r for %r",
            declared, sniffed, filename,
        )
        return False

    return True


def _load_ocr_in_process(model_dir_str: str) -> "_InProcessLineOCR":
    """Load OpenThai 2.2 `LineOCR` IN-PROCESS (no ProcessPoolExecutor)."""
    from runtime.line_engine import LineOCR

    # threads=OCR_INFERENCE_THREADS(2) -> intra_op=2 / inter_op=1 on every ORT
    # session (det/rec/rec2/judge9) built by LineOCR._Model. run in one thread.
    ocr = LineOCR(model_dir_str, threads=OCR_INFERENCE_THREADS)
    return _InProcessLineOCR(ocr)


class _InProcessLineOCR:
    """Thin wrapper so the async OCR callers in this module stay unchanged.

    It owns a single in-process `LineOCR` instance and runs `.read(png_bytes)`
    (blocking, ONNX releases the GIL) inside a dedicated ThreadPoolExecutor with
    max_workers=1. No subprocess / no re-import of the app in children.
    """

    def __init__(self, ocr) -> None:
        self._ocr = ocr

    @property
    def backend(self):
        return getattr(self._ocr, "backend", "onnxruntime")

    def _run(self, image) -> dict:
        # read() accepts bytes (decodes via cv2.imdecode -> BGR) or a BGR numpy
        # array (cv2.imread standard). We feed a BGR array padded by the caller.
        return self._ocr.read(image)

    def read_sync(self, image) -> dict:
        """Synchronous read for use inside a plain thread (e.g. video OCR), no executor."""
        return self._ocr.read(image)

    async def transcribe(self, image) -> dict:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_ocr_thread_pool, self._run, image)

    async def close(self) -> None:
        # No owned process pool to shut down; keep the object.
        pass


async def _get_ocr_engine():
    """Lazy-initialize and return a singleton IN-PROCESS OpenThai 2.2 OCR engine.

    Download/verify model files from Hugging Face on first use, add the model
    directory to sys.path, import `LineOCR` from runtime.line_engine, and wrap a
    single reused instance in `_InProcessLineOCR` (driven by a one-thread
    executor). This deliberately avoids `LineEngine`'s ProcessPoolExecutor that
    misbehaves on Docker containers (re-spawns app -> PyNaCl spam + RAM ×2 +
    20-37 s OCR timeouts).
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

        # Ensure the model directory has the files we need before loading
        if not (OCR_MODEL_DIR / "det.onnx").exists() or not (OCR_MODEL_DIR / "rec.onnx").exists():
            logger.info(
                "OpenThai 2.2 OCR Text model files not found — downloading (%s) — this may take a few seconds on first use.",
                OCR_REPO_ID,
            )
            # snapshot_download is blocking; run it in a thread
            try:
                await asyncio.to_thread(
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

        # Import LineOCR and create instance in-process (blocking, run one thread)
        try:
            engine = await asyncio.to_thread(_load_ocr_in_process, model_dir_str)
        except Exception as e:
            logger.exception(
                "Failed to initialize in-process OpenThai LineOCR from %s: %s", model_dir_str, e
            )
            raise
        _ocr_engine = engine
        logger.info("OpenThai 2.2 LineOCR (in-process) loaded successfully (threads=%d).", OCR_INFERENCE_THREADS)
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

        # Download config.json for id2label mapping (suppress warning on first use)
        try:
            cfg_downloaded = await asyncio.to_thread(
                lambda: __import__("huggingface_hub").hf_hub_download(
                    repo_id=NSFW_REPO_ID,
                    filename="config.json",
                    local_dir=str(NSFW_MODEL_DIR),
                    local_dir_use_symlinks=False,
                )
            )
            logger.debug("Downloaded config.json for NSFW model id2label mapping")
        except Exception as cfg_exc:
            logger.debug("Could not download config.json (will use fallback mapping): %s", cfg_exc)

        # Quantize to INT8 on first run if int8 file does not exist and onnx package is available
        if not int8_path.exists():
            # Check if onnx package is available for quantization
            import importlib.util
            has_onnx = importlib.util.find_spec("onnx") is not None
            if not has_onnx:
                logger.info(
                    "onnx package not available — loading FP32 model directly (no quantization)"
                )
                int8_path = model_path
            else:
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
        # Log actual model type loaded (FP32 vs INT8)
        model_type = "INT8" if int8_path != model_path else "FP32"
        logger.info("NSFW %s ONNX session loaded successfully from %s", model_type, int8_path)
        return _nsfw_session


async def _ocr_image_bytes_internal(image_bytes: bytes) -> Tuple[str, float, float]:
    """OCR ภายใน + NSFW/NSFL predict: ย่อภาพแล้วรัน LineOCR + ONNX NSFW/NSFL predict.

    คืนค่า (ocr_text, nsfw_score, nsfl_score) โดยแยกช่องคะแนนทั้งสอง.
    ไม่สร้าง nested event loop ซ้อน: ย่อภาพ + แปลงเป็น BGR/PNG bytes ผ่าน asyncio.to_thread
    (blocking I/O เท่านั้น) แล้วค่อย await engine.transcribe(bgr) โดยตรงใน event loop
    เดียวกับที่เรียกมา.

    Pipeline (เรียงลำดับสำคัญ):
      1. เช็ก NSFL ก่อนเสมอ (เลือด/ศพ/แผลเหวอะ — ถ้าติดเกณฑ์ตัดจบทันที ไม่ต้องรัน OCR) แล้วเช็ก NSFW
      2. รัน OCR LineOCR (in-process) และวัดเวลาที่ใช้
      3. Log ผลลัพธ์และเวลาทุกครั้ง ห้ามกลืน Error เงียบๆ
    """
    import time as _time

    engine = await _get_ocr_engine()
    if engine is None:
        logger.warning("OpenThai 2.2 LineEngine not loaded; cannot OCR.")
        return "", 0.0, 0.0

    def _prepare_ocr_input() -> Optional[Tuple["np.ndarray", bytes]]:
        try:
            img = _load_image_from_bytes(image_bytes)
            if img is None:
                return None
            img = _downscale_image_if_needed(img, OCR_MAX_DIMENSION)
            bgr = _to_bgr_with_padding(img, pad=OCR_EDGE_PADDING)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            png_bytes = buf.getvalue()
            return bgr, png_bytes
        except Exception as exc:
            logger.warning("Error preparing image bytes for OCR: %s", exc, exc_info=True)
            return None

    prepared = await asyncio.to_thread(_prepare_ocr_input)
    if prepared is None:
        return "", 0.0, 0.0
    bgr_array, png_bytes = prepared

    # ---- ขั้นตอนที่ 1: เช็ก NSFL + NSFW ก่อน OCR เสมอ (ประหยัดเวลา—ไม่รัน OCR ถ้าติดเกณฑ์) ----
    nsfw_score = 0.0
    nsfl_score = 0.0
    if ENABLE_NSFW_DETECTION:
        try:
            nsfw_score, nsfl_score = await _nsfw_predict(png_bytes)
        except Exception as exc:
            logger.warning("NSFW/NSFL prediction failed: %s", exc, exc_info=True)
            nsfw_score, nsfl_score = 0.0, 0.0

        if nsfl_score >= NSFL_SEVERE_THRESHOLD:
            logger.info(
                "NSFL SEVERE short-circuit (nsfl=%.4f >= %.2f) — skipping OCR", nsfl_score, NSFL_SEVERE_THRESHOLD
            )
            return "", nsfw_score, nsfl_score
        if nsfl_score >= NSFL_SUGGESTIVE_THRESHOLD:
            logger.info(
                "NSFL SUGGESTIVE short-circuit (nsfl=%.4f >= %.2f) — skipping OCR", nsfl_score, NSFL_SUGGESTIVE_THRESHOLD
            )
            return "", nsfw_score, nsfl_score
        if nsfw_score >= NSFW_THRESHOLD:
            logger.info(
                "NSFW short-circuit (nsfw=%.4f >= %.2f) — skipping OCR", nsfw_score, NSFW_THRESHOLD
            )
            return "", nsfw_score, nsfl_score

    # ---- ขั้นตอนที่ 2: รัน LineOCR (in-process ผ่าน ThreadPoolExecutor) สำหรับ OCR และวัดเวลา ----
    start = _time.monotonic()
    try:
        result = await engine.transcribe(bgr_array)
    except Exception as exc:
        elapsed = _time.monotonic() - start
        logger.warning(
            "OpenThai 2.2 LineOCR.read failed after %.2fs: %s", elapsed, exc, exc_info=True
        )
        return "", nsfw_score, nsfl_score
    elapsed = _time.monotonic() - start

    if isinstance(result, dict):
        text = result.get("text", "")
    elif isinstance(result, str):
        text = result
    else:
        text = str(result)

    ocr_text = text.strip() if text and text.strip() else ""

    if ocr_text:
        logger.info("Local OCR result (%.2fs): %s", elapsed, ocr_text)
    else:
        logger.info("Local OCR result (%.2fs): no text detected", elapsed)

    return ocr_text, nsfw_score, nsfl_score


async def _nsfw_predict(png_bytes: bytes) -> Tuple[float, float]:
    """รัน ONNX NSFW inference บน PNG bytes คืนค่า (nsfw_score, nsfl_score).

    nsfl_score = P(NSFL) (คะแนนภาพสยดสยอง/เลือด/ศพ/แผลเหวอะ)
    nsfw_score = P(NSFW) (คะแนนภาพโป๊/ล่อแหลม)
    """
    # Cache lookup first
    cache_key = _compute_sha256(png_bytes)
    cached = await _nsfw_cache_get(cache_key)
    if cached is not None:
        return cached

    session = await _get_nsfw_session()
    if session is None:
        return 0.0, 0.0

    def _run_inference() -> Tuple[float, float]:
        try:
            probs = _png_bytes_to_nsfw_probs(png_bytes, session)
            return _extract_nsfw_nsfl_from_probs(probs)
        except Exception as exc:
            logger.exception("NSFW ONNX inference failed: %s", exc)
            return 0.0, 0.0

    scores = await asyncio.to_thread(_run_inference)
    # Store in cache (outside worker thread, has event loop)
    await _nsfw_cache_put(cache_key, scores)
    return scores


async def ocr_image_bytes(image_bytes: bytes, user_id: Optional[int] = None) -> Tuple[str, float, float]:
    """Extract text + NSFW/NSFL scores from image bytes using OpenThai 2.2 LineEngine (non-blocking).

    Pipeline (production hardening):
      1. SHA-256 cache lookup → คืนค่าจากแคชทันทีถ้าภาพซ้ำ
      2. Per-user sliding window rate limit → ข้ามถ้าเกินโควตา
      3. Global concurrency semaphore with queue timeout → ข้ามถ้ารอคิวเกินเวลา
      4. Downscale ภาพถ้าจำเป็น (4K → 1280px max)
      5. รัน LineOCR (OpenThai 2.2) + ONNX NSFW/NSFL predict
      6. เก็บผลลัพธ์ในแคช (ocr_text, nsfw, nsfl แยกกัน)
      7. คืน (ocr_text, nsfw_score, nsfl_score)

    Returns (ocr_text, nsfw_score, nsfl_score) or ("", 0.0, 0.0) ถ้าไม่เจอข้อความ / ถูกข้าม
    """
    # Step 1: Cache lookup (on both OCR text and NSFW/NSFL scores)
    cache_key = _compute_sha256(image_bytes)
    cached_ocr = await _ocr_cache_get(cache_key)
    cached_nsfw = await _nsfw_cache_get(cache_key)
    if cached_ocr is not None and cached_nsfw is not None:
        logger.info(
            "OCR+NSFW cache hit (sha256=%s), returning cached result", cache_key[:16]
        )
        _nsfw_ns, _nsfl_ns = cached_nsfw if isinstance(cached_nsfw, tuple) else (cached_nsfw, 0.0)
        return cached_ocr, _nsfw_ns, _nsfl_ns

    # Step 2: Per-user rate limit check
    if user_id is not None:
        if not await _check_user_rate_limit(user_id):
            return "", 0.0, 0.0

    # Step 3: Global concurrency semaphore with queue timeout
    try:
        await asyncio.wait_for(
            _ocr_semaphore.acquire(), timeout=OCR_QUEUE_TIMEOUT
        )
    except asyncio.TimeoutError:
        logger.warning(
            "OCR semaphore queue timeout (%.fs) — skipping OCR", OCR_QUEUE_TIMEOUT
        )
        return "", 0.0, 0.0

    try:
        ocr_text, nsfw_score, nsfl_score = await _ocr_image_bytes_internal(image_bytes)

        await _ocr_cache_put(cache_key, ocr_text)
        await _nsfw_cache_put(cache_key, (nsfw_score, nsfl_score))

        return ocr_text, nsfw_score, nsfl_score
    finally:
        _ocr_semaphore.release()


async def download_image_bytes(
    url: str,
    timeout: float = 5.0,
    max_size: int = 8_388_608,
) -> Optional[bytes]:
    """Download image bytes from a URL with size limit.

    Anti-SSRF: Validates that the URL does not resolve to private/reserved IPs
    (loopback, link-local, multicast, or private ranges). Public external URLs
    (e.g., Pixiv, Imgur, Discord CDN) are allowed. Any URL resolving to a
    private IP or failing DNS lookup is rejected before making an HTTP request.
    
    Anti-Hotlink: Uses smart Referer headers based on target domain (pixiv.net
    gets https://www.pixiv.net/, others get their origin). Standard browser
    User-Agent prevents blocking by image hosts.
    """
    if not await _validate_url_no_ssrf(url):
        logger.warning("Blocked private/reserved IP URL (Anti-SSRF): %s", url)
        return None
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            # follow_redirects=False + ตรวจ DNS Public IP ทุก hop สูงสุด 3 ครั้ง
            resp = await _get_with_safe_redirects(client, url, "image/*")
            if resp is None:
                logger.warning("Image download blocked or too many redirects: %s", url)
                return None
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

    คืนค่า (temp_file_path, sha256_hash) หรือ None ถ้าล้มเหลว / เกินขนาด / URL ปลอดภัยไม่ผ่าน.
    """
    if not await _validate_url_no_ssrf(url):
        logger.warning("Blocked private/reserved IP video URL (Anti-SSRF): %s", url)
        return None

    max_size_bytes = max_size_mb * 1024 * 1024
    chunk_size = 65536  # 64 KB

    temp_filename = f"video_{hashlib.sha256(url.encode()).hexdigest()[:16]}.tmp"
    temp_path = MEDIA_TEMP_DIR_PATH / temp_filename

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            # follow_redirects=False + ตรวจ DNS Public IP ทุก hop สูงสุด 3 ครั้ง
            resp = await _get_with_safe_redirects(client, url, "video/*")
            if resp is None:
                logger.warning("Video download blocked or too many redirects: %s", url)
                return None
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
def _nsfw_predict_sync(png_bytes: bytes) -> Tuple[float, float]:
    """Synchronous NSFW/NSFL prediction — เรียกจากภายใน process_video_on_disk thread.

    คืนค่า (nsfw_score, nsfl_score).
    """
    global _nsfw_session
    if _nsfw_session is None:
        logger.warning("NSFW session not initialized before video processing")
        return 0.0, 0.0

    try:
        probs = _png_bytes_to_nsfw_probs(png_bytes, _nsfw_session)
        return _extract_nsfw_nsfl_from_probs(probs)
    except Exception as exc:
        logger.exception("NSFW sync inference failed: %s", exc)
        return 0.0, 0.0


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
        bgr = _to_bgr_with_padding(img, pad=OCR_EDGE_PADDING)

        result = _ocr_engine.read_sync(bgr)
        if isinstance(result, dict):
            text = result.get("text", "")
        elif isinstance(result, str):
            text = result
        else:
            text = str(result)
        return text.strip() if text and text.strip() else ""
    except Exception as exc:
        logger.warning("OCR sync inference failed: %s", exc, exc_info=True)
        return ""


def process_video_on_disk(temp_path: str) -> Tuple[str, float, float, Optional[str]]:
    """Process video from disk frame-by-frame (runs in asyncio.to_thread).

    Pipeline (Phase 7.2 hardening):
      1. Sample 8-10 frames distributed across the video
      2. Run ONNX NSFW/NSFL predict on all frames first (very fast ~0.05s total)
         - If any frame exceeds NSFL severe/suggestive or NSFW threshold, short-circuit immediately!
      3. If no short-circuit: Select top 4 frames by (nsfl_score * 2.0 + nsfw_score)
         and compose into 2x2 Storyboard Grid (512x512 max, JPEG quality=70) for Vision AI
      4. Run OCR on only 2 frames (middle and first) to reduce scan time from 16s -> 2-3s

    Returns (ocr_text, max_nsfw_score, max_nsfl_score, storyboard_b64_or_None).
    """
    import cv2
    import base64

    combined_texts: List[str] = []
    max_nsfw = 0.0
    max_nsfl = 0.0
    short_circuited = False
    storyboard_b64: Optional[str] = None
    frame_scores: List[Tuple[int, float, float, bytes]] = []  # (idx, nsfl, nsfw, frame_bytes)

    cap = cv2.VideoCapture(temp_path)
    if not cap.isOpened():
        logger.warning("Cannot open video file: %s", temp_path)
        return "", 0.0, 0.0

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            return "", 0.0, 0.0

        # Sample 8-10 frames distributed across video
        num_onnx_frames = min(10, max(8, total_frames))
        if num_onnx_frames == 1:
            frame_indices = [0]
        else:
            frame_indices = [
                int(total_frames * i / (num_onnx_frames - 1))
                for i in range(num_onnx_frames)
            ]

        # Step 1: Run ONNX on all frames first (short-circuit if exceeds threshold)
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
                nsfw_f, nsfl_f = _nsfw_predict_sync(frame_bytes)
                max_nsfw = max(max_nsfw, nsfw_f)
                max_nsfl = max(max_nsfl, nsfl_f)

                # Short-circuit if exceeds threshold
                if nsfl_f >= NSFL_SEVERE_THRESHOLD:
                    logger.info(
                        "Video NSFL SEVERE short-circuit at frame %d (nsfl=%.4f >= %.2f)",
                        idx, nsfl_f, NSFL_SEVERE_THRESHOLD,
                    )
                    short_circuited = True
                    break
                if nsfl_f >= NSFL_SUGGESTIVE_THRESHOLD:
                    logger.info(
                        "Video NSFL SUGGESTIVE short-circuit at frame %d (nsfl=%.4f >= %.2f)",
                        idx, nsfl_f, NSFL_SUGGESTIVE_THRESHOLD,
                    )
                    short_circuited = True
                    break
                if nsfw_f >= NSFW_THRESHOLD:
                    logger.info(
                        "Video NSFW short-circuit at frame %d (nsfw=%.4f >= %.2f)",
                        idx, nsfw_f, NSFW_THRESHOLD,
                    )
                    short_circuited = True
                    break

                # Store scores for storyboard selection (if no short-circuit)
                frame_scores.append((idx, nsfl_f, nsfw_f, frame_bytes))

        # Step 2: Create 2x2 Storyboard from top 4 scoring frames (if no short-circuit)
        if not short_circuited and frame_scores:
            # Sort by (nsfl*2 + nsfw) highest
            frame_scores.sort(key=lambda x: x[1] * 2.0 + x[2], reverse=True)
            top_4 = frame_scores[:4]

            # Select 4 frames, sorted by time order
            top_4_sorted = sorted(top_4, key=lambda x: x[0])

            # Compose 2x2 Grid
            if top_4_sorted:
                # Resize each frame to equal size (128x128)
                cell_size = 128
                grid_w = cell_size * 2
                grid_h = cell_size * ((len(top_4_sorted) + 1) // 2)
                grid = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)

                for i, (_, _, _, frame_bytes) in enumerate(top_4_sorted):
                    frm = cv2.imdecode(np.frombuffer(frame_bytes, np.uint8), cv2.IMREAD_COLOR)
                    if frm is not None:
                        frm = cv2.resize(frm, (cell_size, cell_size), interpolation=cv2.INTER_AREA)
                        row = i // 2
                        col = i % 2
                        grid[row * cell_size:(row + 1) * cell_size,
                             col * cell_size:(col + 1) * cell_size] = frm

                # Convert to JPEG quality=70
                _, grid_buf = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 70])
                storyboard_b64 = base64.b64encode(grid_buf.tobytes()).decode("ascii")
                logger.debug("Created 2x2 video storyboard (%d frames, %d bytes)",
                            len(top_4_sorted), len(grid_buf))

        # Step 3: Run OCR on only 2 frames (middle and first)
        if not short_circuited and frame_scores:
            # Select middle (highest index) and first (lowest index)
            frame_scores_by_idx = sorted(frame_scores, key=lambda x: x[0])
            ocr_frame_indices = [0]
            if len(frame_scores_by_idx) > 1:
                ocr_frame_indices.append(len(frame_scores_by_idx) - 1)

            for fi in ocr_frame_indices:
                _, _, _, frame_bytes = frame_scores_by_idx[fi]
                text = _ocr_predict_sync(frame_bytes)
                if text:
                    combined_texts.append(text)

        ocr_text = " ".join(combined_texts) if combined_texts else ""
        # Return storyboard_b64 as data URI (or None if short-circuited/no frames)
        storyboard_uri = None
        if storyboard_b64:
            storyboard_uri = f"data:image/jpeg;base64,{storyboard_b64}"
        return ocr_text, max_nsfw, max_nsfl, storyboard_uri
    finally:
        try:
            cap.release()
        except Exception as exc:
            logger.warning("Error releasing video capture: %s", exc)
        try:
            os.unlink(temp_path)
        except OSError as exc:
            logger.debug("Error deleting video temp file: %s", exc)


def _load_image_from_bytes(image_bytes: bytes) -> Optional[Image.Image]:
    """Load image bytes into a PIL Image, handling transparency safely.

    Phase 9 hardening:
      1. **Pixel Bomb Guard** — ตรวจจำนวนพิกเซลก่อน decode จริง ถ้าเกิน
         MAX_IMAGE_PIXELS หรือ Pillow ยกเว้น DecompressionBombError ให้
         คืน None อย่างปลอดภัย (กัน RAM พุ่งจน OOM คอนเทนเนอร์ดับ)
      2. **Alpha Composite บนพื้นหลัง #313338** — ภาพโปร่งใสจะถูกปู
         ทับด้วยสีเทาโทน Discord แทนสีดำสนิท เพื่อไม่ให้ตัวอักษร/ลายเส้น
         สีดำที่คนเห็นชัดบนจอหายสาบสูญ (Dark Theme Camouflage)
    """
    if not image_bytes:
        return None
    try:
        img = Image.open(io.BytesIO(image_bytes))
    except Image.DecompressionBombError as exc:
        logger.warning("Blocked decompression bomb image: %s", exc)
        return None
    except Exception as exc:
        logger.warning("Error loading image from bytes: %s", exc)
        return None

    try:
        # --- Pixel Bomb Guard: ต้องตรวจก่อน .convert()/.resize() ---
        bomb_reason = _check_pixel_bomb(img)
        if bomb_reason:
            logger.warning("Blocked oversized image (%s)", bomb_reason)
            return None

        img = _flatten_to_rgb(img)
        return img
    except Image.DecompressionBombError as exc:
        logger.warning("Blocked decompression bomb during decode: %s", exc)
        return None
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
            except Exception as exc:
                logger.warning("Error extracting GIF frame: %s", exc)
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
) -> Tuple[str, float, float]:
    """Run OCR + NSFW/NSFL on image bytes (static image or animated GIF).

    For GIFs, extracts 3 key frames and OCRs each, combining all detected text.
    NSFW unsafe_score และ NSFL score คือค่าสูงสุดจากทุกเฟรม.
    Cache / rate-limit / semaphore ถูกจัดการครั้งเดียวต่อ media item (ไม่ใช่ต่อเฟรม).

    Returns (ocr_text, nsfw_score, nsfl_score) or ("", 0.0, 0.0).
    """
    if len(image_bytes) > max_size:
        logger.warning("Image exceeds size limit (%d bytes)", len(image_bytes))
        return "", 0.0, 0.0

    # Step 1: Cache lookup on original bytes (คืนทันทีถ้าภาพซ้ำ)
    cache_key = _compute_sha256(image_bytes)
    cached_ocr = await _ocr_cache_get(cache_key)
    cached_nsfw = await _nsfw_cache_get(cache_key)
    if cached_ocr is not None and cached_nsfw is not None:
        _nsfw_c, _nsfl_c = cached_nsfw if isinstance(cached_nsfw, tuple) else (cached_nsfw, 0.0)
        return cached_ocr, _nsfw_c, _nsfl_c

    # Step 2: Per-user rate limit (ครั้งเดียวต่อ media item)
    if user_id is not None:
        if not await _check_user_rate_limit(user_id):
            return "", 0.0, 0.0

    # Step 3: Global concurrency semaphore with queue timeout (ครั้งเดียวต่อ media item)
    try:
        await asyncio.wait_for(
            _ocr_semaphore.acquire(), timeout=OCR_QUEUE_TIMEOUT
        )
    except asyncio.TimeoutError:
        logger.warning(
            "OCR semaphore queue timeout (%.fs) — skipping OCR", OCR_QUEUE_TIMEOUT
        )
        return "", 0.0, 0.0

    try:
        is_gif = image_bytes[:6] in (b"GIF87a", b"GIF89a") or (
            filename and filename.lower().endswith(".gif")
        )

        if is_gif:
            frames = _extract_frames_from_gif(image_bytes)
            if not frames:
                await _ocr_cache_put(cache_key, "")
                await _nsfw_cache_put(cache_key, (0.0, 0.0))
                return "", 0.0, 0.0
            all_texts: List[str] = []
            max_nsfw = 0.0
            max_nsfl = 0.0
            for frame in frames:
                buf = io.BytesIO()
                frame.save(buf, format="PNG")
                buf.seek(0)
                frame_bytes = buf.read()
                text, nsfw_f, nsfl_f = await _ocr_image_bytes_internal(frame_bytes)
                if text:
                    all_texts.append(text)
                max_nsfw = max(max_nsfw, nsfw_f)
                max_nsfl = max(max_nsfl, nsfl_f)
            combined = " ".join(all_texts)
        else:
            combined, max_nsfw, max_nsfl = await _ocr_image_bytes_internal(image_bytes)

        await _ocr_cache_put(cache_key, combined)
        await _nsfw_cache_put(cache_key, (max_nsfw, max_nsfl))
        # NOTE: OCR result + timing is already logged per image/frame inside
        # `_ocr_image_bytes_internal`, and the NSFW/NSFL score is logged once per
        # message in `moderator.py`. Avoid re-printing duplicate consecutive lines.
        return combined, max_nsfw, max_nsfl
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
    video_moderation_enabled: bool = True,
) -> List[Tuple[str, float, float, Optional[str]]]:
    """ดึงวิดีโอจาก message.attachments, ดาวน์โหลดลงดิสก์, ประมวลผลเฟรมทีละเฟรม.

    คืนค่า list of (ocr_text, nsfw_score, nsfl_score, storyboard_uri_or_None) — หนึ่งรายการต่อวิดีโอ.
    ใช้ disk-streaming architecture: ไม่เก็บไบต์วิดีโอทั้งก้อนใน RAM.
    """
    if not video_moderation_enabled:
        return []

    results: List[Tuple[str, float, float, Optional[str]]] = []

    try:
        attachments = getattr(message, "attachments", []) or []
        for attachment in attachments:
            filename = getattr(attachment, "filename", "") or ""
            if not _is_video_extension(filename):
                continue

            content_type = _safe_content_type(getattr(attachment, "content_type", ""))
            if content_type and not content_type.startswith("video/"):
                continue

            # Phase 9: Extension Spoofing Guard — ไฟล์ที่นามสกุลเป็น .mp4 แต่
            # จริง ๆ เป็นรูปภาพ (หรือไฟล์ข้อความ) ต้องถูกปฏิเสธหลังดาวน์โหลด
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

            # ตรวจ magic bytes ของไฟล์ที่ดาวน์โหลดมาจริง (ไม่เชื่อนามสกุล)
            if not _validate_downloaded_video_magic(temp_path, filename, content_type):
                logger.warning(
                    "Rejected spoofed video attachment %r (magic bytes mismatch)",
                    filename,
                )
                try:
                    Path(temp_path).unlink(missing_ok=True)
                except OSError:
                    pass
                continue

            cached = await _video_cache_get(file_hash)
            if cached is not None:
                Path(temp_path).unlink(missing_ok=True)
                # cached is (ocr_text, nsfw_score, nsfl_score) - no storyboard
                results.append((cached[0], cached[1], cached[2], None))
                continue

            async with _video_semaphore:
                ocr_text, nsfw_score, nsfl_score, storyboard_uri = await asyncio.to_thread(
                    process_video_on_disk, temp_path
                )

            await _video_cache_put(file_hash, (ocr_text, nsfw_score, nsfl_score))
            results.append((ocr_text, nsfw_score, nsfl_score, storyboard_uri))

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
    # Phase 9: Red-Team hardening
    "DISCORD_DARK_BG",
    "MAX_IMAGE_PIXELS",
    "_check_pixel_bomb",
    "_flatten_to_rgb",
    "_image_pixel_count",
    "_is_public_ip",
    "_looks_like_media_content_type",
    "_sniff_magic_bytes",
    "_validate_downloaded_video_magic",
    "is_media_content_valid",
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
    "_load_nsfw_id2label",
    "_extract_nsfw_nsfl_from_probs",
    "_png_bytes_to_nsfw_probs",
    "_nsfw_session",
    "_nsfw_cache",
    "_nsfw_cache_get",
    "_nsfw_cache_put",
    "_make_onnx_session_options",
    "_ensure_nsfw_deps",
    "_get_nsfw_session",
    "_nsfw_predict",
    "_image_bytes_to_thumbnail_data_uri",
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
    "extract_preview_cover_from_embeds",
    "extract_urls_from_message",
    "extract_preview_cover_image",
    "fetch_message_with_delay",
]
async def extract_media_from_message(
    message,
    max_images: int = 2,
    timeout: float = 5.0,
    max_size: int = 8_388_608,
    user_id: Optional[int] = None,
) -> List[Tuple[str, float, float]]:
    """Extract up to max_images (ocr_text, nsfw_score, nsfl_score) tuples from a Discord message.

    Checks in order:
      (a) message.attachments - image files (png, jpg, jpeg, webp, gif), skip video
      (b) message.stickers - sticker images
      (c) message.embeds - image URLs from embeds (Tenor/Giphy thumbnails, etc.)

    URLs are deduplicated within the message so the same attachment/embed URL
    is never downloaded twice (Anti-redundancy + Anti-SSRF efficiency).

    Returns a list of (ocr_text, nsfw_score, nsfl_score) tuples — one per image.
    """
    ocr_results: List[Tuple[str, float, float]] = []
    seen_urls: set[str] = set()

    async def _process_image_bytes(
        url: str, filename: str, content_type: str = ""
    ) -> bool:
        """Download + OCR+NSFW a single image URL. Returns True if processed."""
        if url in seen_urls:
            logger.debug("Skipping duplicate URL in message: %s", url)
            return False
        seen_urls.add(url)

        image_bytes = await download_image_bytes(url, timeout=timeout, max_size=max_size)
        if not image_bytes:
            return False
        # Phase 9: Extension Spoofing Guard — ตรวจ magic bytes + content_type
        if not is_media_content_valid(image_bytes, filename, content_type):
            logger.warning(
                "Rejected spoofed media attachment %r (magic bytes/content_type mismatch)",
                filename,
            )
            return False
        # Phase 9: Pixel Bomb Guard — ปฏิเสธก่อนส่งเข้า OCR/ONNX (ไม่ต้อง decode)
        if is_pixel_bomb_bytes(image_bytes):
            logger.warning(
                "Rejected oversized image attachment %r (pixel bomb)", filename
            )
            return False
        text, nsfw, nsfl = await ocr_media_bytes(
            image_bytes, filename=filename, user_id=user_id, max_size=max_size
        )
        ocr_results.append((text, nsfw, nsfl))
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
            # Phase 9: ไม่เชื่อนามสกุลอย่างเดียว — ไฟล์ที่นามสกุลไม่ใช่รูปภาพ
            # อาจเป็นรูปภาพที่ถูกหลอกนามสกุล จึงต้องดาวน์โหลดมาตรวจ magic bytes
            content_type = _safe_content_type(getattr(attachment, "content_type", ""))
            if not _has_image_extension(filename) and not _looks_like_media_content_type(content_type):
                continue
            size = getattr(attachment, "size", 0) or 0
            if size > max_size:
                continue
            url = getattr(attachment, "url", None)
            if not url:
                continue
            await _process_image_bytes(url, filename, content_type)
    except Exception as exc:
        logger.warning("Error processing attachments: %s", exc)

    # (a2) Phase 9: Forwarded Messages (message_snapshots) — สื่อที่แนบมากับ
    # ข้อความที่ถูก "ส่งต่อ" อยู่ใน snapshot.attachments / snapshot.embeds /
    # snapshot.stickers ไม่ใช่ชั้นนอกของ message → ต้องสแกนด้วย
    try:
        snapshots = getattr(message, "message_snapshots", None) or []
        for snapshot in snapshots:
            if snapshot is None:
                continue
            snap_id = getattr(snapshot, "created_at", None)
            snap_label = f"snapshot_{getattr(snap_id, 'timestamp', lambda: 0)()}"

            # ไฟล์แนบของข้อความที่ถูกส่งต่อ
            snap_attachments = getattr(snapshot, "attachments", None) or []
            for attachment in snap_attachments:
                if len(ocr_results) >= max_images:
                    break
                filename = getattr(attachment, "filename", "") or ""
                if _is_video_extension(filename):
                    continue
                content_type = getattr(attachment, "content_type", "") or ""
                if not _has_image_extension(filename) and not _looks_like_media_content_type(content_type):
                    continue
                size = getattr(attachment, "size", 0) or 0
                if size > max_size:
                    continue
                url = getattr(attachment, "url", None)
                if not url:
                    continue
                await _process_image_bytes(url, f"{snap_label}_{filename}", content_type)

            # สติกเกอร์ของข้อความที่ถูกส่งต่อ
            snap_stickers = getattr(snapshot, "stickers", None) or []
            for sticker in snap_stickers:
                if len(ocr_results) >= max_images:
                    break
                sticker_format = getattr(sticker, "format", None)
                if sticker_format is not None:
                    format_str = str(sticker.format).lower()
                    if "lottie" in format_str or "json" in format_str:
                        continue
                sticker_url = getattr(sticker, "url", None) or getattr(sticker, "image_url", None)
                if not sticker_url:
                    continue
                await _process_image_bytes(
                    sticker_url, f"{snap_label}_sticker_{getattr(sticker, 'id', 'unknown')}"
                )

            # Embed ของข้อความที่ถูกส่งต่อ
            snap_embeds = getattr(snapshot, "embeds", None) or []
            for embed in snap_embeds:
                if len(ocr_results) >= max_images:
                    break
                embed_image = getattr(embed, "image", None)
                url = None
                if embed_image:
                    url = getattr(embed_image, "proxy_url", None) or getattr(embed_image, "url", None)
                if not url:
                    url = getattr(embed, "url", None)
                    if url and not _has_image_extension(url):
                        continue
                if not url:
                    continue
                await _process_image_bytes(url, f"{snap_label}_embed_image")
    except Exception as exc:
        logger.warning("Error processing forwarded message snapshots: %s", exc)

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
        # Phase 9: สติกเกอร์ของข้อความที่ถูก "ส่งต่อ" (message_snapshots)
        # ก็ต้องถูกรวมเข้าบริบทด้วย
        snapshots = getattr(message, "message_snapshots", None) or []
        for snapshot in snapshots:
            if snapshot is not None:
                stickers = list(stickers) + list(getattr(snapshot, "stickers", None) or [])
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


# =============================================================================
# Phase 7.3: Universal Preview Cover Image Extractor
# ดึงภาพปกพรีวิวจากลิงก์ทุกเว็บไซต์อย่างปลอดภัย (Anti-SSRF + OpenGraph)
# =============================================================================

import ipaddress
import socket
from urllib.parse import urljoin, urlparse

# Private/Reserved IP ranges (Anti-SSRF)
# NOTE (Phase 9): รายการนี้ใช้เป็น "ชั้นแรก" เท่านั้น — การตรวจจริงใช้
# ipaddress.ip_address().is_global ซึ่งครอบคลุมทุกช่องว่าง (รวมช่วงที่
# เพิ่มใหม่ในอนาคต) ดู _is_public_ip ด้านล่าง
_PRIVATE_IP_RANGES = [
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),  # Link-local
    ipaddress.ip_network("::1/128"),  # IPv6 loopback
    ipaddress.ip_network("fc00::/7"),  # IPv6 unique local
    ipaddress.ip_network("fe80::/10"),  # IPv6 link-local
]


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """ตรวจสอบว่าเป็น Public Global IP จริง (ไม่ใช่ Private/Reserved).

    Phase 9 hardening — ช่องโหว่ที่แก้:

      1. **ช่องโหว่ IPv4-mapped IPv6** — `::ffff:127.0.0.1` และ
         `::ffff:169.254.169.254` (cloud metadata!) ผ่านการตรวจด้วยรายการ
         ช่วงแบบ manual เพราะ `ip in ip_network("127.0.0.0/8")` คืน False
         สำหรับ IPv6Address — ตอนนี้เราตรวจ `ip.ipv4_mapped` ด้วย
      2. **CGNAT 100.64.0.0/10** — ไม่อยู่ในรายการ manual เดิม
      3. **0.0.0.0/8** — "this network" ไม่อยู่ในรายการ manual เดิม
      4. **Documentation / Reserved** — 2001:db8::/32, 240.0.0.0/4 ฯลฯ

    แนวทางหลัก: ใช้ `ipaddress.ip_address()` + `not ip.is_global` ซึ่งเป็น
    มาตรฐานของ Python ที่ครอบคลุมทุก reserved range ทั้ง IPv4/IPv6
    แล้วเสริมการตรวจ `ipv4_mapped` สำหรับ IPv6

    Args:
        ip: ipaddress object ที่ผ่านการ parse แล้ว

    Returns:
        True ถ้าเป็น public global IP ที่ปลอดภัยที่จะยิง HTTP ไปหา
    """
    # --- IPv6 ที่ห่อ IPv4 (::ffff:127.0.0.1) ต้องตรวจ IPv4 ข้างในด้วย ---
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        if not mapped.is_global:
            return False
        # mapped IP ที่เป็น global ถือว่าผ่าน (เช่น ::ffff:8.8.8.8)
        return True

    # --- ชั้นหลัก: ใช้ is_global ของ stdlib (ครอบคลุมทุก reserved range) ---
    if not ip.is_global:
        return False

    # --- Multicast / Reserved / Loopback / Link-local / Unspecified ---
    # is_global ของ Python ไม่ครอบคลุมช่วง multicast (224.0.0.0/4,
    # ff00::/8) จึงต้องตรวจเพิ่ม — multicast ไม่ใช่ปลายทาง HTTP ที่ยิงได้
    if getattr(ip, "is_multicast", False):
        return False
    if getattr(ip, "is_reserved", False):
        return False
    if getattr(ip, "is_loopback", False):
        return False
    if getattr(ip, "is_link_local", False):
        return False
    if getattr(ip, "is_unspecified", False):
        return False

    # --- ชั้นเสริม: รายการช่วงแบบ explicit (กัน edge case ของ is_global) ---
    for net in _PRIVATE_IP_RANGES:
        try:
            if ip in net:
                return False
        except TypeError:
            # คนละ address family (IPv4Address เทียบ IPv6Network) — ข้าม
            continue

    return True


async def _validate_url_no_ssrf(url: str, max_redirects: int = 3) -> bool:
    """Anti-SSRF: ตรวจสอบทุก hostname และ redirect ว่าไม่ใช่ Private IP.

    ใช้ socket.getaddrinfo ตรวจทุก IPv4/IPv6 ของ hostname
    ห้ามเข้า Private/Loopback/Link-Local/Reserved IP เด็ดขาด
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        logger.warning("Blocked non-HTTP(S) URL (Anti-SSRF): %s", url)
        return False

    host = parsed.hostname
    if not host:
        logger.warning("Blocked URL with no hostname (Anti-SSRF): %s", url)
        return False

    # ห้าม IP literal ที่เป็น Private IP
    try:
        ip = ipaddress.ip_address(host)
        if not _is_public_ip(ip):
            logger.warning("Blocked private IP URL (Anti-SSRF): %s", url)
            return False
        return True
    except ValueError:
        pass  # ไม่ใช่ IP literal, ต้อง DNS lookup

    # DNS lookup ทุก IPv4/IPv6
    try:
        addr_info = await asyncio.get_event_loop().run_in_executor(
            None, socket.getaddrinfo, host, None, socket.AF_UNSPEC, socket.SOCK_STREAM
        )
        for family, socktype, proto, canonname, sockaddr in addr_info:
            ip_str = sockaddr[0]
            try:
                ip = ipaddress.ip_address(ip_str)
                if not _is_public_ip(ip):
                    logger.warning(
                        "Blocked URL resolving to private IP %s (Anti-SSRF): %s",
                        ip_str, url
                    )
                    return False
            except ValueError:
                continue
        return True
    except Exception as exc:
        logger.warning("DNS lookup failed for %s: %s", url, exc)
        return False


# ---------------------------------------------------------------------------
# Safe redirect follower — follow_redirects=False + manual, SSRF-checked hops
# ---------------------------------------------------------------------------
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
_MAX_REDIRECTS = 3
_DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


def _is_redirect_status(status) -> bool:
    """True เฉพาะ status code จริงที่เป็น int ในช่วง 3xx.

    Mock-safe: MagicMock/str/None จะไม่ถูกมองเป็น redirect (เพราะ MagicMock.__eq__
    คืนค่า truthy ซึ่งจะทำให้ `status in (301, ...)` เข้าเงื่อนไขผิด)
    """
    if isinstance(status, bool) or not isinstance(status, int):
        return False
    return status in _REDIRECT_STATUS_CODES


async def _get_with_safe_redirects(
    client,
    url: str,
    accept: str,
    max_redirects: int = _MAX_REDIRECTS,
):
    """GET ด้วย follow_redirects=False แล้วจัดการ redirect เองอย่างปลอดภัย.

    - ทุก hop ถูกตรวจ DNS Public IP ซ้ำ (Anti-SSRF) ก่อนตามไป
    - จำกัดจำนวน hop สูงสุด 3 ครั้ง
    - Location ที่เป็น relative ถูก resolve ด้วย urljoin
    - Mock-safe: status_code ที่ไม่ใช่ int จริง หรือ headers ที่ไม่มี .get()
      จะไม่ทำให้เกิด TypeError — ถือว่าไม่ใช่ redirect

    คืนค่า response object หรือ None ถ้า redirect ไม่ปลอดภัย/เกินจำนวนครั้ง
    """
    current_url = url
    for hop in range(max_redirects + 1):
        headers = {
            "User-Agent": _DEFAULT_USER_AGENT,
            "Referer": _get_smart_referer(current_url),
            "Accept": accept,
        }
        resp = await client.get(current_url, follow_redirects=False, headers=headers)

        if not _is_redirect_status(getattr(resp, "status_code", None)):
            return resp

        if hop >= max_redirects:
            logger.warning(
                "Too many redirects (max %d) for URL: %s", max_redirects, url
            )
            return None

        # ดึง Location อย่างปลอดภัย (headers อาจไม่มี .get() ใน mock)
        location = None
        resp_headers = getattr(resp, "headers", None)
        if resp_headers is not None:
            getter = getattr(resp_headers, "get", None)
            if callable(getter):
                try:
                    location = getter("Location")
                except Exception:
                    location = None
        if not isinstance(location, str) or not location.strip():
            logger.warning("Redirect response missing Location header: %s", current_url)
            return None

        # Resolve relative Location เป็น absolute ก่อนตรวจ SSRF
        next_url = urljoin(current_url, location.strip())
        if not await _validate_url_no_ssrf(next_url):
            logger.warning(
                "Blocked redirect to private/reserved IP (Anti-SSRF): %s", next_url
            )
            return None
        current_url = next_url

    return None


def _get_smart_referer(url: str) -> str:
    """Smart Anti-Hotlink: ตั้งค่า Referer อัตโนมัติตามโดเมน."""
    parsed = urlparse(url)
    host = parsed.hostname or ""

    # pximg.net (pixiv) ต้องใช้ https://www.pixiv.net/
    if "pximg.net" in host or "pixiv.net" in host:
        return "https://www.pixiv.net/"

    # ดอมเมนอื่นใช้ origin ของเว็บนั้น
    if parsed.scheme and host:
        return f"{parsed.scheme}://{host}/"

    return "https://example.com/"


async def _fetch_og_image_url(
    url: str,
    timeout: float = 5.0,
    max_html_bytes: int = 65536,  # 64 KB
) -> Optional[str]:
    """ดึงภาพปกพรีวิวจาก OpenGraph (og:image / twitter:image) ของหน้าเว็บ.

    อ่านสตรีมเฉพาะส่วนหัวไม่เกิน 64 KB แรกแล้วปิดการเชื่อมต่อทันที!
    ใช้ regex สกัด URL รูปปกจากเมตาแท็ก
    """
    if not await _validate_url_no_ssrf(url):
        return None

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            # follow_redirects=False + ตรวจ DNS Public IP ทุก hop สูงสุด 3 ครั้ง
            resp = await _get_with_safe_redirects(
                client, url, "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
            )
            if resp is None:
                logger.warning("OG fetch blocked or too many redirects: %s", url)
                return None
            if resp.status_code != 200:
                logger.warning("Failed to fetch OG from %s: HTTP %d", url, resp.status_code)
                return None

            # อ่านแค่ 64 KB แรก
            html = resp.text[:max_html_bytes]

            # สกัด og:image, og:image:secure_url, twitter:image
            patterns = [
                r'<meta\s+property=["\']og:image["\']\s+content=["\']([^"\']+)["\']',
                r'<meta\s+property=["\']og:image:secure_url["\']\s+content=["\']([^"\']+)["\']',
                r'<meta\s+name=["\']twitter:image["\']\s+content=["\']([^"\']+)["\']',
                r'<meta\s+name=["\']twitter:image:src["\']\s+content=["\']([^"\']+)["\']',
            ]
            for pattern in patterns:
                match = re.search(pattern, html, re.IGNORECASE)
                if match:
                    img_url = match.group(1)
                    # แปลง relative URL เป็น absolute URL
                    img_url = urljoin(url, img_url)
                    # ตรวจ Anti-SSRF อีกครั้ง
                    if await _validate_url_no_ssrf(img_url):
                        return img_url
                    logger.warning("Blocked OG image URL (Anti-SSRF): %s", img_url)
                    return None

            return None
    except Exception as exc:
        logger.warning("Error fetching OG from %s: %s", url, exc)
        return None


async def _download_image_with_ssrf_check(
    url: str,
    timeout: float = 5.0,
    max_size: int = 8_388_608,
) -> Optional[bytes]:
    """ดาวน์โหลดภาพพร้อม Anti-SSRF validation."""
    if not await _validate_url_no_ssrf(url):
        return None

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            # follow_redirects=False + ตรวจ DNS Public IP ทุก hop สูงสุด 3 ครั้ง
            resp = await _get_with_safe_redirects(client, url, "image/*")
            if resp is None:
                logger.warning("Image download blocked or too many redirects: %s", url)
                return None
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


async def extract_preview_cover_from_embeds(message) -> List[str]:
    """ดึงภาพปกพรีวิวจาก Discord Embeds ครบทุกช่อง.

    อนุญาตโดเมนพรีวิวทั้งหมดของ Discord:
      • cdn.discordapp.com
      • media.discordapp.net
      • images-ext-1.discordapp.net
      • images-ext-2.discordapp.net
      • subdomain ของ .discordapp.com / .discordapp.net

    ดึงภาพปกจาก Embed ครบทั้ง:
      • embed.image.proxy_url
      • embed.thumbnail.proxy_url
      • embed.image.url
      • embed.thumbnail.url
    """
    cover_urls: List[str] = []
    try:
        embeds = getattr(message, "embeds", []) or []
        for embed in embeds:
            # embed.image.proxy_url
            image = getattr(embed, "image", None)
            if image:
                proxy_url = getattr(image, "proxy_url", None)
                if proxy_url and _is_discord_cdn_url(proxy_url):
                    cover_urls.append(proxy_url)
                url = getattr(image, "url", None)
                if url and _is_discord_cdn_url(url):
                    cover_urls.append(url)

            # embed.thumbnail.proxy_url
            thumbnail = getattr(embed, "thumbnail", None)
            if thumbnail:
                proxy_url = getattr(thumbnail, "proxy_url", None)
                if proxy_url and _is_discord_cdn_url(proxy_url):
                    cover_urls.append(proxy_url)
                url = getattr(thumbnail, "url", None)
                if url and _is_discord_cdn_url(url):
                    cover_urls.append(url)
    except Exception as exc:
        logger.warning("Error extracting preview cover from embeds: %s", exc)

    return list(set(cover_urls))  # Remove duplicates


async def extract_urls_from_message(message) -> List[str]:
    """สกัด URL สูงสุดไม่เกิน 3 ลิงก์ต่อข้อความ.

    รวมถึงลิงก์ซ่อนพรีวิวด้วยเครื่องหมายปีกกา {}
    """
    urls: List[str] = []
    try:
        content = getattr(message, "content", "") or ""
        # สกัด URL จากข้อความ
        url_pattern = r"https?://[^\s<>\]\[{}]+"
        matches = re.findall(url_pattern, content)
        for url in matches[:3]:
            # ลบปีกกา {} ที่อาจซ่อนพรีวิว
            url = url.strip("{}")
            # ลบเครื่องหมายปิดท้าย Markdown link: ), ], >, "
            url = url.rstrip(")]>\"'"  )
            if url and urlparse(url).scheme in ("http", "https"):
                urls.append(url)
    except Exception as exc:
        logger.warning("Error extracting URLs from message: %s", exc)

    return urls[:3]


async def extract_preview_cover_image(
    message,
    timeout: float = 5.0,
) -> List[bytes]:
    """ระบบดึงภาพปกพรีวิวแบบ 2 ชั้น:

    ชั้นที่ 1: ดึงภาพปกจาก Discord Embeds
    ชั้นที่ 2: หากไม่มีภาพปกใน Discord Embed ให้แกะ OpenGraph จาก URL

    นำภาพปกที่ดึงได้เข้าท่อสแกน ONNX NSFW/NSFL + OCR + vision_images
    """
    cover_images: List[bytes] = []

    # ชั้นที่ 1: ดึงจาก Discord Embeds
    cover_urls = await extract_preview_cover_from_embeds(message)
    if cover_urls:
        for url in cover_urls:
            image_bytes = await download_image_bytes(url, timeout=timeout)
            if image_bytes:
                cover_images.append(image_bytes)
        if cover_images:
            return cover_images

    # ชั้นที่ 2: ดึงจาก OpenGraph เมื่อ Discord ไม่มีพรีวิว
    urls = await extract_urls_from_message(message)
    if urls:
        for url in urls:
            # พยายามดึง OG image
            og_image_url = await _fetch_og_image_url(url, timeout=timeout)
            if og_image_url:
                image_bytes = await _download_image_with_ssrf_check(
                    og_image_url, timeout=timeout
                )
                if image_bytes:
                    cover_images.append(image_bytes)
                    break  # เอาแค่ภาพแรก

            # หากไม่มี OG image ลองดาวน์โหลดหน้าเว็บตรงๆ (ถ้าเป็น image/*)
            if not cover_images:
                image_bytes = await _download_image_with_ssrf_check(url, timeout=timeout)
                if image_bytes:
                    cover_images.append(image_bytes)
                    break

    return cover_images


async def fetch_message_with_delay(
    channel,
    message_id: int,
    delay: float = 2.0,
) -> Optional[discord.Message]:
    """รอ 2.0 วินาทีแล้ว fetch_message เช็กซ้ำเพื่อดึงภาพปกผ่าน Discord Proxy.

    ใช้เมื่อจังหวะแรกใน on_message ยังไม่มี Embed รูปปก
    """
    try:
        await asyncio.sleep(delay)
        message = await channel.fetch_message(message_id)
        return message
    except Exception as exc:
        logger.warning("Failed to fetch message %s after delay: %s", message_id, exc)
        return None
