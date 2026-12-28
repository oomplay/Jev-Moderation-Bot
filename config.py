"""Configuration loader for the Discord Moderation Bot.

Loads environment variables from .env via python-dotenv.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
from dotenv import load_dotenv

# Load .env if present
env_path = Path(".env")
if env_path.exists():
    load_dotenv(dotenv_path=env_path)

DISCORD_TOKEN: str = os.environ.get("DISCORD_TOKEN", "")
TYPESAFE_API_KEY: str = os.environ.get("TYPESAFE_API_KEY", "")
CUSTOM_API_BASE_URL: str = os.environ.get("CUSTOM_API_BASE_URL", "https://api.openai.com/v1")
CUSTOM_API_KEY: str = os.environ.get("CUSTOM_API_KEY", "") or os.environ.get("TYPESAFE_API_KEY", "")
CUSTOM_API_MODEL: str = os.environ.get("CUSTOM_API_MODEL", "gpt-4o-mini")

# Multi-provider fallback: provider 2 and 3
CUSTOM_API_2_BASE_URL: str = os.environ.get("CUSTOM_API_2_BASE_URL", "")
CUSTOM_API_2_KEY: str = os.environ.get("CUSTOM_API_2_KEY", "")
CUSTOM_API_2_MODEL: str = os.environ.get("CUSTOM_API_2_MODEL", "")

CUSTOM_API_3_BASE_URL: str = os.environ.get("CUSTOM_API_3_BASE_URL", "")
CUSTOM_API_3_KEY: str = os.environ.get("CUSTOM_API_3_KEY", "")
CUSTOM_API_3_MODEL: str = os.environ.get("CUSTOM_API_3_MODEL", "")

# Global timeout for all provider requests in seconds (default: 15.0 — read timeout)
CUSTOM_API_TIMEOUT: float = float(os.environ.get("CUSTOM_API_TIMEOUT", "15.0"))
# Connect timeout in seconds — fail fast if AI server not reachable (no API charge)
CUSTOM_API_CONNECT_TIMEOUT: float = float(os.environ.get("CUSTOM_API_CONNECT_TIMEOUT", "3.0"))
# Hard wall-clock deadline per provider request (seconds).
# OpenRouter often replies HTTP 200 and then trickles whitespace keep-alive
# while it waits in the queue / builds <think>. httpx's per-chunk read timeout
# never fires in that case, so the socket can hang far beyond
# CUSTOM_API_TIMEOUT (observed: 84s). This deadline cuts the socket no matter
# how much data is still trickling in.
CUSTOM_API_HARD_TIMEOUT: float = float(os.environ.get("CUSTOM_API_HARD_TIMEOUT", "22.0"))
# Grace added on top of the per-provider timeout when deriving the hard deadline
CUSTOM_API_HARD_TIMEOUT_GRACE: float = float(
    os.environ.get("CUSTOM_API_HARD_TIMEOUT_GRACE", "5.0")
)
# Max number of providers to try per single message (prevent API cost explosion)
CUSTOM_API_MAX_ATTEMPTS: int = int(os.environ.get("CUSTOM_API_MAX_ATTEMPTS", "2"))

# Max tokens for AI responses (Reasoning/Thinking models need enough budget
# to complete their internal thinking before emitting JSON; too low causes
# finish_reason="length" and empty/truncated content → silent POLITE 0.00)
CUSTOM_API_MAX_TOKENS: int = int(os.environ.get("CUSTOM_API_MAX_TOKENS", "4096"))

# Profiler switch — when False, profiler.py will NOT call AI (saves API cost)
ENABLE_PROFILER: bool = os.environ.get("ENABLE_PROFILER", "false").lower() == "true"

# Image moderation settings
ENABLE_IMAGE_MODERATION: bool = os.environ.get("ENABLE_IMAGE_MODERATION", "true").lower() == "true"
MAX_IMAGES_PER_MESSAGE: int = int(os.environ.get("MAX_IMAGES_PER_MESSAGE", "2"))
MAX_IMAGE_FILE_SIZE: int = int(os.environ.get("MAX_IMAGE_FILE_SIZE", "8388608"))  # 8 MB
IMAGE_MAX_DIMENSION: int = int(os.environ.get("IMAGE_MAX_DIMENSION", "768"))
IMAGE_JPEG_QUALITY: int = int(os.environ.get("IMAGE_JPEG_QUALITY", "85"))

# Dedicated timeout for image/Vision API calls (seconds)
CUSTOM_API_VISION_TIMEOUT: float = float(os.environ.get("CUSTOM_API_VISION_TIMEOUT", "20.0"))

# OCR production hardening settings
OCR_MAX_DIMENSION: int = int(os.environ.get("OCR_MAX_DIMENSION", "1280"))
OCR_MAX_CONCURRENCY: int = int(os.environ.get("OCR_MAX_CONCURRENCY", "2"))
OCR_WORKERS: int = int(os.environ.get("OCR_WORKERS", "1"))  # LineEngine workers (spawn processes) — 1 to save ~90 MB RAM
OCR_QUEUE_TIMEOUT: float = float(os.environ.get("OCR_QUEUE_TIMEOUT", "5.0"))
OCR_USER_RATE_LIMIT: int = int(os.environ.get("OCR_USER_RATE_LIMIT", "3"))
OCR_USER_RATE_WINDOW: float = float(os.environ.get("OCR_USER_RATE_WINDOW", "30.0"))

# ---------------------------------------------------------------------------
# Video Moderation (Phase 2) — Ultra-low-RAM disk-streaming architecture
# ---------------------------------------------------------------------------
# เปิด/ปิดการตรวจสอบวิดีโอแนบ (default: true)
VIDEO_MODERATION_ENABLED: bool = os.environ.get("VIDEO_MODERATION_ENABLED", "true").lower() == "true"
# ขนาดไฟล์วิดีโอสูงสุดที่อนุญาต (MB) — เกินกว่านี้ตัดทิ้งทันที
MAX_VIDEO_SIZE_MB: int = int(os.environ.get("MAX_VIDEO_SIZE_MB", "12"))
# จำนวนเฟรมตัวอย่างจากวิดีโอ (เช่น ตำแหน่ง 15%, 50%, 85%)
VIDEO_SAMPLE_FRAMES: int = int(os.environ.get("VIDEO_SAMPLE_FRAMES", "3"))

# เปิด/ปิดการตรวจสอบสติกเกอร์ (default: true)
STICKER_MODERATION_ENABLED: bool = os.environ.get("STICKER_MODERATION_ENABLED", "true").lower() == "true"

# โฟลเดอร์พักไฟล์สื่อชั่วคราวบน Data Disk (ไม่แตะ /tmp ของ Container)
MEDIA_TEMP_DIR: str = os.environ.get("MEDIA_TEMP_DIR", ".media_tmp")

# NSFW / Suggestive Image Detection (Lightweight INT8 ONNX on CPU)
ENABLE_NSFW_DETECTION: bool = os.environ.get("ENABLE_NSFW_DETECTION", "true").lower() == "true"
NSFW_THRESHOLD: float = float(os.environ.get("NSFW_THRESHOLD", "0.60"))
NSFW_SEVERE_THRESHOLD: float = float(os.environ.get("NSFW_SEVERE_THRESHOLD", "0.85"))
NSFW_GRAY_ZONE_LOW: float = float(os.environ.get("NSFW_GRAY_ZONE_LOW", "0.35"))

# NSFL / Gore & Disgusting ภาพสยดสยอง/เลือดสาด/ศพ/แผลเหวอะ (ตรวจจากช่อง NSFL ของ
# โมเดล ONNX เดิม — ไม่โหลดโมเดลใหม่เพิ่มเลย Zero-Extra-RAM)
# NSFL_SUGGESTIVE_THRESHOLD: พบเลือด/บาดแผลอุจาดตา -> บล็อกทันที Tier 2 IMPOLITE
# NSFL_SEVERE_THRESHOLD:     พบภาพสยดสยองรุนแรง/ศพ/ชิ้นส่วน -> บล็อกทันที Tier 1 SEVERE_TOXIC
# กฎเหล็ก: ภาพ NSFL ต้องถูกลบทุกห้อง รวมถึงห้อง 18+ (ข้ามได้เฉพาะ nsfw_score เท่านั้น)
NSFL_SUGGESTIVE_THRESHOLD: float = float(os.environ.get("NSFL_SUGGESTIVE_THRESHOLD", "0.30"))
NSFL_SEVERE_THRESHOLD: float = float(os.environ.get("NSFL_SEVERE_THRESHOLD", "0.50"))

# Thumbnail Vision Check — ตรวจภาพขยะแขยง/ชวนโหวกเหวกไร้ข้อความ (อุจจาระ/อาเจียน/ซากสัตว์/
# หนอนยั้วเยี้ย/ทารุณสัตว์/ชูนิ้วกลาง) ที่โมเดล ONNX มองเป็น SFW ผ่าน API Vision
VISION_GROSS_CHECK_ENABLED: bool = os.environ.get("VISION_GROSS_CHECK_ENABLED", "true").lower() == "true"
# หากว่าง ให้ใช้โมเดลของแต่ละ Provider ตามปกติ; ถ้ากำหนดชื่อโมเดล ใช้โมเดลนั้นสำหรับงานตรวจภาพ
VISION_API_MODEL: str = os.environ.get("VISION_API_MODEL", "")
# ย่อภาพในหน่วยความจำให้ด้านยาวสุดไม่เกินค่านี้ (px) แล้วแปลงเป็น RGB JPEG quality=70
VISION_MAX_IMAGE_DIM: int = int(os.environ.get("VISION_MAX_IMAGE_DIM", "384"))

DATABASE_PATH: str = os.environ.get("DATABASE_PATH", "bot_data.db")
COMMAND_PREFIX: str = os.environ.get("COMMAND_PREFIX", "!")
CONTAINER_FOOTER: str = os.environ.get("CONTAINER_FOOTER", "Built by [@brainstormity](https://x.com/brainstormity)")

# ---------------------------------------------------------------------------
# Local URL Guard — ป้องกันลิงก์อันตรายโดยไม่ต้องเสียค่าเรียก LLM API
# ---------------------------------------------------------------------------
BLOCK_DISCORD_INVITES: bool = os.environ.get("BLOCK_DISCORD_INVITES", "false").lower() == "true"
BLOCKED_DOMAINS: str = os.environ.get("BLOCKED_DOMAINS", "")

# Channel IDs (comma-separated) whose messages are completely skipped from moderation.
# Useful for bot-command channels, music/game bot channels, etc.
IGNORED_CHANNEL_IDS: str = os.environ.get("IGNORED_CHANNEL_IDS", "")

# If True and the channel is marked Age-Restricted (18+) in Discord,
# skip NSFW image detection for that channel (URL guard + text moderation still apply).
ALLOW_NSFW_IN_AGE_RESTRICTED: bool = os.environ.get("ALLOW_NSFW_IN_AGE_RESTRICTED", "true").lower() == "true"

# Channel IDs (comma-separated) where Discord invite links (discord.gg, etc.) are allowed.
# Useful for partner/promotion channels.
INVITE_ALLOWED_CHANNEL_IDS: str = os.environ.get("INVITE_ALLOWED_CHANNEL_IDS", "")

# Auto DB retention cleanup: delete chat history older than this many days.
# Set to 0 to disable automatic cleanup.
DB_MESSAGE_RETENTION_DAYS: int = int(os.environ.get("DB_MESSAGE_RETENTION_DAYS", "30"))

# ---------------------------------------------------------------------------
# Local Anti-Flood & Mention Guard — ป้องกันการปั๊มแชทและแท็กมั่ว (ค่า API = 0)
# ---------------------------------------------------------------------------
# เปิด/ปิดระบบป้องกัน flooding (default: true)
ANTI_FLOOD_ENABLED: bool = os.environ.get("ANTI_FLOOD_ENABLED", "true").lower() == "true"
# สูงสุด N ข้อความภายในหน้าต่างเวลา FLOOD_WINDOW_SECONDS วินาที (เกิน = ถือว่าสแปม)
FLOOD_MAX_MESSAGES: int = int(os.environ.get("FLOOD_MAX_MESSAGES", "6"))
FLOOD_WINDOW_SECONDS: int = int(os.environ.get("FLOOD_WINDOW_SECONDS", "5"))
# สูงสุด N ข้อความที่มีเนื้อหาซ้ำกันติดกันภายใน 15 วินาที (เกิน = ถือว่าปั๊มคำเดิม)
FLOOD_MAX_DUPLICATES: int = int(os.environ.get("FLOOD_MAX_DUPLICATES", "4"))
# สูงสุดจำนวน mentions (user + role) ที่ไม่ซ้ำกันใน 1 ข้อความ (เกิน = mass mention)
MAX_MENTIONS_PER_MESSAGE: int = int(os.environ.get("MAX_MENTIONS_PER_MESSAGE", "6"))
# ระยะเวลาระลอกสแปมที่นับ add_offense เพียง 1 ครั้ง (วินาที) — กันใบเหลืองซ้อนทับ
FLOOD_BURST_COOLDOWN_SECONDS: int = int(os.environ.get("FLOOD_BURST_COOLDOWN_SECONDS", "10"))

# ---------------------------------------------------------------------------
# Offense Decay — ระบบลดแต้มความผิดสะสมอัตโนมัติ
# ---------------------------------------------------------------------------
# จำนวนวันที่หากผู้ใช้ไม่ทำผิดซ้ำ ให้รีเซ็ตแต้มความผิดกลับเป็น 0 (ตั้งเป็น 0 เพื่อปิด)
OFFENSE_DECAY_DAYS: int = int(os.environ.get("OFFENSE_DECAY_DAYS", "14"))

# ---------------------------------------------------------------------------
# Nickname Guard (Phase 4) — ตรวจชื่อเล่นสมาชิกใหม่และชื่อที่เปลี่ยน
# ---------------------------------------------------------------------------
# เปิด/ปิดระบบตรวจสอบชื่อเล่น (default: true)
NICKNAME_GUARD_ENABLED: bool = os.environ.get("NICKNAME_GUARD_ENABLED", "true").lower() == "true"
# ชื่อเล่นทดแทนเมื่อชื่อเดิมผิดกฎและไม่สามารถคืนชื่อเดิมได้
NICKNAME_FALLBACK: str = os.environ.get("NICKNAME_FALLBACK", "สมาชิก")
# ระยะเวลารอระหว่างการตรวจชื่อด้วย LLM ไม่เกิน 1 ครั้งต่อ N วินาทีต่อผู้ใช้ (ประหยัดค่า API)
NICKNAME_CHECK_COOLDOWN: int = int(os.environ.get("NICKNAME_CHECK_COOLDOWN", "60"))

# ---------------------------------------------------------------------------
# Phase 10: Retroactive Scan — ตรวจข้อความย้อนหลังแบบปลอดภัย (2 โหมด)
# โหมด 1: Startup Catch-up ตามเก็บช่วงบอทออฟไลน์ | โหมด 2: /scan-history (แอดมิน)
# ---------------------------------------------------------------------------
# เปิด/ปิดงานตามเก็บอัตโนมัติตอนบอทสตาร์ท (default: true)
STARTUP_CATCHUP_ENABLED: bool = os.environ.get("STARTUP_CATCHUP_ENABLED", "true").lower() == "true"
# ตามเก็บย้อนหลังได้ไม่เกินข้อความที่ส่งภายใน N นาทีที่ผ่านมา (ป้องกันการสแกนทั้งห้องย้อนหลัง)
CATCHUP_MAX_AGE_MINUTES: int = int(os.environ.get("CATCHUP_MAX_AGE_MINUTES", "15"))
# จำกัดจำนวนข้อความสูงสุดที่จะดึงต่อห้องในการตามเก็บแต่ละครั้ง
CATCHUP_MAX_MESSAGES_PER_CHANNEL: int = int(os.environ.get("CATCHUP_MAX_MESSAGES_PER_CHANNEL", "25"))
# หน่วงเวลาต่อข้อความที่ผ่านด่าน AI/D1 (วินาที) เพื่อไม่ชนเพดาน 28 RPM ของ D1
# และ Discord Rate Limit (ข้อความที่ถูก Local Safe Pre-filter ข้ามจะไม่ถูกหน่วง)
RETROACTIVE_PACE_SECONDS: float = float(os.environ.get("RETROACTIVE_PACE_SECONDS", "1.5"))
# กฎเหล็ก: ข้อความย้อนหลังที่อายุเกิน N นาที ห้ามสั่ง Timeout เด็ดขาด (ลบข้อความ + แจ้ง mod-log เท่านั้น)
RETROACTIVE_NO_TIMEOUT_MINUTES: int = int(os.environ.get("RETROACTIVE_NO_TIMEOUT_MINUTES", "10"))

# ---------------------------------------------------------------------------
# Phase 8: System-1 Pre-Gatekeeper (d1-Omni-2B) — ด่านคัดกรองขั้นต้นก่อน AI ตัวใหญ่
# ---------------------------------------------------------------------------
# เปิด/ปิดด่านคัดกรอง System-1 (ด่านนี้วางคั่นหน้าก่อนส่งไปหา AI ตัวใหญ่)
D1_PREFILTER_ENABLED: bool = os.environ.get("D1_PREFILTER_ENABLED", "true").lower() == "true"
# Base URL ของ Space (โดยไม่มี slash ท้าย)
D1_API_BASE_URL: str = os.environ.get(
    "D1_API_BASE_URL", "https://oomplay-rest-api-d1-omni-2b.hf.space"
).rstrip("/")
# Path จริงที่ยืนยันจาก /v1/openapi.json ของ Space: POST /v1/decide
D1_API_ENDPOINT: str = os.environ.get("D1_API_ENDPOINT", "/v1/decide")
# Bearer token (Space เปิด public — เว้นว่างได้ แต่ใส่ได้ถ้าปิด auth ในอนาคต)
D1_API_KEY: str = os.environ.get("D1_API_KEY", "")
# Timeout ต่อ request (วินาที) — ด่านคัดกรองต้องเร็ว ไม่งั้นผู้ใช้รอนานเกินไป
D1_API_TIMEOUT: float = float(os.environ.get("D1_API_TIMEOUT", "4.0"))

# --- โซนปลอดภัยชัดเจน (POLITE) → ปล่อยผ่านทันที ไม่เรียก AI ตัวใหญ่ ---
# จูนจากผลข้อมูลจริง: ประโยคสุภาพภาษาไทยทั่วไปได้ choice=POLITE,
# noul=0.38, confidence=0.83 → ต้องผ่านเป็น SAFE จริง
D1_SAFE_NOUL_MAX: float = float(os.environ.get("D1_SAFE_NOUL_MAX", "0.42"))
D1_SAFE_CONFIDENCE_MIN: float = float(os.environ.get("D1_SAFE_CONFIDENCE_MIN", "0.75"))

# --- โซนผิดกฎชัดเจน → ลงโทษ + ลบข้อความทันที ไม่เรียก AI ตัวใหญ่ ---
# โมเดลแบ่งความน่าจะระหว่าง IMPOLITE กับ SEVERE_TOXIC อย่างละครึ่ง ทำให้
# confidence เดี่ยวเหลือ ~0.48-0.57 แม้ผลรวมความผิดจะสูงมาก → ต้องใช้
# toxic_prob = P(IMPOLITE) + P(SEVERE_TOXIC) เป็นเกณฑ์สำรอง
D1_AUTO_PUNISH_NOUL_MIN: float = float(os.environ.get("D1_AUTO_PUNISH_NOUL_MIN", "0.90"))
D1_AUTO_PUNISH_CONFIDENCE_MIN: float = float(os.environ.get("D1_AUTO_PUNISH_CONFIDENCE_MIN", "0.80"))
D1_AUTO_PUNISH_TOXIC_PROB_MIN: float = float(
    os.environ.get("D1_AUTO_PUNISH_TOXIC_PROB_MIN", "0.88")
)

# --- Emergency Fallback: เมื่อ AI ตัวใหญ่ล่มครบทุกค่าย ใช้ผลของ d1 ตัดสินแทน ---
# (แทนที่จะปล่อยข้อความหยาบหลุดรอดฟรี ๆ)
D1_EMERGENCY_FALLBACK_NOUL_MIN: float = float(
    os.environ.get("D1_EMERGENCY_FALLBACK_NOUL_MIN", "0.75")
)

# Circuit breaker: เมื่อ Space หลับ/timeout/5xx ให้พักการยิงก่อน แล้วส่งต่อ AI ตัวใหญ่ทันที
D1_CIRCUIT_BREAKER_SECONDS: float = float(os.environ.get("D1_CIRCUIT_BREAKER_SECONDS", "60.0"))
# จำนวนครั้งขัดข้องติดต่อกันก่อนจะเปิด circuit breaker
D1_CIRCUIT_BREAKER_THRESHOLD: int = int(os.environ.get("D1_CIRCUIT_BREAKER_THRESHOLD", "2"))
# ขนาดไฟล์ภาพสูงสุด (bytes) ที่ยอมให้ส่งแบบ multipart ไปยัง d1-Omni-2B
D1_MAX_UPLOAD_BYTES: int = int(os.environ.get("D1_MAX_UPLOAD_BYTES", str(15 * 1024 * 1024)))

# --- Phase 8.2: Local Concurrency + RPM Guard (กัน HTTP 429 จาก Space) ---
# Space ของ d1-Omni-2B จำกัด: max 2 concurrent requests และ 30 req/min/IP
# ค่าต่อไปนี้คือ "เพดานฝั่งบอท" ที่เข้มกว่าเพดานปลายทางเสมอ
# จำนวนคำขอที่ยิงเข้า D1 ได้พร้อมกันสูงสุด (asyncio.Semaphore)
D1_MAX_CONCURRENCY: int = int(os.environ.get("D1_MAX_CONCURRENCY", "2"))
# เวลารอเข้าคิว Semaphore สูงสุดเป็นวินาที ก่อนสลับส่งต่อให้ Big LLM
D1_QUEUE_TIMEOUT: float = float(os.environ.get("D1_QUEUE_TIMEOUT", "1.5"))
# จำกัดจำนวนยิงสูงสุดต่อ 60 วินาทีในฝั่งบอท (เผื่อระยะปลอดภัยจากเพดาน 30 req/min)
D1_MAX_RPM: int = int(os.environ.get("D1_MAX_RPM", "28"))

# --- Phase 9: Red-Team Adversarial Hardening ---
# เพดานจำนวนพิกเซลสูงสุดของรูปภาพ (กัน Pixel Bomb / Decompression Bomb)
# รูปภาพที่ใหญ่กว่านี้จะถูกปฏิเสธก่อนถึงขั้น .convert() (ไม่กิน RAM พุ่งจน OOM)
MAX_IMAGE_PIXELS: int = int(os.environ.get("MAX_IMAGE_PIXELS", str(25_000_000)))
# จำนวนชั้นของ combining marks ที่อนุญาต (กัน Zalgo — ตัวอักษรซ้อนกันหลายชั้น)
MAX_COMBINING_MARKS: int = int(os.environ.get("MAX_COMBINING_MARKS", "3"))
# ความยาวสูงสุดของข้อความผู้ใช้ที่ยังอนุญาตให้ d1 ตัดสิน SAFE ได้เอง (วินาที/ตัวอักษร)
# ยาวเกินนี้ → บังคับ defer ให้ Big LLM ตรวจทาน (กัน Dilution + Prompt Injection)
D1_MAX_SAFE_INPUT_CHARS: int = int(os.environ.get("D1_MAX_SAFE_INPUT_CHARS", "500"))

# ---------------------------------------------------------------------------
# Appeal System — ระบบยื่นอุทธรณ์โทษผ่าน DM
# ---------------------------------------------------------------------------
# เปิด/ปิดระบบยื่นอุทธรณ์ (default: true)
APPEAL_ENABLED: bool = os.environ.get("APPEAL_ENABLED", "true").lower() == "true"
# ระยะเวลารอระหว่างการยื่นอุทธรณ์ของผู้ใช้คนเดียวกัน (วินาที)
APPEAL_COOLDOWN_SECONDS: int = int(os.environ.get("APPEAL_COOLDOWN_SECONDS", "300"))


@dataclass
class ProviderConfig:
    """Configuration for a single OpenAI-compatible API provider."""

    name: str
    base_url: str
    api_key: str
    model: str
    timeout: float


def get_providers() -> List[ProviderConfig]:
    """Collect all configured providers that have both BASE_URL and MODEL set.

    Returns providers in priority order: primary, provider 2, provider 3.
    Only providers with non-empty base_url and model are included.
    """
    providers: List[ProviderConfig] = []

    # Primary provider
    if CUSTOM_API_BASE_URL and CUSTOM_API_MODEL:
        providers.append(
            ProviderConfig(
                name="primary",
                base_url=CUSTOM_API_BASE_URL.rstrip("/"),
                api_key=CUSTOM_API_KEY,
                model=CUSTOM_API_MODEL,
                timeout=CUSTOM_API_TIMEOUT,
            )
        )

    # Provider 2 (fallback)
    if CUSTOM_API_2_BASE_URL and CUSTOM_API_2_MODEL:
        providers.append(
            ProviderConfig(
                name="provider_2",
                base_url=CUSTOM_API_2_BASE_URL.rstrip("/"),
                api_key=CUSTOM_API_2_KEY,
                model=CUSTOM_API_2_MODEL,
                timeout=CUSTOM_API_TIMEOUT,
            )
        )

    # Provider 3 (fallback)
    if CUSTOM_API_3_BASE_URL and CUSTOM_API_3_MODEL:
        providers.append(
            ProviderConfig(
                name="provider_3",
                base_url=CUSTOM_API_3_BASE_URL.rstrip("/"),
                api_key=CUSTOM_API_3_KEY,
                model=CUSTOM_API_3_MODEL,
                timeout=CUSTOM_API_TIMEOUT,
            )
        )

    return providers
