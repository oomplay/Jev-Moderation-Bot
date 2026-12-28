"""Main entry point for the Discord Moderation Bot with TypeSafe AI (Jev System One).

Configures Discord bot intents, registers slash commands, and connects the
real-time on_message moderation pipeline.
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
import aiosqlite
import csv
import datetime
import hashlib
import io
import json
import logging
import os
import resource
import sys
import time
import typing
from collections import OrderedDict
from typing import Literal, Optional
from database import db_instance

import discord
from discord import app_commands
from discord.ext import commands

import config
from config import (
    ENABLE_PROFILER,
    get_providers,
    NICKNAME_CHECK_COOLDOWN,
    NICKNAME_FALLBACK,
    NICKNAME_GUARD_ENABLED,
)
from database import db_instance
from moderator import (
    MessageModerator,
    load_db_blocked_domains,
    load_db_ignored_channels,
    reload_db_channel_config,
    _IGNORED_CHANNEL_SET,
    _DB_IGNORED_CHANNELS,
)
from profiler import evaluate_user_profile
from profile_views import ChannelSelectFallbackView, ProfileReportView, scrape_channel_history
from typesafe import AsyncTypeSafe, ProviderConfig
from container import create_container, create_container_view
import media_utils

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("bot")

class JevModerationBot(commands.Bot):
    """Custom Bot class using setup_hook for safe, one-time startup initialization."""

    def __init__(self) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        intents.members = True
        super().__init__(
            command_prefix=config.COMMAND_PREFIX,
            intents=intents,
        )

        # Phase 10: Startup Catch-up state — กันรันงานตามเก็บซ้ำเมื่อ Gateway reconnect
        self._catchup_started: bool = False
        self._catchup_task: Optional[asyncio.Task] = None

    async def setup_hook(self) -> None:
        """One-time startup hook called before the bot connects to the Discord gateway."""
        # Initialize database schemas once
        await db_instance.init_db()
        logger.info("Connected to database successfully.")

        # Refresh channel ignore / invite-allowed config from .env
        from moderator import _load_channel_config, _IGNORED_CHANNEL_SET, _INVITE_ALLOWED_CHANNEL_SET
        _load_channel_config()

        # Initialize media temp directory (Phase 2 — disk-streaming video/sticker)
        from media_utils import _init_media_temp_dir
        await _init_media_temp_dir()
        logger.info("Media temp directory initialized: .media_tmp/")

        # Register Persistent DynamicItem components for Appeal System (RAM = 0 KB)
        from views import (
            AppealSubmitButton,
            AppealApproveButton,
            AppealRejectButton,
        )
        self.add_dynamic_items(AppealSubmitButton, AppealApproveButton, AppealRejectButton)
        logger.info("Appeal System DynamicItem components registered (RAM = 0 KB).")
        logger.info(
            "Channel config loaded: %d ignored channels, %d invite-allowed channels",
            len(_IGNORED_CHANNEL_SET),
            len(_INVITE_ALLOWED_CHANNEL_SET),
        )

        # Start background DB retention cleanup task
        global _db_cleanup_task
        _db_cleanup_task = asyncio.create_task(_db_cleanup_loop())
        logger.info("Background DB retention cleanup task started (every 24 hours).")

        # Preload OpenThai 2.2 LineEngine OCR engine if image moderation is enabled
        if config.ENABLE_IMAGE_MODERATION:
            try:
                await media_utils._get_ocr_engine()
                logger.info("[INFO] OpenThai 2.2 LineEngine preloaded and ready!")
            except Exception as exc:
                logger.exception("Failed to preload OpenThai 2.2 LineEngine: %s", exc)

        # Preload NSFW INT8 ONNX session if NSFW detection is enabled
        if config.ENABLE_NSFW_DETECTION:
            try:
                await media_utils._get_nsfw_session()
                logger.info("[INFO] NSFW INT8 ONNX session preloaded and ready!")
            except Exception as exc:
                logger.exception("Failed to preload NSFW INT8 ONNX session: %s", exc)

    async def on_ready(self) -> None:
        """Fires on initial ready and reconnects without re-running heavy startup logic."""
        logger.info("Bot is ready as %s (ID: %s)", self.user, self.user.id if self.user else "N/A")
        # Phase 10: Startup Catch-up — รันงานตามเก็บข้อความช่วงออฟไลน์ "ครั้งเดียว" เท่านั้น
        self._start_catchup_once()

    # -----------------------------------------------------------------------
    # Phase 10 โหมดที่ 1: Startup Catch-up — ตามเก็บข้อความช่วงบอทออฟไลน์
    # -----------------------------------------------------------------------
    def _start_catchup_once(self) -> bool:
        """เริ่มงาน Startup Catch-up ครั้งเดียวต่อ process (กัน on_ready เด้งซ้ำตอน reconnect).

        Returns:
            True หากได้เริ่มงานในครั้งนี้, False หากข้าม (เคยรันแล้ว หรือปิดใช้งาน)
        """
        if self._catchup_started:
            logger.debug("Startup Catch-up already started — ignoring repeated on_ready.")
            return False
        self._catchup_started = True
        if not config.STARTUP_CATCHUP_ENABLED:
            logger.info("Startup Catch-up disabled via STARTUP_CATCHUP_ENABLED=false — skipping.")
            return False
        # รันงานตามเก็บใน background task — ไม่บล็อก on_ready
        self._catchup_task = asyncio.create_task(self._run_startup_catchup())
        logger.info("Startup Catch-up task scheduled in background (non-blocking).")
        return True

    async def _run_startup_catchup(self) -> None:
        """ตามเก็บข้อความของทุกห้องที่มี watermark บันทึกไว้ (ข้อความช่วงบอทออฟไลน์)."""
        try:
            await self.wait_until_ready()
            watermarks = await db_instance.get_all_channel_watermarks()
            if not watermarks:
                logger.info("Startup Catch-up: no channel watermarks recorded — nothing to scan.")
                return
            logger.info("Startup Catch-up: found %d channel(s) with watermarks.", len(watermarks))
            total_checked = 0
            total_flagged = 0
            total_deleted = 0
            for wm in watermarks:
                guild = self.get_guild(wm["guild_id"])
                if guild is None:
                    continue
                channel = guild.get_channel(wm["channel_id"])
                try:
                    settings_wm = await db_instance.get_guild_settings(wm["guild_id"])
                except Exception as exc:
                    logger.warning(
                        "Startup Catch-up: failed to load settings for guild %s: %s",
                        wm["guild_id"],
                        exc,
                    )
                    continue
                if not _is_catchup_eligible_channel(channel, settings_wm.mod_log_channel_id):
                    continue
                summary = await self._catchup_scan_channel(channel, wm["last_message_id"])
                total_checked += summary["checked"]
                total_flagged += summary["flagged"]
                total_deleted += summary["deleted"]
            logger.info(
                "Startup Catch-up complete: checked=%d flagged=%d deleted=%d",
                total_checked,
                total_flagged,
                total_deleted,
            )
        except asyncio.CancelledError:
            logger.info("Startup Catch-up task cancelled.")
            raise
        except Exception as exc:
            logger.exception("Startup Catch-up failed unexpectedly: %s", exc)

    async def _catchup_scan_channel(self, channel: discord.TextChannel, last_message_id: int) -> dict:
        """ตามเก็บข้อความของห้องเดียวหลัง watermark (เก่าสุดก่อน) — จำกัดจำนวนและอายุข้อความ.

        ตรวจด้วย retroactive=True, dry_run=False (ลบจริง + แจ้ง mod-log เท่านั้น)
        พร้อมหน่วงเวลา RETROACTIVE_PACE_SECONDS เฉพาะข้อความที่ไม่ได้ถูก
        Local Safe Pre-filter ข้าม และอัปเดต watermark หลังตรวจจบทุกข้อความ
        """
        summary = {
            "checked": 0,
            "skipped_old": 0,
            "skipped_bot": 0,
            "skipped_prefilter": 0,
            "flagged": 0,
            "deleted": 0,
        }
        guild_id = channel.guild.id
        max_age_seconds = config.CATCHUP_MAX_AGE_MINUTES * 60
        now = datetime.datetime.now(datetime.timezone.utc)

        async def _advance_watermark(message_id: int) -> None:
            try:
                await db_instance.upsert_channel_watermark(guild_id, channel.id, message_id)
            except Exception as exc:
                logger.warning(
                    "Startup Catch-up: failed to advance watermark for #%s: %s",
                    getattr(channel, "name", channel.id),
                    exc,
                )

        try:
            async for msg in channel.history(
                limit=config.CATCHUP_MAX_MESSAGES_PER_CHANNEL,
                after=discord.Object(id=last_message_id),
                oldest_first=True,
            ):
                if msg.author.bot:
                    summary["skipped_bot"] += 1
                    await _advance_watermark(msg.id)
                    continue
                age_seconds = (now - msg.created_at).total_seconds()
                if age_seconds > max_age_seconds:
                    summary["skipped_old"] += 1
                    logger.debug(
                        "Startup Catch-up: skipping message %s in #%s (age %.0fs > %ds limit)",
                        msg.id,
                        getattr(channel, "name", channel.id),
                        age_seconds,
                        max_age_seconds,
                    )
                    await _advance_watermark(msg.id)
                    continue

                summary["checked"] += 1
                scan_result: dict = {}
                try:
                    await moderator.handle_message(
                        msg,
                        retroactive=True,
                        dry_run=False,
                        scan_result=scan_result,
                    )
                except Exception as exc:
                    logger.exception(
                        "Startup Catch-up: handle_message failed for message %s: %s",
                        msg.id,
                        exc,
                    )
                    scan_result = {}

                if scan_result.get("prefiltered"):
                    summary["skipped_prefilter"] += 1
                else:
                    # หน่วงเวลาเฉพาะข้อความที่ผ่านด่าน AI/D1 — กันชน 28 RPM ของ D1
                    await _pace_retroactive_scan(scan_result)

                if scan_result.get("flagged"):
                    summary["flagged"] += 1
                    if scan_result.get("deleted"):
                        summary["deleted"] += 1

                # อัปเดต watermark หลังตรวจจบทุกข้อความ (monotonic)
                await _advance_watermark(msg.id)
        except discord.Forbidden:
            logger.warning(
                "Startup Catch-up: missing access to #%s — skipped",
                getattr(channel, "name", channel.id),
            )
        except Exception as exc:
            logger.exception(
                "Startup Catch-up: failed scanning #%s: %s",
                getattr(channel, "name", channel.id),
                exc,
            )
        return summary

    async def close(self) -> None:
        """Clean shutdown: close httpx client, OCR engine, and background tasks."""
        logger.info("Shutting down bot — closing httpx client and OCR engine...")

        # Cancel background DB cleanup task
        global _db_cleanup_task
        if _db_cleanup_task is not None and not _db_cleanup_task.done():
            _db_cleanup_task.cancel()
            try:
                await _db_cleanup_task
            except asyncio.CancelledError:
                pass
            logger.info("Background DB cleanup task cancelled.")

        try:
            await typesafe_client.close()
            logger.info("httpx.AsyncClient closed.")
        except Exception as exc:
            logger.warning("Error closing httpx client: %s", exc)
        try:
            if media_utils._ocr_engine is not None:
                # LineEngine doesn't have a standard close; just release reference
                media_utils._ocr_engine = None
                logger.info("OCR engine reference released.")
        except Exception as exc:
            logger.warning("Error releasing OCR engine: %s", exc)
        await super().close()
        logger.info("Bot shutdown complete.")


bot = JevModerationBot()
BOT_START_TIME = datetime.datetime.now(datetime.timezone.utc)

# ---------------------------------------------------------------------------
# Background DB retention cleanup task (runs every 24 hours)
# ---------------------------------------------------------------------------
_db_cleanup_task: Optional[asyncio.Task[None]] = None


async def _db_cleanup_loop() -> None:
    """Background task: run DB retention cleanup every 24 hours."""
    while True:
        try:
            await asyncio.sleep(24 * 60 * 60)  # 24 hours
            retention_days = config.DB_MESSAGE_RETENTION_DAYS
            if retention_days > 0:
                deleted = await db_instance.cleanup_old_records(retention_days)
                logger.info(
                    "Scheduled DB retention cleanup: deleted %d rows older than %d day(s)",
                    deleted,
                    retention_days,
                )
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.exception("Error in DB retention cleanup loop: %s", exc)
            await asyncio.sleep(60 * 5)  # wait 5 min before retrying on error


# ---------------------------------------------------------------------------
# Nickname Guard helper functions (Phase 4)
# ---------------------------------------------------------------------------


def _is_nickname_locally_blocked(nickname: str, guild_id: int) -> bool:
    """ด่านแรก (0 API): ตรวจชื่อเล่นกับ Local URL Guard (โดเมนต้องห้าม + ลิงก์เชิญดิสคอร์ด)."""
    from urllib.parse import urlparse

    from moderator import _BLOCKED_DOMAIN_SET, _DB_BLOCKED_DOMAINS, _DISCORD_INVITE_RE, _URL_RE

    # Check blocked domains (union of .env + DB)
    blocked_domains = set(_BLOCKED_DOMAIN_SET)
    if guild_id:
        blocked_domains |= _DB_BLOCKED_DOMAINS.get(guild_id, set())

    # Phase 9: sanitize อักขระล่องหน / homoglyph / Zalgo ก่อนตรวจ —
    # ไม่เช่นนั้นผู้ใช้ตั้งชื่อเล่นเป็น "banne\u200bd.com" เพื่อหลบได้
    from unicode_sanitizer import hostname_variants, normalize_text

    sanitized = normalize_text(nickname)

    urls = _URL_RE.findall(sanitized)
    for url in urls:
        try:
            host = urlparse(url).hostname or ""
        except Exception as exc:
            logger.warning("Error parsing URL hostname: %s", exc)
            continue
        # เทียบทุกรูปแบบที่เป็นไปได้ (raw / zero-width-stripped / confusable-folded)
        for variant in hostname_variants(host):
            for blocked in blocked_domains:
                if variant == blocked or variant.endswith("." + blocked):
                    return True
        # Check Discord invite links
        if _DISCORD_INVITE_RE.match(url):
            return True
    # ตรวจสอบโดเมนแบบเปล่าๆ (ไม่มี http:// prefix) ในชื่อเล่น
    nickname_lower = sanitized.lower()
    for blocked in blocked_domains:
        if blocked in nickname_lower:
            return True
    return False


def _is_nickname_in_lru_cache(nickname_lower: str) -> bool:
    """ตรวจว่าชื่อเล่นนี้เคยผ่านการตรวจแล้วและอยู่ใน LRU Cache หรือไม่."""
    return nickname_lower in _NICKNAME_LRU_CACHE


def _add_nickname_to_lru_cache(nickname_lower: str) -> None:
    """เพิ่มชื่อเล่นเข้า LRU Cache (บังคับขนาดไม่เกิน _NICKNAME_LRU_MAX)."""
    _NICKNAME_LRU_CACHE[nickname_lower] = None
    _NICKNAME_LRU_CACHE.move_to_end(nickname_lower)
    while len(_NICKNAME_LRU_CACHE) > _NICKNAME_LRU_MAX:
        _NICKNAME_LRU_CACHE.popitem(last=False)


def _is_nickname_on_cooldown(user_id: int) -> bool:
    """ตรวจว่าผู้ใช้นี้ติด cooldown การตรวจชื่อด้วย LLM หรือไม่."""
    now = time.monotonic()
    last_check = _NICKNAME_COOLDOWN.get(user_id, 0.0)
    return (now - last_check) < NICKNAME_CHECK_COOLDOWN


def _mark_nickname_checked(user_id: int) -> None:
    """บันทึกเวลาที่ตรวจชื่อด้วย LLM ล่าสุดของผู้ใช้."""
    _NICKNAME_COOLDOWN[user_id] = time.monotonic()


def _is_nickname_just_changed(user_id: int) -> bool:
    """ตรวจว่าชื่อนี้เพิ่งถูกบอทสั่งเปลี่ยนไปเมื่อสักครู่หรือไม่ (กันลูปไม่รู้จบ)."""
    now = time.monotonic()
    changed_at = _NICKNAME_JUST_CHANGED.get(user_id, 0.0)
    if (now - changed_at) < _NICKNAME_JUST_CHANGED_TTL:
        return True
    _NICKNAME_JUST_CHANGED.pop(user_id, None)
    return False


def _mark_nickname_just_changed(user_id: int) -> None:
    """บันทึกว่าบอทเพิ่งสั่งเปลี่ยนชื่อผู้ใช้นี้ไป."""
    _NICKNAME_JUST_CHANGED[user_id] = time.monotonic()


# Rate-limit ของ mod-log แจ้งเตือน "รีเซ็ตไม่สำเร็จ": ไม่เกิน 1 ครั้ง / 5 นาที / ผู้ใช้
# เพื่อไม่ให้ #mod-log ถูกสแปมเมื่อสมาชิกคนเดียวสลับชื่อผิดกฎรัวๆ โดยที่บอทเปลี่ยนไม่ได้
_NICKNAME_FAIL_ALERT_INTERVAL = 300.0  # วินาที (5 นาที)
_NICKNAME_FAIL_ALERT_MAX_USERS = 5000
_NICKNAME_FAIL_ALERT_COOLDOWN: "dict[int, float]" = {}


def _is_nickname_fail_alert_on_cooldown(user_id: int) -> bool:
    """True ถ้าเพิ่งแจ้งเตือน "รีเซ็ตไม่สำเร็จ" ของผู้ใช้นี้ในหน้าต่าง 5 นาทีแล้ว."""
    now = time.monotonic()
    last_alert = _NICKNAME_FAIL_ALERT_COOLDOWN.get(user_id, 0.0)
    return (now - last_alert) < _NICKNAME_FAIL_ALERT_INTERVAL


def _mark_nickname_fail_alert(user_id: int) -> None:
    """บันทึกเวลาที่แจ้งเตือน "รีเซ็ตไม่สำเร็จ" ล่าสุดของผู้ใช้ (พร้อม prune กันหน่วยความจำบวม)."""
    now = time.monotonic()
    _NICKNAME_FAIL_ALERT_COOLDOWN[user_id] = now
    if len(_NICKNAME_FAIL_ALERT_COOLDOWN) > _NICKNAME_FAIL_ALERT_MAX_USERS:
        for uid, ts in list(_NICKNAME_FAIL_ALERT_COOLDOWN.items()):
            if (now - ts) >= _NICKNAME_FAIL_ALERT_INTERVAL:
                _NICKNAME_FAIL_ALERT_COOLDOWN.pop(uid, None)
        while len(_NICKNAME_FAIL_ALERT_COOLDOWN) > _NICKNAME_FAIL_ALERT_MAX_USERS:
            _NICKNAME_FAIL_ALERT_COOLDOWN.pop(next(iter(_NICKNAME_FAIL_ALERT_COOLDOWN)))


async def _check_nickname_with_llm(nickname: str, guild_id: int) -> bool:
    """ด่านสอง: ส่งชื่อเล่นให้ TypeSafe AI ประเมินความสุภาพ (ค่า API > 0).

    คืนค่า True ถ้าชื่อไม่สุภาพ (ควรถูกรีเซ็ต), False ถ้าปลอดภัย.
    """
    from typesafe import Choice

    try:
        state_summary = (
            f"=== NICKNAME GUARD EVALUATION ===\n"
            f"Guild ID: {guild_id}\n"
            f"Nickname to evaluate: {nickname}\n\n"
            f"ประเมินว่าชื่อเล่นนี้มีคำหยาบ คำด่า หรือลิงก์เว็บพนันหรือไม่"
        )

        questions = [
            Choice(
                id="politeness_classification",
                options=["POLITE", "IMPOLITE", "SEVERE_TOXIC"],
                description=(
                    "Classify if this nickname is polite, impolite/rude, or severe toxic. "
                    "POLITE = normal, acceptable nickname. "
                    "IMPOLITE = rude, mocking, or mildly offensive nickname. "
                    "SEVERE_TOXIC = strong profanity, hate speech, or explicit threat."
                ),
            )
        ]

        response = await typesafe_client.evaluate(
            state=state_summary,
            questions=questions,
            model=typesafe_client.model,
        )

        politeness_result = response.questions.get("politeness_classification")
        if not politeness_result:
            return False

        choice = politeness_result.choice or "POLITE"
        return choice in ("IMPOLITE", "SEVERE_TOXIC")
    except Exception as exc:
        logger.exception("LLM nickname check failed: %s", exc)
        # Fail-open: allow nickname through on API error
        return False


# ข้อความอธิบายสาเหตุที่พบบ่อยที่สุดของการรีเซ็ตชื่อเล่นไม่สำเร็จ (403 Forbidden):
# บอทไม่มีสิทธิ์ / ยศบอทต่ำกว่าสมาชิกใน Role Hierarchy / ผู้ใช้เป็นเจ้าของเซิร์ฟเวอร์
NICKNAME_RESET_FAILED_PERMISSION_REASON = (
    "บอทไม่มีสิทธิ์เปลี่ยนชื่อผู้ใช้นี้ (กรุณาเปิดสิทธิ์ Manage Nicknames "
    "และลากยศบอทให้อยู่สูงกว่ายศของสมาชิก หรือผู้ใช้อาจเป็นเจ้าของเซิร์ฟเวอร์)"
)


async def _reset_nickname(member: discord.Member, reason: str) -> "tuple[bool, str]":
    """สั่งเปลี่ยนชื่อเล่นเป็น NICKNAME_FALLBACK อย่างปลอดภัย (ดักจับทุก Exception).

    แยกผลลัพธ์ออกเป็น 2 กรณีชัดเจน — ห้ามโกหกว่าเปลี่ยนสำเร็จเมื่อ Discord API ล้มเหลว:

    Returns:
        (reset_ok, failure_reason):
          - reset_ok=True  → เปลี่ยนชื่อสำเร็จจริง (บันทึก anti-loop state ให้แล้ว)
          - reset_ok=False → เปลี่ยนไม่สำเร็จ, failure_reason คือสาเหตุที่อ่านง่าย
                             (จะ **ไม่** บันทึก anti-loop state เด็ดขาด)
    """
    try:
        await member.edit(nick=NICKNAME_FALLBACK, reason=reason)
    except discord.Forbidden:
        logger.warning(
            "Nickname Guard: FAILED to reset nickname for user %s in guild %s — discord.Forbidden "
            "(403: missing Manage Nicknames permission / bot role below member in role hierarchy / "
            "member is the guild owner). Will NOT report nickname as reset.",
            member.id,
            member.guild.id if member.guild else 0,
        )
        return False, NICKNAME_RESET_FAILED_PERMISSION_REASON
    except discord.HTTPException as exc:
        logger.warning(
            "Nickname Guard: FAILED to reset nickname for user %s — discord.HTTPException: %s. "
            "Will NOT report nickname as reset.",
            member.id,
            exc,
        )
        return False, f"Discord API ผิดพลาดชั่วคราว: {exc}"
    except Exception as exc:
        logger.exception(
            "Nickname Guard: FAILED to reset nickname for user %s — unexpected error: %s. "
            "Will NOT report nickname as reset.",
            member.id,
            exc,
        )
        return False, f"ข้อผิดพลาดไม่คาดคิด: {exc}"

    # สำเร็จเท่านั้น — บันทึก anti-loop state เพื่อไม่ให้ตรวจชื่อที่เพิ่งเปลี่ยนซ้ำ
    _mark_nickname_just_changed(member.id)
    return True, ""


def _build_nickname_reset_dm_text(member: discord.Member, nickname: str) -> str:
    """สร้างข้อความ DM แจ้งสมาชิกว่าชื่อเล่นถูกรีเซ็ต (ใช้ newline จริงเสมอ)."""
    return (
        f"⚠️ **ชื่อเล่นของคุณถูกรีเซ็ตในเซิร์ฟเวอร์ {member.guild.name}**\n\n"
        f"ชื่อเล่นเดิม: `{nickname}`\n"
        f"ชื่อเล่นใหม่: `{NICKNAME_FALLBACK}`\n\n"
        f"เหตุผล: ชื่อเล่นมีเนื้อหาที่ไม่เหมาะสมหรือมีลิงก์ต้องห้าม\n"
        f"หากคุณคิดว่าเกิดจากความผิดพลาด โปรดติดต่อผู้ดูแลระบบเซิร์ฟเวอร์"
    )


async def _send_nickname_dm(member: discord.Member, nickname: str) -> None:
    """ส่ง DM แจ้งสมาชิกว่าชื่อเล่นถูกรีเซ็ต (เรียกเฉพาะเมื่อรีเซ็ตสำเร็จจริงเท่านั้น)."""
    try:
        await member.send(_build_nickname_reset_dm_text(member, nickname))
    except Exception as exc:
        logger.warning("Error sending nickname reset DM: %s", exc)  # DMs may be closed


async def _get_mod_log_sendable_channel(guild: discord.Guild) -> Optional[discord.TextChannel]:
    """หาห้อง mod-log ที่บอทอ่านและส่งข้อความได้ ถ้าไม่มีคืนค่า None."""
    try:
        settings = await db_instance.get_guild_settings(guild.id)
    except Exception as exc:
        logger.warning("Could not load guild settings for mod-log (guild %s): %s", guild.id, exc)
        return None
    mod_channel_id = settings.mod_log_channel_id
    if not mod_channel_id:
        return None
    mod_channel = guild.get_channel(mod_channel_id)
    if not mod_channel or not isinstance(mod_channel, discord.TextChannel):
        return None
    bot_member = guild.me
    perms = mod_channel.permissions_for(bot_member)
    if not (perms.view_channel and perms.send_messages):
        return None
    return mod_channel


def _build_nickname_reset_mod_log_body(member: discord.Member, nickname: str) -> str:
    """สร้างเนื้อหา mod-log "ชื่อเล่นถูกรีเซ็ต" (ใช้ newline จริงเสมอ)."""
    return (
        f"## 🏷️ Nickname Guard — ชื่อเล่นถูกรีเซ็ต\n"
        f"• **User**: {member.mention} (`{member.id}`)\n"
        f"• **Channel**: {member.guild.name}\n"
        f"• **ชื่อเล่นเดิม**: `{nickname}`\n"
        f"• **ชื่อเล่นใหม่**: `{NICKNAME_FALLBACK}`\n"
        f"• **สาเหตุ**: ชื่อเล่นมีเนื้อหาไม่เหมาะสมหรือมีลิงก์ต้องห้าม\n\n"
        f"*ไม่มีการบวกแต้มใบเหลืองข้อความแชทสำหรับการเปลี่ยนชื่อเล่นนี้*"
    )


async def _post_nickname_mod_log(guild: discord.Guild, member: discord.Member, nickname: str) -> None:
    """แจ้งรายงานสั้นๆ ในห้อง mod-log (ไม่บวกแต้มใบเหลืองข้อความแชท)."""
    mod_channel = await _get_mod_log_sendable_channel(guild)
    if mod_channel is None:
        return

    from container import create_container, create_container_view

    container = create_container(
        body=_build_nickname_reset_mod_log_body(member, nickname),
        accent_color=0xFEE75C,
        footer_text=f"Nickname Guard • Guild: {guild.name}",
    )
    try:
        await mod_channel.send(view=create_container_view(container))
    except Exception as exc:
        logger.warning("Could not send nickname guard alert to mod-log: %s", exc)


def _build_nickname_failure_mod_log_body(
    member: discord.Member, nickname: str, failure_reason: str
) -> str:
    """สร้างเนื้อหา mod-log "พบชื่อผิดกฎแต่รีเซ็ตไม่สำเร็จ" (ใช้ newline จริงเสมอ)."""
    return (
        f"## ⚠️ Nickname Guard — พบชื่อเล่นผิดกฎแต่รีเซ็ตไม่สำเร็จ\n"
        f"• **User**: {member.mention} (`{member.id}`)\n"
        f"• **Channel**: {member.guild.name}\n"
        f"• **ชื่อเล่นที่ผิดกฎ**: `{nickname}`\n"
        f"• **สาเหตุที่รีเซ็ตไม่สำเร็จ**: {failure_reason}\n\n"
        f"**วิธีแก้ไข**: เปิดสิทธิ์ **Manage Nicknames** ให้บอท และลากยศของบอทให้อยู่สูงกว่า"
        f"ยศของสมาชิกคนนี้ (หากผู้ใช้เป็นเจ้าของเซิร์ฟเวอร์ บอทจะไม่มีสิทธิ์เปลี่ยนชื่อได้เลย)\n"
        f"*บอทจะไม่บันทึกว่าเปลี่ยนชื่อสำเร็จ และจะตรวจซ้ำอีกครั้งเมื่อผู้ใช้เปลี่ยนชื่อใหม่*"
    )


async def _post_nickname_mod_log_failure(
    guild: discord.Guild, member: discord.Member, nickname: str, failure_reason: str
) -> None:
    """แจ้งความจริงกับแอดมิน: พบชื่อเล่นผิดกฎแต่บอทเปลี่ยนไม่สำเร็จ (403 / HTTP error).

    มี rate-limit ไม่เกิน 1 ครั้งต่อ 5 นาทีต่อผู้ใช้ เพื่อไม่ให้ #mod-log ถูกสแปม
    เมื่อสมาชิกสลับชื่อผิดกฎรัวๆ โดยที่บอทยังเปลี่ยนไม่ได้
    """
    mod_channel = await _get_mod_log_sendable_channel(guild)
    if mod_channel is None:
        return
    if _is_nickname_fail_alert_on_cooldown(member.id):
        logger.debug(
            "Nickname Guard: failure alert for user %s suppressed (rate-limited to 1 per %.0fs)",
            member.id,
            _NICKNAME_FAIL_ALERT_INTERVAL,
        )
        return
    _mark_nickname_fail_alert(member.id)

    from container import create_container, create_container_view

    container = create_container(
        body=_build_nickname_failure_mod_log_body(member, nickname, failure_reason),
        accent_color=0xED4245,
        footer_text=f"Nickname Guard • Reset FAILED • Guild: {guild.name}",
    )
    try:
        await mod_channel.send(view=create_container_view(container))
    except Exception as exc:
        logger.warning("Could not send nickname guard failure alert to mod-log: %s", exc)


async def _enforce_nickname_reset(
    guild: discord.Guild, member: discord.Member, nickname: str, reason: str
) -> None:
    """รีเซ็ตชื่อเล่นแล้วรายงานผล **ตามความจริง** เสมอ:

    - สำเร็จ (reset_ok=True)  → ส่ง DM แจ้งสมาชิก + mod-log ปกติ "ชื่อเล่นถูกรีเซ็ต"
    - ล้มเหลว (reset_ok=False) → ห้ามบันทึก anti-loop / ห้ามส่ง DM อ้างว่าเปลี่ยนแล้ว
      → ส่ง mod-log แจ้งความจริง "พบชื่อเล่นผิดกฎแต่รีเซ็ตไม่สำเร็จ" (rate-limit 5 นาที/user)
    """
    reset_ok, failure_reason = await _reset_nickname(member, reason)
    if reset_ok:
        await _send_nickname_dm(member, nickname)
        await _post_nickname_mod_log(guild, member, nickname)
    else:
        await _post_nickname_mod_log_failure(guild, member, nickname, failure_reason)


async def _process_nickname_guard(member: discord.Member, nickname: str, is_join: bool = False) -> None:
    """ประมวลผล Nickname Guard สำหรับสมาชิกคนหนึ่ง."""
    if not NICKNAME_GUARD_ENABLED:
        return

    guild = member.guild
    if not guild:
        return

    # Skip bots
    if member.bot:
        return

    # Skip administrators
    if member.guild_permissions.administrator:
        return

    # Skip if already the fallback name
    if nickname == NICKNAME_FALLBACK:
        return

    # Skip if bot just changed this user's nickname recently (prevent infinite loop)
    if _is_nickname_just_changed(member.id):
        return

    # Phase 9: ใช้ normalized key — ชื่อเล่นที่ต่างกันแค่ zero-width / homoglyph
    # ต้องถือว่าเป็นชื่อเดียวกัน (ไม่เช่นนั้นหลบ LRU cache + URL Guard ได้)
    from unicode_sanitizer import normalized_hash_key

    nickname_lower = normalized_hash_key(nickname)
    if not nickname_lower:
        return

    # Step 1 (0 API): Local URL Guard check
    if _is_nickname_locally_blocked(nickname, guild.id):
        logger.info(
            "Nickname Guard: blocking nickname '%s' for user %s (Local URL Guard match)",
            nickname,
            member.id,
        )
        await _enforce_nickname_reset(
            guild, member, nickname,
            "Nickname Guard: blocked domain or invite link in nickname",
        )
        return

    # Step 2: Check LRU cache
    if _is_nickname_in_lru_cache(nickname_lower):
        return  # Already checked and passed

    # Check cooldown
    if _is_nickname_on_cooldown(member.id):
        return  # On cooldown, skip LLM check (fail-open)

    # Call LLM for politeness check
    is_impolite = await _check_nickname_with_llm(nickname, guild.id)
    _mark_nickname_checked(member.id)

    if is_impolite:
        logger.info(
            "Nickname Guard: blocking nickname '%s' for user %s (LLM impolite)",
            nickname,
            member.id,
        )
        await _enforce_nickname_reset(guild, member, nickname, "Nickname Guard: impolite nickname")
    else:
        # Add to LRU cache (passed)
        _add_nickname_to_lru_cache(nickname_lower)




# ---------------------------------------------------------------------------
# Phase 10: Retroactive Scan — helpers สำหรับ Startup Catch-up และ /scan-history
# ---------------------------------------------------------------------------

async def _pace_retroactive_scan(scan_result: Optional[dict]) -> None:
    """หน่วงเวลาต่อข้อความที่ผ่านด่าน AI/D1 (กันชน 28 RPM ของ D1 และ Discord Rate Limit).

    ข้อความที่ถูก Local Safe Pre-filter ข้าม (prefiltered=True) ไม่ต้องเรียก API
    จึงข้ามการหน่วงเวลาทันที
    """
    if scan_result is not None and scan_result.get("prefiltered"):
        return
    pace_seconds = config.RETROACTIVE_PACE_SECONDS
    if pace_seconds and pace_seconds > 0:
        await asyncio.sleep(pace_seconds)


def _is_catchup_eligible_channel(channel, mod_log_channel_id: Optional[int]) -> bool:
    """ตรวจว่าห้องนี้เข้าเงื่อนไขสำหรับ Startup Catch-up หรือไม่.

    เงื่อนไข: เป็น TextChannel, ไม่ใช่ #mod-log, ไม่อยู่ใน ignored channels
    (ทั้ง .env และฐานข้อมูล) และบอทมีสิทธิ์ view_channel + read_message_history
    """
    if channel is None or not isinstance(channel, discord.TextChannel):
        return False
    if mod_log_channel_id and channel.id == mod_log_channel_id:
        return False
    if channel.id in _IGNORED_CHANNEL_SET:
        return False
    guild_id = getattr(channel.guild, "id", None)
    if guild_id is not None and channel.id in _DB_IGNORED_CHANNELS.get(guild_id, set()):
        return False
    try:
        perms = channel.permissions_for(channel.guild.me)
    except Exception:
        return False
    return bool(
        getattr(perms, "view_channel", False)
        and getattr(perms, "read_message_history", False)
    )


def _build_scan_history_report(
    channel_name: str,
    mode: str,
    checked: int,
    skipped_prefilter: int,
    flagged_count: int,
    deleted_count: int,
    flagged_items: list,
) -> str:
    """สร้างรายงานสรุป /scan-history (ใช้ newline จริง — ห้ามมี \\n ดิบโผล่)."""
    lines = [
        f"## 🔍 Scan History Report — #{channel_name}",
        f"• **โหมด**: `{mode}`",
        f"• **ตรวจทั้งหมด**: `{checked}` ข้อความ",
        f"• **ข้ามโดย Safe Pre-filter**: `{skipped_prefilter}` ข้อความ",
        f"• **พบผิดกฎ**: `{flagged_count}` ข้อความ",
        f"• **ลบสำเร็จ**: `{deleted_count}` ข้อความ",
    ]
    if flagged_items:
        lines.append("")
        lines.append("### 🚩 รายการที่ถูกปักธง (สูงสุด 10 รายการ)")
        for idx, item in enumerate(flagged_items[:10], 1):
            lines.append(
                f"{idx}. [ข้อความ]({item['jump_url']}) — `{item['choice']}` ({item['tier']})"
            )
    else:
        lines.append("")
        lines.append("✅ ไม่พบข้อความที่ผิดกฎเพิ่มเติม")
    return "\n".join(lines)


# Per-Channel Active Scan Lock ของ /scan-history (Phase 10) — ห้ามสแกนห้องเดิมซ้อนกัน
_ACTIVE_RETRO_SCANS: set[int] = set()


# ---------------------------------------------------------------------------
# on_message_edit dedup / debounce / rate-limit state
# ---------------------------------------------------------------------------
# Phase 9: เดิม `_recently_moderated` เป็น set[int] ธรรมดา — เมื่อ on_message
# เห็นข้อความใดข้อความหนึ่งแล้ว id จะอยู่ในเซ็ต **ตลอดไป** จนกว่าเซ็ตจะ
# ล้าง (ที่ 1,000 รายการ) ทำให้ on_message_edit ข้ามทุกครั้ง → ทั้งเคส
# (ข) delayed embeds และ (ค) content changed ไม่เคยทำงานจริง
#
# ผู้ใช้จึงหลบการตรวจได้ด้วยการพิมพ์ข้อความสุภาพก่อน แล้วค่อย Edit
# เป็นคำหยาบหลังผ่านไป 10 นาที (ข้อความเดิมไม่ถูกตรวจซ้ำอีกเลย)
#
# แก้โดยเก็บ "ลายนิ้วมือของสถานะที่สแกนแล้ว" (content + embeds) แทน id เปล่า ๆ
# — ข้ามเฉพาะเมื่อสถานะเหมือนเดิมทุกประการ ไม่ใช่แค่ id เดียวกัน
_recently_moderated: dict[int, str] = {}


def _message_scan_fingerprint(message: discord.Message) -> str:
    """ลายนิ้วมือของ "สถานะ" ข้อความที่ถูกสแกน (content + embeds)

    ใช้แทนการเทียบแค่ message.id เพื่อให้:
      • เนื้อหาเปลี่ยน (กรณี ค) → ต้องสแกนใหม่เสมอ ไม่ว่าจะผ่านไปนานแค่ไหน
      • embed ใหม่ปรากฏ (กรณี ข) → ต้องสแกนใหม่ (อาจมี NSFW ใน embed)
      • เหตุการณ์ซ้ำจริง ๆ (สถานะเหมือนเดิมทุกอย่าง) → ข้ามได้
    """
    content = getattr(message, "content", "") or ""
    embeds = getattr(message, "embeds", None) or []
    embed_sig = "|".join(
        f"{getattr(e, 'url', '') or ''}:{getattr(e, 'title', '') or ''}"
        for e in embeds
    )
    raw = f"{content}\x00{embed_sig}"
    return hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()

# Per-message moderation locks (LRU, max 500 entries) — prevents on_message and
# on_message_edit from processing the same message.id simultaneously.
# If on_message already punished a message, on_message_edit skips entirely.
_message_moderation_locks: "OrderedDict[int, asyncio.Lock]" = OrderedDict()
_message_locks_guard = asyncio.Lock()
MESSAGE_LOCKS_MAX = 500

# Per-message debounce locks (prevents rapid re-edits from triggering multiple checks)
_edit_debounce_locks: dict[int, asyncio.Lock] = {}
_edit_debounce_locks_guard = asyncio.Lock()

# Edit rate limit: sliding window of edit-check timestamps per user_id (max 3 per 30s)
_edit_check_timestamps: dict[int, list[float]] = {}
_edit_check_guard = asyncio.Lock()
EDIT_CHECK_RATE_LIMIT = 3
EDIT_CHECK_RATE_WINDOW = 30.0
EDIT_DEBOUNCE_SECONDS = 1.0


# ---------------------------------------------------------------------------
# Nickname Guard state (Phase 4)
# ---------------------------------------------------------------------------
# LRU cache of nicknames that passed moderation (max 256 entries, key = nickname lowercased)
_NICKNAME_LRU_CACHE: "OrderedDict[str, None]" = OrderedDict()
_NICKNAME_LRU_MAX = 256

# Per-user cooldown tracker for LLM nickname checks (key = user_id, value = last check timestamp)
_NICKNAME_COOLDOWN: "dict[int, float]" = {}

# Track nicknames recently changed by the bot to avoid re-checking (key = user_id, value = timestamp)
_NICKNAME_JUST_CHANGED: "dict[int, float]" = {}
_NICKNAME_JUST_CHANGED_TTL = 10.0  # seconds


async def _get_message_lock(message_id: int) -> asyncio.Lock:
    """Get or create a per-message moderation lock (LRU, max 500 entries)."""
    async with _message_locks_guard:
        lock = _message_moderation_locks.get(message_id)
        if lock is None:
            lock = asyncio.Lock()
            _message_moderation_locks[message_id] = lock
            # LRU eviction if exceeding max
            while len(_message_moderation_locks) > MESSAGE_LOCKS_MAX:
                _message_moderation_locks.popitem(last=False)
        return lock


async def _get_edit_lock(message_id: int) -> asyncio.Lock:
    async with _edit_debounce_locks_guard:
        lock = _edit_debounce_locks.get(message_id)
        if lock is None:
            lock = asyncio.Lock()
            _edit_debounce_locks[message_id] = lock
        return lock


async def _check_edit_rate_limit(user_id: int) -> bool:
    """Return True if the user is within the edit-check rate limit."""
    now = time.monotonic()
    window_start = now - EDIT_CHECK_RATE_WINDOW
    async with _edit_check_guard:
        timestamps = _edit_check_timestamps.get(user_id, [])
        timestamps = [t for t in timestamps if t > window_start]
        # Remove empty user keys immediately after filtering
        if not timestamps:
            _edit_check_timestamps.pop(user_id, None)
        if len(timestamps) >= EDIT_CHECK_RATE_LIMIT:
            _edit_check_timestamps[user_id] = timestamps
            logger.warning(
                "Edit-check rate limit exceeded for user %s: %d checks in %.fs",
                user_id, len(timestamps), EDIT_CHECK_RATE_WINDOW,
            )
            return False
        timestamps.append(now)
        _edit_check_timestamps[user_id] = timestamps
        return True


_providers = [
    ProviderConfig(
        name=p.name,
        base_url=p.base_url,
        api_key=p.api_key,
        model=p.model,
        timeout=p.timeout,
    )
    for p in get_providers()
] or None
typesafe_client = AsyncTypeSafe(
    api_key=config.CUSTOM_API_KEY,
    base_url=config.CUSTOM_API_BASE_URL,
    model=config.CUSTOM_API_MODEL,
    timeout=config.CUSTOM_API_TIMEOUT,
    providers=_providers,
)
moderator = MessageModerator(
    client=typesafe_client,
    db=db_instance,
    enable_image_moderation=config.ENABLE_IMAGE_MODERATION,
    video_moderation_enabled=config.VIDEO_MODERATION_ENABLED,
    max_images_per_message=config.MAX_IMAGES_PER_MESSAGE,
    max_image_file_size=config.MAX_IMAGE_FILE_SIZE,
    image_max_dimension=config.IMAGE_MAX_DIMENSION,
    image_jpeg_quality=config.IMAGE_JPEG_QUALITY,
)


@bot.event
async def on_message(message: discord.Message) -> None:
    """Real-time message listener hooked into TypeSafe AI moderation and rolling message cache."""
    # 1. Ignore messages from bots
    if message.author.bot:
        return

    # Direct messages (DMs): skip guild moderation and message caching, but process bot prefix commands (e.g. !sync)
    if not message.guild:
        await bot.process_commands(message)
        return

    # 2. Persist to rolling message cache with accurate Discord created_at timestamp
    if message.content.strip():
        try:
            await db_instance.save_user_message(
                guild_id=message.guild.id,
                channel_id=message.channel.id,
                user_id=message.author.id,
                message_id=message.id,
                content=message.content,
                created_at=message.created_at.isoformat(),
            )
        except Exception as exc:
            logger.warning("Failed to cache message %s: %s", message.id, exc)

    # 2b. Phase 10: บันทึก watermark รายห้องสำหรับ Startup Catch-up
    # (ข้ามห้อง #mod-log และ ignored channels — ข้อความบอทถูกข้ามไปแล้วด้านบน)
    if isinstance(message.channel, discord.TextChannel) and message.guild is not None:
        try:
            _wm_channel_id = message.channel.id
            _wm_guild_id = message.guild.id
            if (
                _wm_channel_id not in _IGNORED_CHANNEL_SET
                and _wm_channel_id not in _DB_IGNORED_CHANNELS.get(_wm_guild_id, set())
            ):
                _wm_settings = await db_instance.get_guild_settings(_wm_guild_id)
                if _wm_settings.mod_log_channel_id != _wm_channel_id:
                    await db_instance.upsert_channel_watermark(
                        _wm_guild_id, _wm_channel_id, message.id
                    )
        except Exception as exc:
            logger.warning(
                "Failed to update channel watermark for message %s: %s", message.id, exc
            )

    # 3. Run moderation pipeline with per-message lock (prevents race with on_message_edit)
    lock = await _get_message_lock(message.id)
    async with lock:
        # Dedup: skip only if the EXACT same state was already scanned
        # (Phase 9: เทียบ "ลายนิ้วมือของสถานะ" ไม่ใช่แค่ message.id —
        #  ไม่เช่นนั้นข้อความที่ถูก Edit จะไม่ถูกตรวจซ้ำเลย)
        _fingerprint = _message_scan_fingerprint(message)
        if _recently_moderated.get(message.id) == _fingerprint:
            # สถานะนี้ถูกสแกนไปแล้ว — ข้ามการ moderation ซ้ำ แต่ยังต้องปล่อยให้คำสั่งทำงาน
            # (เดิมอ้าง was_moderated ก่อนกำหนดค่า → NameError ทุกครั้งที่เข้า branch นี้)
            await bot.process_commands(message)
            return
        try:
            was_moderated = await moderator.handle_message(message)
        except Exception as exc:
            logger.exception("Unexpected error in moderation handler: %s", exc)
            was_moderated = False
        # Mark the scanned state to prevent duplicate processing of the SAME state
        _recently_moderated[message.id] = _fingerprint
        # Clean up old entries occasionally
        if len(_recently_moderated) > 1000:
            _recently_moderated.clear()

    # 4. If message was not removed by moderation, allow normal command processing
    if not was_moderated:
        await bot.process_commands(message)


@bot.event
async def on_message_edit(before: discord.Message, after: discord.Message) -> None:
    """Delayed Link Preview / post-edit moderation.

    3-case logic:
      (ก) Content unchanged AND no new embeds → return immediately (no API call)
      (ข) Content unchanged but new embeds appeared → age < 30s check, then re-moderate
      (ค) Content changed (regardless of age) → always re-moderate (politeness + URL Guard)

    Edit Debounce: 1.0s per message.id — rapid re-edits collapse to a single check.
    Edit Rate Limit: max 3 edit-checks per 30s per user_id.
    Mid-Air Dedup: per-message asyncio.Lock in moderator prevents double punishment.
    """
    # Ignore bots and non-guild messages
    if before.author.bot or not after.guild:
        return

    before_content = before.content or ""
    after_content = after.content or ""
    content_changed = before_content != after_content

    before_embeds = bool(getattr(before, "embeds", None))
    after_embeds = bool(getattr(after, "embeds", None))
    new_embeds = after_embeds and not before_embeds

    # Case (ก): Content unchanged AND no new embeds → skip entirely
    if not content_changed and not new_embeds:
        return

    # Case (ข): Content unchanged but new embeds → age < 30s check
    if not content_changed and new_embeds:
        age = (datetime.datetime.now(datetime.timezone.utc) - after.created_at).total_seconds()
        if age > 30:
            return
        logger.info(
            "Delayed embeds detected on message %s (age=%.1fs) — re-moderating",
            after.id, age,
        )

    # Case (ค): Content changed → always re-moderate (no age limit — catches old-message edits)
    else:
        logger.info(
            "Content changed on message %s — re-moderating (politeness + URL Guard)",
            after.id,
        )

    # Debounce: acquire per-message lock, wait 1.0s, then check if another edit is pending
    lock = await _get_edit_lock(after.id)
    async with lock:
        # Check edit rate limit (3 per 30s per user)
        if not await _check_edit_rate_limit(after.author.id):
            logger.warning(
                "Edit-check rate limit exceeded for user %s — skipping re-moderation of message %s",
                after.author.id, after.id,
            )
            return

        # Debounce: wait EDIT_DEBOUNCE_SECONDS, then check if message was re-edited during wait
        await asyncio.sleep(EDIT_DEBOUNCE_SECONDS)
        # Note: In production, we'd check if the message was edited again during the sleep.
        # For simplicity, we proceed with the current state of `after`.

    # Phase 9: Dedup เปรียบเทียบ "สถานะ" ไม่ใช่แค่ id — ข้อความที่ถูก Edit
    # (ไม่ว่าจะผ่านไปกี่นาที) ต้องถูกตรวจใหม่เสมอ ไม่เช่นนั้นผู้ใช้สามารถ
    # พิมพ์ข้อความสุภาพก่อน แล้วค่อยกด Edit เป็นคำหยาบเพื่อหลบการตรวจ
    _fingerprint = _message_scan_fingerprint(after)
    if _recently_moderated.get(after.id) == _fingerprint:
        logger.info(
            "Message %s already scanned in this exact state — skipping on_message_edit",
            after.id,
        )
        return

    # Acquire per-message lock (shared with on_message)
    lock = await _get_message_lock(after.id)
    async with lock:
        # Double-check after acquiring lock (prevents race condition)
        _fingerprint = _message_scan_fingerprint(after)
        if _recently_moderated.get(after.id) == _fingerprint:
            logger.info(
                "Message %s already scanned in this exact state under lock — skipping",
                after.id,
            )
            return
        _recently_moderated[after.id] = _fingerprint
        # Clean up old entries occasionally
        if len(_recently_moderated) > 1000:
            _recently_moderated.clear()
        # Re-run moderation on the updated message
        try:
            await moderator.handle_message(after)
        except Exception as exc:
            logger.exception("Unexpected error in on_message_edit handler: %s", exc)

@bot.event
async def on_member_join(member: discord.Member) -> None:
    """ตรวจชื่อที่แสดงเมื่อสมาชิกใหม่เข้าร่วมเซิร์ฟเวอร์.

    ใช้ member.display_name ซึ่งครอบคลุมทั้ง Server Nickname และ Global Display Name
    (ลำดับ fallback: nick → global_name → username)
    """
    await _process_nickname_guard(member, member.display_name or member.name, is_join=True)

@bot.event
async def on_member_update(before: discord.Member, after: discord.Member) -> None:
    """ตรวจชื่อที่แสดงในเซิร์ฟเวอร์เมื่อมีการเปลี่ยน (เฉพาะเมื่อชื่อเปลี่ยนจริง).

    ใช้ ``after.display_name`` ในการตรวจ — ครอบคลุมทั้ง Server Nickname และ
    Global Display Name: เมื่อ ``after.nick is None`` แต่ผู้ใช้ตั้ง global_name ผิดกฎ
    บอทจะสั่ง ``after.edit(nick=NICKNAME_FALLBACK)`` ทับเพื่อบังคับชื่อในเซิร์ฟเวอร์นี้
    """
    if before.display_name == after.display_name:
        return
    # ถ้าชื่อที่แสดงเป็นชื่อปลอดภัย (safe_nick) แล้ว ไม่ต้องส่งเข้าตรวจซ้ำ
    if after.display_name == NICKNAME_FALLBACK:
        return
    await _process_nickname_guard(after, after.display_name or after.name, is_join=False)


@bot.event
async def on_user_update(before: discord.User, after: discord.User) -> None:
    """ตรวจ Nickname Guard เมื่อผู้ใช้แก้ Global Display Name (global_name) ในโปรไฟล์.

    ผู้ใช้จำนวนมากตั้งคำผิดกฎไว้ในโปรไฟล์ (global_name) โดยไม่ตั้งชื่อเล่นเฉพาะเซิร์ฟเวอร์
    (member.nick is None) — ชื่อที่แสดงในเซิร์ฟเวอร์จะดึงจาก global_name แทน
    จึงต้องตรวจทุกเซิร์ฟเวอร์ที่ใช้งานร่วมกัน (mutual guilds) ทุกครั้งที่ global_name เปลี่ยน
    """
    if not NICKNAME_GUARD_ENABLED:
        return
    # สนใจเฉพาะเมื่อ "ชื่อที่แสดงได้" เปลี่ยนจริง (global_name / username) — ไม่ใช่ avatar ฯลฯ
    if before.global_name == after.global_name and before.name == after.name:
        return
    mutual_guilds = getattr(after, "mutual_guilds", None) or []
    for guild in mutual_guilds:
        member = guild.get_member(after.id)
        if member is None:
            continue
        display_name = member.display_name or member.name
        if display_name == NICKNAME_FALLBACK:
            continue
        await _process_nickname_guard(member, display_name, is_join=False)


# ---------------------------------------------------------------------------
# Owner Prefix Commands
# ---------------------------------------------------------------------------

@bot.command(name="sync")
@commands.is_owner()
async def sync(
    ctx: commands.Context,
    guilds: commands.Greedy[discord.Object],
    spec: typing.Optional[typing.Literal["~", "*", "^"]] = None,
) -> None:
    """Owner command to selectively sync slash commands globally or to specific guilds.

    Usage:
    - !sync               -> Global sync (syncs all commands globally)
    - !sync ~             -> Sync current guild
    - !sync *             -> Copies all global app commands to current guild and syncs
    - !sync ^             -> Clears all commands from current guild and syncs
    - !sync id_1 id_2 ... -> Syncs specified guild IDs
    """
    if not guilds:
        # sync current guild
        if spec == "~":
            synced_commands = await ctx.bot.tree.sync(guild=ctx.guild)

        # copies all global app commands to current guild and syncs
        elif spec == "*":
            ctx.bot.tree.copy_global_to(guild=ctx.guild)
            synced_commands = await ctx.bot.tree.sync(guild=ctx.guild)

        # clears all commands from the current guild target and syncs (removes guild commands)
        elif spec == "^":
            ctx.bot.tree.clear_commands(guild=ctx.guild)
            await ctx.bot.tree.sync(guild=ctx.guild)
            synced_commands = []

        # global sync
        else:
            synced_commands = await ctx.bot.tree.sync()
            if "global_var" in globals() and hasattr(globals()["global_var"], "_store_synced_commands"):
                await globals()["global_var"]._store_synced_commands(synced_commands)

        await ctx.send(
            f"Synced {len(synced_commands)} commands {'globally' if spec is None else 'to the current guild.'}"
        )
        return

    ret = 0
    for guild in guilds:
        try:
            await ctx.bot.tree.sync(guild=guild)
        except discord.HTTPException:
            pass
        else:
            ret += 1

    await ctx.send(f"Synced the tree to {ret}/{len(guilds)}.")


# ---------------------------------------------------------------------------
# System Resource Helpers (Phase 5 — /htop command)
# ---------------------------------------------------------------------------


def get_ram_usage_mb() -> float:
    """อ่านค่าหน่วยความจำที่โปรเซสบอทใช้งานจริงเป็นหน่วย MB (จาก /proc/self/status VmRSS,
    fallback เป็น resource.getrusage สำหรับ OS อื่น). แสดงเฉพาะตัวเลขที่ใช้จริงเท่านั้น."""
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kb = int(parts[1])
                        return kb / 1024.0  # KB → MB
    except Exception as exc:
        logger.warning("Error reading /proc/self/status for RAM: %s", exc)
    try:
        rusage = resource.getrusage(resource.RUSAGE_SELF)
        if sys.platform == "darwin":
            return rusage.ru_maxrss / (1024 * 1024)  # bytes → MB on macOS
        return rusage.ru_maxrss / 1024.0  # KB → MB on Linux
    except Exception as exc:
        logger.warning("Error getting resource usage: %s", exc)
        return 0.0


# ---------------------------------------------------------------------------
# TTL cache for disk usage (30 วินาที) เพื่อไม่ต้องเดินสแกนดิสก์ซ้ำรัวๆ
# ---------------------------------------------------------------------------
_disk_usage_cache: dict[str, tuple[float, float]] = {}  # path -> (timestamp, gb)
_DISK_USAGE_TTL = 30.0  # seconds


async def get_disk_usage_gb() -> float:
    """คำนวณพื้นที่ดิสก์ที่โฟลเดอร์บอทใช้จริงเป็นหน่วย GB (os.scandir แบบไม่ตาม symlink,
    รันผ่าน asyncio.to_thread เพื่อไม่บล็อก event loop). จาก /home/container ถ้ามีจริงและอ่านได้
    มิฉะนั้นจากโฟลเดอร์โปรเจกต์ปัจจุบัน.

    ใช้ TTL Cache 30 วินาที — ถ้าผลลัพธ์ยังไม่หมดอายุจะคืนค่าจากแคชทันที
    โดยไม่ต้องเดินสแกนดิสก์ซ้ำ.
    """
    import time as _time

    target = "/home/container"
    if not (os.path.exists(target) and os.access(target, os.R_OK)):
        target = os.path.abspath(".")

    now = _time.monotonic()
    cached = _disk_usage_cache.get(target)
    if cached is not None and (now - cached[0]) < _DISK_USAGE_TTL:
        return cached[1]

    def _calc() -> float:
        total_bytes = 0
        try:
            for root, _dirs, files in os.walk(target, followlinks=False):
                for fname in files:
                    fpath = os.path.join(root, fname)
                    try:
                        total_bytes += os.stat(fpath, follow_symlinks=False).st_size
                    except Exception as exc:
                        logger.warning("Error stating file %s: %s", fpath, exc)
        except Exception as exc:
            logger.warning("Error walking directory for disk usage: %s", exc)
        return total_bytes / (1024 ** 3)  # bytes → GB

    try:
        gb = await asyncio.to_thread(_calc)
        _disk_usage_cache[target] = (now, gb)
        return gb
    except Exception as exc:
        logger.warning("Error calculating disk usage: %s", exc)
        return 0.0


def get_db_size_mb() -> float:
    """ขนาดไฟล์ฐานข้อมูล SQLite (bot_data.db) เป็นหน่วย MB."""
    try:
        return os.path.getsize(config.DATABASE_PATH) / (1024 * 1024)
    except Exception:
        return 0.0


def count_temp_files() -> int:
    """จำนวนไฟล์ชั่วคราวที่ค้างอยู่ใน MEDIA_TEMP_DIR (.media_tmp)."""
    try:
        return sum(
            1
            for entry in os.scandir(config.MEDIA_TEMP_DIR)
            if entry.is_file(follow_symlinks=False)
        )
    except Exception:
        return 0


def get_uptime_str() -> str:
    """ระยะเวลาที่บอทออนไลน์ต่อเนื่อง (วัน ชม. นาที วินาที)."""
    delta = datetime.datetime.now(datetime.timezone.utc) - BOT_START_TIME
    days = delta.days
    hours, remainder = divmod(delta.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    parts = []
    if days:
        parts.append(f"{days} วัน")
    if hours:
        parts.append(f"{hours} ชม.")
    if minutes:
        parts.append(f"{minutes} นาที")
    parts.append(f"{seconds} วินาที")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Slash Commands
# ---------------------------------------------------------------------------

@bot.tree.command(name="set-mod-log", description="Set the moderation alert log channel for this server.")
@app_commands.describe(channel="The text channel where moderation alerts should be posted")
@app_commands.checks.has_permissions(administrator=True)
async def set_mod_log(interaction: discord.Interaction, channel: discord.TextChannel) -> None:
    """Configure the guild's mod-log channel after validating bot permissions."""
    await interaction.response.defer(ephemeral=True)
    guild = interaction.guild
    if not guild or not guild.me:
        await interaction.followup.send("❌ Cannot resolve server information.", ephemeral=True)
        return

    # Check bot permissions in that channel
    perms = channel.permissions_for(guild.me)
    missing = []
    if not perms.view_channel:
        missing.append("View Channel")
    if not perms.send_messages:
        missing.append("Send Messages")
    if not perms.embed_links:
        missing.append("Embed Links")

    if missing:
        missing_str = ", ".join(missing)
        await interaction.followup.send(
            f"❌ The bot is missing required permissions in {channel.mention}: **{missing_str}**.\n"
            f"Please grant these permissions in channel settings and try again.",
            ephemeral=True,
        )
        return

    await db_instance.set_mod_log_channel(guild.id, channel.id)
    await interaction.followup.send(
        f"✅ Moderation alert channel successfully set to {channel.mention}.\n"
        f"Moderation alerts with interactive 1-click action buttons will now appear there.",
        ephemeral=True,
    )


@bot.tree.command(name="unset-mod-log", description="Remove the configured mod-log channel.")
@app_commands.checks.has_permissions(administrator=True)
async def unset_mod_log(interaction: discord.Interaction) -> None:
    """Remove mod-log channel. Moderation continues writing to native Server Audit Logs."""
    await interaction.response.defer(ephemeral=True)
    if not interaction.guild:
        await interaction.followup.send("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์เท่านั้น", ephemeral=True)
        return
    await db_instance.set_mod_log_channel(interaction.guild.id, None)
    await interaction.followup.send(
        "✅ Mod-log channel has been unset.\n"
        "*(Note: Automated moderation actions will still be recorded in Discord's native Server Audit Log.)*",
        ephemeral=True,
    )


@bot.tree.command(name="set-timeouts", description="Configure progressive timeout durations for offenses.")
@app_commands.describe(
    first_offense_mins="Timeout duration in minutes for the 3rd offense (default: 10)",
    subsequent_offense_mins="Timeout duration in minutes for 4th+ offenses (default: 60)",
)
@app_commands.checks.has_permissions(administrator=True)
async def set_timeouts(
    interaction: discord.Interaction, first_offense_mins: int, subsequent_offense_mins: int
) -> None:
    """Set custom timeout durations for infractions."""
    await interaction.response.defer(ephemeral=True)
    if not interaction.guild:
        await interaction.followup.send("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์เท่านั้น", ephemeral=True)
        return

    if first_offense_mins <= 0 or subsequent_offense_mins <= 0:
        await interaction.followup.send("❌ Durations must be positive integers.", ephemeral=True)
        return

    if first_offense_mins > 40320 or subsequent_offense_mins > 40320:  # Discord 28-day max timeout
        await interaction.followup.send("❌ Durations cannot exceed 40,320 minutes (28 days).", ephemeral=True)
        return

    await db_instance.set_guild_timeouts(interaction.guild.id, first_offense_mins, subsequent_offense_mins)
    await interaction.followup.send(
        f"✅ Updated timeout durations for **{interaction.guild.name}**:\n"
        f"• **3rd Offense (First Timeout)**: `{first_offense_mins}` minutes\n"
        f"• **4th+ Offenses (Subsequent)**: `{subsequent_offense_mins}` minutes\n\n"
        f"*(Offenses 1 & 2 will continue receiving warning DMs without timeouts.)*",
        ephemeral=True,
    )


@bot.tree.command(name="set-thresholds", description="Adjust TypeSafe AI confidence thresholds.")
@app_commands.describe(
    tier1="Confidence threshold for Tier 1 high-confidence threats (default: 0.95)",
    tier2="Confidence threshold for Tier 2 medium-confidence threats (default: 0.70)",
)
@app_commands.checks.has_permissions(administrator=True)
async def set_thresholds(interaction: discord.Interaction, tier1: float, tier2: float) -> None:
    """Adjust Tier 1 and Tier 2 confidence sensitivity."""
    await interaction.response.defer(ephemeral=True)
    if not interaction.guild:
        await interaction.followup.send("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์เท่านั้น", ephemeral=True)
        return

    if not (0.0 < tier2 < tier1 <= 1.0):
        await interaction.followup.send("❌ Thresholds must satisfy: `0.0 < tier2 < tier1 <= 1.0`.", ephemeral=True)
        return

    await db_instance.set_guild_thresholds(interaction.guild.id, tier1, tier2)
    await interaction.followup.send(
        f"✅ Updated moderation thresholds for **{interaction.guild.name}**:\n"
        f"• **Tier 1 (High Threat)**: `{tier1:.2f}`\n"
        f"• **Tier 2 (Medium Threat)**: `{tier2:.2f}`",
        ephemeral=True,
    )


@bot.tree.command(name="user-offenses", description="View a member's complete infraction timeline and what they said.")
@app_commands.describe(user="The member whose offense history you want to inspect")
@app_commands.checks.has_permissions(moderate_members=True)
async def user_offenses(interaction: discord.Interaction, user: discord.Member) -> None:
    """Display user offense history with timestamps, message snippets, and resolution status."""
    await interaction.response.defer(ephemeral=True)
    if not interaction.guild:
        await interaction.followup.send("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์เท่านั้น", ephemeral=True)
        return

    offenses = await db_instance.get_user_offenses(interaction.guild.id, user.id, limit=10)
    if not offenses:
        await interaction.followup.send(f"✅ {user.mention} has no recorded moderation offenses in this server.", ephemeral=True)
        return

    active_count = sum(1 for o in offenses if o["status"] == "ACTIVE")
    pardoned_count = sum(1 for o in offenses if o["status"] == "PARDONED")

    body_lines = [
        f"## 📋 Infraction History — {user.display_name}",
        f"**Member**: {user.mention} (`{user.id}`)",
        f"**Active Infractions**: `{active_count}` | **Pardoned**: `{pardoned_count}`",
        f"*Showing the {len(offenses)} most recent offenses:*\n",
    ]

    for off in offenses:
        status_emoji = "🔴" if off["status"] == "ACTIVE" else ("🟢" if off["status"] == "PARDONED" else "⚫")
        created_str = off["created_at"]
        clean_msg = off["message_content"].replace("```", "")[:120]

        body_lines.append(
            f"### {status_emoji} Offense #{off['id']} • {off['action_taken']} [{off['status']}]\n"
            f"• **Channel**: <#{off['channel_id']}> | **Date**: `{created_str}`\n"
            f"• **Classification**: `{off['classification']}` (Conf: `{off['confidence']:.1%}`)\n"
            f"• **Content**: ```{clean_msg}```"
        )

    container = create_container(
        body="\n".join(body_lines),
        accent_color=0xFEE75C if active_count > 0 else 0x57F287,
        thumbnail_url=user.display_avatar.url if user.display_avatar else None,
        footer_text=f"Server: {interaction.guild.name} • Offenses Record",
    )

    await interaction.followup.send(view=create_container_view(container), ephemeral=True)


@bot.tree.command(name="pardon", description="Manually lift timeout and pardon a member's latest infraction.")
@app_commands.describe(user="The member to pardon")
@app_commands.checks.has_permissions(administrator=True)
async def pardon_user(interaction: discord.Interaction, user: discord.Member) -> None:
    """Manually pardon a user and store feedback in Jev AI memory."""
    await interaction.response.defer(ephemeral=True)
    if not interaction.guild:
        await interaction.followup.send("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์เท่านั้น", ephemeral=True)
        return

    offenses = await db_instance.get_user_offenses(interaction.guild.id, user.id, limit=5)
    active_offenses = [o for o in offenses if o["status"] == "ACTIVE"]

    if not active_offenses:
        await interaction.followup.send(f"ℹ️ {user.mention} does not have any active infractions to pardon.", ephemeral=True)
        return

    latest = active_offenses[0]

    # Lift timeout if active
    if user.is_timed_out():
        try:
            await user.timeout(None, reason=f"Manually pardoned by {interaction.user}")
        except Exception as exc:
            logger.warning("Could not lift timeout for %s: %s", user.id, exc)

    await db_instance.pardon_offense(latest["id"], interaction.user.id, notes="Manually pardoned via /pardon slash command")
    await interaction.followup.send(
        f"✅ **Pardoned Offense #{latest['id']} for {user.mention}.**\n"
        f"• Timeout lifted (if active).\n"
        f"• Infraction record marked as PARDONED.\n"
        f"• Precedent saved to Jev AI in-context memory for this server.",
        ephemeral=True,
    )


@bot.tree.command(name="export-feedback", description="Export moderation feedback data (for TypeSafe AI tuning).")
@app_commands.describe(file_format="Format for the exported dataset (json or csv)")
@app_commands.checks.has_permissions(administrator=True)
async def export_feedback(
    interaction: discord.Interaction, file_format: Literal["json", "csv"] = "json"
) -> None:
    """Export feedback records for evaluating and refining TypeSafe AI System One decision prompts."""
    await interaction.response.defer(ephemeral=True)
    if not interaction.guild:
        await interaction.followup.send("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์เท่านั้น", ephemeral=True)
        return

    records = await db_instance.get_feedback_records(interaction.guild.id, limit=500)
    if not records:
        await interaction.followup.send("ℹ️ No feedback records found for this server.", ephemeral=True)
        return

    if file_format == "json":
        data_str = json.dumps(records, indent=2)
        file_bytes = io.BytesIO(data_str.encode("utf-8"))
        filename = f"typesafe_feedback_guild_{interaction.guild.id}.json"
    else:
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
        file_bytes = io.BytesIO(output.getvalue().encode("utf-8"))
        filename = f"typesafe_feedback_guild_{interaction.guild.id}.csv"

    file_bytes.seek(0)
    discord_file = discord.File(fp=file_bytes, filename=filename)
    await interaction.followup.send(
        f"📁 Exported **{len(records)}** feedback record(s) for TypeSafe AI evaluation.",
        file=discord_file,
        ephemeral=True,
    )


@bot.tree.command(name="mod-config", description="View current server moderation settings and Jev AI status.")
@app_commands.checks.has_permissions(administrator=True)
async def mod_config(interaction: discord.Interaction) -> None:
    """View current guild settings and active false flag memory."""
    await interaction.response.defer(ephemeral=True)
    if not interaction.guild:
        await interaction.followup.send("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์เท่านั้น", ephemeral=True)
        return

    settings = await db_instance.get_guild_settings(interaction.guild.id)
    recent_flags = await db_instance.get_recent_false_flags(interaction.guild.id, limit=10)

    channel_mention = f"<#{settings.mod_log_channel_id}>" if settings.mod_log_channel_id else "*None (Server Audit Log only)*"

    body = (
        f"## ⚙️ Moderation Settings — {interaction.guild.name}\n\n"
        f"### 🛡️ Detection & Channels\n"
        f"• **Mod-Log Channel**: {channel_mention}\n"
        f"• **Tier 1 Threshold**: `{settings.tier1_threshold:.2f}`\n"
        f"• **Tier 2 Threshold**: `{settings.tier2_threshold:.2f}`\n\n"
        f"### ⏱️ Timeout Escalation\n"
        f"• **1st Timeout Duration**: `{settings.first_timeout_minutes}` mins (3rd Offense)\n"
        f"• **Subsequent Timeout**: `{settings.subsequent_timeout_minutes}` mins (4th+ Offenses)\n"
        f"• **Model Override**: `{settings.model_override or typesafe_client.model}`\n\n"
        f"### 🧠 Jev AI In-Context Memory\n"
        f"**{len(recent_flags)}** active safe precedent(s) currently guiding Jev evaluations in this server."
    )

    container = create_container(
        body=body,
        accent_color=0x5865F2,
        footer_text=f"Guild ID: {interaction.guild.id} • TypeSafe Configuration",
    )

    await interaction.followup.send(view=create_container_view(container), ephemeral=True)


@bot.tree.command(name="warnings", description="ดูจำนวนความผิดที่มีผลอยู่ของสมาชิก")
@app_commands.describe(member="สมาชิกที่ต้องการดูประวัติความผิด")
@app_commands.checks.has_permissions(administrator=True)
async def warnings_cmd(interaction: discord.Interaction, member: discord.Member) -> None:
    """แสดงจำนวนความผิดที่มีผลอยู่ (ACTIVE) ของสมาชิก."""
    await interaction.response.defer(ephemeral=True)
    if not interaction.guild:
        await interaction.followup.send("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์เท่านั้น", ephemeral=True)
        return

    offenses = await db_instance.get_user_offenses(interaction.guild.id, member.id, limit=10)
    active_offenses = [o for o in offenses if o["status"] == "ACTIVE"]

    if not active_offenses:
        await interaction.followup.send(
            f"✅ {member.mention} ไม่มีความผิดที่มีผลอยู่ในเซิร์ฟเวอร์นี้.",
            ephemeral=True,
        )
        return

    body = [
        f"## ⚠️ ความผิดที่มีผลอยู่ — {member.display_name}",
        f"**สมาชิก**: {member.mention} (`{member.id}`)",
        f"**จำนวนความผิดที่มีผลอยู่**: `{len(active_offenses)}`\n",
    ]

    for off in active_offenses[:5]:
        created_str = off["created_at"]
        clean_msg = off["message_content"].replace("```", "")[:100]
        body.append(
            f"• **Offense #{off['id']}** [{off['action_taken']}]\n"
            f"  • **ช่อง**: <#{off['channel_id']}> | **วันที่**: `{created_str}`\n"
            f"  • **การจำแนก**: `{off['classification']}` (Conf: `{off['confidence']:.1%}`)\n"
            f"  • **เนื้อหา**: ```{clean_msg}```\n"
        )

    if len(active_offenses) > 5:
        body.append(f"• และอีก `{len(active_offenses) - 5}` ความผิด...")

    await interaction.followup.send("\n".join(body), ephemeral=True)


# ---------------------------------------------------------------------------
# Phase 10 โหมดที่ 2: /scan-history — ตรวจข้อความย้อนหลังของห้อง (แอดมินเท่านั้น)
# ---------------------------------------------------------------------------

@bot.tree.command(name="scan-history", description="(แอดมิน) ตรวจข้อความย้อนหลังของห้อง — dry_run รายงานอย่างเดียว / delete ลบข้อความผิดกฎ")
@app_commands.describe(
    limit="จำนวนข้อความล่าสุดที่จะตรวจ (10-100)",
    mode="dry_run = รายงานอย่างเดียวไม่ลบ (ปลอดภัย) | delete = ลบข้อความผิดกฎ + แจ้ง mod-log",
    channel="ห้องที่ต้องการตรวจ (ค่าเริ่มต้น: ห้องปัจจุบัน)",
)
@app_commands.checks.has_permissions(manage_messages=True)
async def scan_history_command(
    interaction: discord.Interaction,
    limit: app_commands.Range[int, 10, 100] = 30,
    mode: Literal["dry_run", "delete"] = "dry_run",
    channel: Optional[discord.TextChannel] = None,
) -> None:
    """Phase 10: ตรวจข้อความย้อนหลังด้วยท่อตรวจจับเดิมทั้งหมด (retroactive pipeline).

    - โหมด dry_run (ค่าเริ่มต้น): ตรวจครบทุกด่านแล้วรายงานสรุปเท่านั้น —
      ไม่ลบข้อความ ไม่แจ้งเตือนในห้อง ไม่ส่ง DM ไม่สั่ง Timeout ไม่บวกแต้ม
    - โหมด delete: ลบข้อความที่ผิดกฎ + แจ้ง mod-log เท่านั้น (ห้าม Timeout /
      ห้ามตอบเตือนในห้องแชท / ห้ามบวกแต้มโทษสะสมย้อนหลัง)
    """
    # Defer ทันทีบรรทัดแรก — กัน Interaction Timeout ขณะสแกนนาน
    await interaction.response.defer(ephemeral=True)

    if not interaction.guild:
        await interaction.followup.send("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์เท่านั้น", ephemeral=True)
        return

    target_channel = channel or interaction.channel
    if not isinstance(target_channel, discord.TextChannel):
        await interaction.followup.send(
            "❌ สแกนได้เฉพาะห้องข้อความ (Text Channel) เท่านั้น", ephemeral=True
        )
        return

    # Per-Channel Active Scan Lock — ห้ามสแกนห้องเดียวกันซ้อนกันพร้อมกัน
    if target_channel.id in _ACTIVE_RETRO_SCANS:
        await interaction.followup.send(
            f"⏳ ห้อง {target_channel.mention} กำลังถูกสแกนอยู่แล้ว กรุณารอให้สแกนเสร็จก่อน "
            "(ระบบไม่อนุญาตให้รันสแกนซ้อนกันในห้องเดียวกัน)",
            ephemeral=True,
        )
        return
    _ACTIVE_RETRO_SCANS.add(target_channel.id)

    try:
        checked = 0
        skipped_prefilter = 0
        flagged_count = 0
        deleted_count = 0
        flagged_items: list = []

        try:
            async for msg in target_channel.history(limit=limit, oldest_first=False):
                if msg.author.bot:
                    continue
                checked += 1
                scan_result: dict = {}
                try:
                    await moderator.handle_message(
                        msg,
                        retroactive=True,
                        dry_run=(mode == "dry_run"),
                        scan_result=scan_result,
                    )
                except Exception as exc:
                    logger.exception(
                        "scan-history: handle_message failed for message %s: %s", msg.id, exc
                    )
                    scan_result = {}

                if scan_result.get("prefiltered"):
                    skipped_prefilter += 1
                else:
                    # หน่วงเวลาเฉพาะข้อความที่ผ่านด่าน AI/D1 — กันชน 28 RPM ของ D1
                    await _pace_retroactive_scan(scan_result)

                if scan_result.get("flagged"):
                    flagged_count += 1
                    if scan_result.get("deleted"):
                        deleted_count += 1
                    flagged_items.append(
                        {
                            "jump_url": msg.jump_url,
                            "choice": scan_result.get("choice", "n/a"),
                            "tier": scan_result.get("tier", "n/a"),
                        }
                    )
        except discord.Forbidden:
            await interaction.followup.send(
                f"❌ บอทไม่มีสิทธิ์อ่านประวัติข้อความในห้อง {target_channel.mention} "
                "(ต้องการสิทธิ์ View Channel + Read Message History)",
                ephemeral=True,
            )
            return

        report = _build_scan_history_report(
            target_channel.name,
            mode,
            checked,
            skipped_prefilter,
            flagged_count,
            deleted_count,
            flagged_items,
        )
        await interaction.followup.send(report, ephemeral=True)
    finally:
        # ปลดล็อกเสมอ ไม่ว่าสแกนจะสำเร็จหรือพัง
        _ACTIVE_RETRO_SCANS.discard(target_channel.id)


@bot.tree.command(name="clear-warnings", description="ล้างความผิดทั้งหมดของสมาชิก")
@app_commands.describe(member="สมาชิกที่ต้องการล้างความผิด")
@app_commands.checks.has_permissions(administrator=True)
async def clear_warnings_cmd(interaction: discord.Interaction, member: discord.Member) -> None:
    """ล้างความผิด ACTIVE ทั้งหมดของสมาชิกและปลด timeout."""
    await interaction.response.defer(ephemeral=True)
    if not interaction.guild:
        await interaction.followup.send("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์เท่านั้น", ephemeral=True)
        return

    offenses = await db_instance.get_user_offenses(interaction.guild.id, member.id, limit=50)
    active_offenses = [o for o in offenses if o["status"] == "ACTIVE"]

    if not active_offenses:
        await interaction.followup.send(
            f"ℹ️ {member.mention} ไม่มีความผิดที่มีผลอยู่ให้ล้าง.",
            ephemeral=True,
        )
        return

    # Lift timeout if active
    if member.is_timed_out():
        try:
            await member.timeout(None, reason=f"ล้างความผิดโดย {interaction.user}")
        except Exception as exc:
            logger.warning("Could not lift timeout for %s: %s", member.id, exc)

    # Mark all active offenses as CLEARED
    cleared_count = 0
    async with aiosqlite.connect(db_instance.db_path) as db:
        for off in active_offenses:
            await db.execute(
                "UPDATE user_offenses SET status = 'CLEARED' WHERE id = ? AND status = 'ACTIVE';",
                (off["id"],),
            )
            cleared_count += 1
        await db.commit()

    await interaction.followup.send(
        f"✅ ล้างความผิด `{cleared_count}` รายการสำหรับ {member.mention} เรียบร้อยแล้ว\n"
        f"• ปลด timeout (ถ้ามี)\n"
        f"• เปลี่ยนสถานะความผิดทั้งหมดเป็น CLEARED.",
        ephemeral=True,
    )


@bot.tree.command(name="ignore-channel", description="เพิ่ม/ลบ/ดูรายการห้องยกเว้นการตรวจสอบ")
@app_commands.describe(action="การดำเนินการ: add/remove/list", channel="ห้องที่ต้องการเพิ่มหรือลบ (สำหรับ add/remove)")
@app_commands.checks.has_permissions(administrator=True)
async def ignore_channel_cmd(
    interaction: discord.Interaction,
    action: str,
    channel: Optional[discord.TextChannel] = None,
) -> None:
    """จัดการรายการห้องยกเว้นการตรวจสอบ (เฉพาะแอดมิน)."""
    await interaction.response.defer(ephemeral=True)
    if not interaction.guild:
        await interaction.followup.send("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์เท่านั้น", ephemeral=True)
        return

    action = action.lower().strip()
    guild_id = interaction.guild.id

    if action == "list":
        channels = await db_instance.get_ignored_channels(guild_id)
        env_channels = {
            int(c.strip()) for c in _config.IGNORED_CHANNEL_IDS.split(",") if c.strip()
        }
        all_channels = env_channels | set(channels)

        if not all_channels:
            await interaction.followup.send(
                "ℹ️ ไม่มีห้องใดถูกตั้งให้ยกเว้นการตรวจสอบ.",
                ephemeral=True,
            )
            return

        channel_mentions = []
        for ch_id in all_channels:
            ch = interaction.guild.get_channel(ch_id)
            if ch:
                channel_mentions.append(f"• <#{ch_id}> ({ch.name})")
            else:
                channel_mentions.append(f"• <#{ch_id}> (ไม่พบห้อง)")

        await interaction.followup.send(
            f"## 🚫 ห้องที่ยกเว้นการตรวจสอบ\n\n" + "\n".join(channel_mentions),
            ephemeral=True,
        )
        return

    if action not in ("add", "remove"):
        await interaction.followup.send(
            "❌ การดำเนินการต้องเป็น add, remove หรือ list",
            ephemeral=True,
        )
        return

    if channel is None:
        await interaction.followup.send(
            "❌ กรุณาระบุห้องสำหรับการดำเนินการนี้",
            ephemeral=True,
        )
        return

    if action == "add":
        success = await db_instance.add_ignored_channel(guild_id, channel.id)
        if success:
            await reload_db_channel_config(guild_id)
            await interaction.followup.send(
                f"✅ เพิ่มห้อง {channel.mention} ใส่ในรายการยกเว้นการตรวจสอบแล้ว.",
                ephemeral=True,
            )
        else:
            await interaction.followup.send(
                f"ℹ️ ห้อง {channel.mention} อยู่ในรายการยกเว้นแล้ว.",
                ephemeral=True,
            )
    elif action == "remove":
        success = await db_instance.remove_ignored_channel(guild_id, channel.id)
        if success:
            await reload_db_channel_config(guild_id)
            await interaction.followup.send(
                f"✅ ลบห้อง {channel.mention} ออกจากรายการยกเว้นการตรวจสอบแล้ว.",
                ephemeral=True,
            )
        else:
            await interaction.followup.send(
                f"ℹ️ ห้อง {channel.mention} ไม่อยู่ในรายการยกเว้น.",
                ephemeral=True,
            )


@bot.tree.command(name="block-domain", description="เพิ่ม/ลบ/ดูรายการโดเมนต้องห้าม")
@app_commands.describe(action="การดำเนินการ: add/remove/list", domain="โดเมนที่ต้องการเพิ่มหรือลบ (สำหรับ add/remove)")
@app_commands.checks.has_permissions(administrator=True)
async def block_domain_cmd(
    interaction: discord.Interaction,
    action: str,
    domain: Optional[str] = None,
) -> None:
    """จัดการรายการโดเมนต้องห้าม (เฉพาะแอดมิน)."""
    await interaction.response.defer(ephemeral=True)
    if not interaction.guild:
        await interaction.followup.send("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์เท่านั้น", ephemeral=True)
        return

    action = action.lower().strip()
    guild_id = interaction.guild.id

    if action == "list":
        db_domains = await db_instance.get_blocked_domains(guild_id)
        env_domains = {
            d.strip().lower() for d in _config.BLOCKED_DOMAINS.split(",") if d.strip()
        }
        all_domains = env_domains | set(db_domains)

        if not all_domains:
            await interaction.followup.send(
                "ℹ️ ไม่มีโดเมนใดถูกตั้งให้เป็นโดเมนต้องห้าม.",
                ephemeral=True,
            )
            return

        domain_list = "\n".join(f"• `{d}`" for d in sorted(all_domains))
        await interaction.followup.send(
            f"## 🚫 โดเมนต้องห้าม\n\n{domain_list}",
            ephemeral=True,
        )
        return

    if action not in ("add", "remove"):
        await interaction.followup.send(
            "❌ การดำเนินการต้องเป็น add, remove หรือ list",
            ephemeral=True,
        )
        return

    if not domain:
        await interaction.followup.send(
            "❌ กรุณาระบุโดเมนสำหรับการดำเนินการนี้",
            ephemeral=True,
        )
        return

    domain = domain.strip().lower()

    if action == "add":
        success = await db_instance.add_blocked_domain(guild_id, domain)
        if success:
            await reload_db_channel_config(guild_id)
            await interaction.followup.send(
                f"✅ เพิ่มโดเมน `{domain}` ใส่ในรายการต้องห้ามแล้ว.",
                ephemeral=True,
            )
        else:
            await interaction.followup.send(
                f"ℹ️ โดเมน `{domain}` อยู่ในรายการต้องห้ามแล้ว.",
                ephemeral=True,
            )
    elif action == "remove":
        success = await db_instance.remove_blocked_domain(guild_id, domain)
        if success:
            await reload_db_channel_config(guild_id)
            await interaction.followup.send(
                f"✅ ลบโดเมน `{domain}` ออกจากรายการต้องห้ามแล้ว.",
                ephemeral=True,
            )
        else:
            await interaction.followup.send(
                f"ℹ️ โดเมน `{domain}` ไม่อยู่ในรายการต้องห้าม.",
                ephemeral=True,
            )


@bot.tree.command(
    name="profile",
    description="Build an AI behavioral dossier for a member (Noobness, Spam, Scam, Toxicity).",
)
@app_commands.describe(
    user="The member whose behavioral profile you want to inspect",
    message_count="Number of recent messages to analyze (10 to 100, default: 25)",
    channel="Optional specific channel to scrape if local cache is insufficient",
)
@app_commands.checks.has_permissions(moderate_members=True)
async def profile_user(
    interaction: discord.Interaction,
    user: discord.Member,
    message_count: app_commands.Range[int, 10, 100] = 25,
    channel: Optional[discord.TextChannel] = None,
) -> None:
    """Generate an AI behavioral profile for a member using local cache or targeted channel scrape."""
    # Ephemeral deferral as the very first line — avoids 10062 Unknown Interaction
    await interaction.response.defer(ephemeral=True)
    if not interaction.guild:
        await interaction.followup.send("❌ This command can only be used in a server.", ephemeral=True)
        return

    guild_id = interaction.guild.id
    settings = await db_instance.get_guild_settings(guild_id)
    prior_offenses = await db_instance.get_user_offenses(guild_id, user.id, limit=10)

    # 1. If a specific channel was explicitly provided, scrape it directly and backfill
    if channel:
        perms = channel.permissions_for(interaction.guild.me)
        if not perms.read_message_history or not perms.view_channel:
            await interaction.followup.send(
                f"❌ The bot lacks `Read Message History` permission in {channel.mention}.",
                ephemeral=True,
            )
            return

        await scrape_channel_history(
            channel=channel,
            target_user_id=user.id,
            count=message_count,
            max_scan=300,
            db=db_instance,
        )

    # 2. Retrieve messages from local database
    messages = await db_instance.get_user_recent_messages(guild_id, user.id, limit=message_count)

    # 3. If no messages exist in DB, offer interactive channel dropdown fallback
    if not messages:
        fallback_view = ChannelSelectFallbackView(
            target_member=user,
            requested_count=message_count,
            client=typesafe_client,
            db=db_instance,
            existing_cached_count=0,
        )
        await interaction.followup.send(
            f"ℹ️ **No cached messages found for {user.mention}** in local database.\n"
            f"Please select a channel from the dropdown below where {user.display_name} has been active to fetch their history:",
            view=fallback_view,
            ephemeral=True,
        )
        return

    # 4. Generate AI profile (respect ENABLE_PROFILER switch to save API cost)
    if not ENABLE_PROFILER:
        await interaction.followup.send(
            "ℹ️ **ระบบ Profiler ปิดอยู่** (`ENABLE_PROFILER=false`) — "
            "ไม่สามารถเรียก AI สร้างโปรไฟล์ผู้ใช้ได้ในขณะนี้ "
            "หากต้องการเปิดใช้งาน โปรดตั้ง `ENABLE_PROFILER=true` ใน `.env` แล้วรีสตาร์ทบอท",
            ephemeral=True,
        )
        return

    profile_model = settings.model_override
    if not profile_model or profile_model == "jev-latest":
        profile_model = typesafe_client.model
    profile = await evaluate_user_profile(
        client=typesafe_client,
        member=user,
        messages=messages,
        prior_offenses=prior_offenses,
        model=profile_model,
    )

    report_view = ProfileReportView(
        profile=profile,
        target_member=user,
        client=typesafe_client,
        guild=interaction.guild,
        db=db_instance,
        requested_count=message_count,
    )

    notice = None
    if len(messages) < message_count and not channel:
        notice = f"-# *(Note: Found only `{len(messages)}/{message_count}` messages in local cache. Use 'Scan Another Channel' below to pull more.)*"

    report_view = ProfileReportView(
        profile=profile,
        target_member=user,
        client=typesafe_client,
        guild=interaction.guild,
        db=db_instance,
        requested_count=message_count,
        notice=notice,
    )

    await interaction.followup.send(
        view=report_view,
        ephemeral=True,
    )


@bot.tree.context_menu(name="Generate AI Profile")
@app_commands.checks.has_permissions(moderate_members=True)
async def profile_user_context(interaction: discord.Interaction, user: discord.Member) -> None:
    """Right-click context menu shortcut to generate an AI profile for a member."""
    await interaction.response.defer(ephemeral=True)
    if not interaction.guild:
        await interaction.followup.send("❌ This action can only be used in a server.", ephemeral=True)
        return

    guild_id = interaction.guild.id
    settings = await db_instance.get_guild_settings(guild_id)
    prior_offenses = await db_instance.get_user_offenses(guild_id, user.id, limit=10)
    profile_model = settings.model_override
    if not profile_model or profile_model == "jev-latest":
        profile_model = typesafe_client.model
    messages = await db_instance.get_user_recent_messages(guild_id, user.id, limit=25)

    if not messages:
        fallback_view = ChannelSelectFallbackView(
            target_member=user,
            requested_count=25,
            client=typesafe_client,
            db=db_instance,
            existing_cached_count=0,
        )
        await interaction.followup.send(
            f"ℹ️ **No cached messages found for {user.mention}** in local database.\n"
            f"Please select a channel below to fetch their history:",
            view=fallback_view,
            ephemeral=True,
        )
        return

    if not ENABLE_PROFILER:
        await interaction.followup.send(
            "ℹ️ **ระบบ Profiler ปิดอยู่** (`ENABLE_PROFILER=false`) — "
            "ไม่สามารถเรียก AI สร้างโปรไฟล์ผู้ใช้ได้ในขณะนี้ "
            "หากต้องการเปิดใช้งาน โปรดตั้ง `ENABLE_PROFILER=true` ใน `.env` แล้วรีสตาร์ทบอท",
            ephemeral=True,
        )
        return

    profile = await evaluate_user_profile(
        client=typesafe_client,
        member=user,
        messages=messages,
        prior_offenses=prior_offenses,
        model=profile_model,
    )

    report_view = ProfileReportView(
        profile=profile,
        target_member=user,
        client=typesafe_client,
        guild=interaction.guild,
        db=db_instance,
        requested_count=25,
    )

    await interaction.followup.send(view=report_view, ephemeral=True)


@bot.tree.command(name="update", description="ตรวจสอบอัปเดตและรีสตาร์ทบอทจาก GitHub (แอดมินเท่านั้น)")
@app_commands.checks.has_permissions(administrator=True)
async def update_command(interaction: discord.Interaction) -> None:
    """ตรวจสอบอัปเดตจาก GitHub และรีสตาร์ทบอทหากมีเวอร์ชันใหม่"""
    await interaction.response.defer(ephemeral=True)
    if not interaction.guild:
        await interaction.followup.send("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์เท่านั้น", ephemeral=True)
        return

    import hashlib
    import os
    from urllib.request import Request, urlopen
    from urllib.error import URLError, HTTPError

    repo = os.environ.get("AUTO_UPDATE_REPO", "oomplay/Jev-Moderation-Bot")
    branch = os.environ.get("AUTO_UPDATE_BRANCH", "main")
    version_sha_file = ".version_sha"

    # อ่าน SHA ปัจจุบันจากไฟล์ .version_sha
    local_sha = None
    try:
        with open(version_sha_file, "r", encoding="utf-8") as f:
            local_sha = f.read().strip()
    except (OSError, IOError):
        pass

    # เช็ก SHA ล่าสุดจาก GitHub
    url = f"https://api.github.com/repos/{repo}/commits/{branch}"
    req = Request(url, headers={"User-Agent": "jev-moderation-bot-updater"})
    try:
        with urlopen(req, timeout=5) as resp:
            import json

            data = json.loads(resp.read().decode("utf-8"))
            remote_sha = data.get("sha")
    except (URLError, HTTPError, OSError, ImportError, ValueError, KeyError) as exc:
        await interaction.followup.send(
            f"⚠️ ไม่สามารถเช็กอัปเดตจาก GitHub ได้: {exc}\n"
            f"SHA ปัจจุบัน: `{local_sha[:7] if local_sha else 'ไม่มี'}`",
            ephemeral=True,
        )
        return

    if remote_sha == local_sha:
        await interaction.followup.send(
            f"✅ บอทใช้อัปเดตล่าสุดอยู่แล้ว ({remote_sha[:7]})",
            ephemeral=True,
        )
        return

    # มีเวอร์ชันใหม่ → รีสตาร์ทด้วย main-rolling_update.py
    await interaction.followup.send(
        f"🔄 พบอัปเดตใหม่ ({remote_sha[:7]}) กำลังรีสตาร์ทบอทเพื่อดึงอัปเดต...",
        ephemeral=True,
    )

    # Cleanup before execv: close httpx client, release DB connection, remove temp files
    try:
        await typesafe_client.close()
        logger.info("httpx.AsyncClient closed before update.")
    except Exception as exc:
        logger.warning("Error closing httpx client before update: %s", exc)

    try:
        await db_instance.close()
        logger.info("Database connection closed before update.")
    except Exception as exc:
        logger.warning("Error closing database before update: %s", exc)

    try:
        import shutil
        shutil.rmtree(config.MEDIA_TEMP_DIR, ignore_errors=True)
        logger.info("Media temp directory cleaned before update.")
    except Exception as exc:
        logger.warning("Error cleaning media temp directory before update: %s", exc)

    try:
        await bot.close()
    except Exception as exc:
        logger.warning(f"Error closing bot during update: {exc}")

    os.execv(sys.executable, [sys.executable, "main-rolling_update.py"])


@bot.tree.command(name="help", description="List all available moderation and administration commands.")
@app_commands.checks.has_permissions(moderate_members=True)
async def help_command(interaction: discord.Interaction) -> None:
    """Show available bot commands and descriptions for staff."""
    await interaction.response.defer(ephemeral=True)
    if not interaction.guild:
        await interaction.followup.send("This command can only be used in a server.", ephemeral=True)
        return

    body = (
        "## 🛡️ Moderation Commands Reference\n"
        "Available commands for server moderators and administrators:\n\n"
        "### 👥 Member Intelligence\n"
        "• `/profile` — Build an AI behavioral profile from recent messages.\n"
        "• `/user-offenses` — View a member's past infraction timeline.\n\n"
        "### ⚖️ Moderation Actions\n"
        "• `/pardon` — Lift timeout and pardon a member's latest infraction.\n\n"
        "### ⚙️ Configuration (Administrator)\n"
        "• `/set-mod-log` — Set the channel for moderation alerts.\n"
        "• `/unset-mod-log` — Remove the moderation alert channel.\n"
        "• `/set-timeouts` — Configure timeout durations for offenses.\n"
        "• `/set-thresholds` — Adjust AI detection sensitivity.\n"
        "• `/mod-config` — View current server moderation settings.\n"
        "• `/export-feedback` — Export false flags and threat logs.\n\n"
        "### ⚡ Shortcuts\n"
        "• Right-click user -> **Apps** -> **Generate AI Profile**"
    )

    container = create_container(
        body=body,
        accent_color=0x5865F2,
        footer_text="Jev Moderation Bot • Staff Reference Guide",
    )

    await interaction.followup.send(view=create_container_view(container), ephemeral=True)


@bot.tree.command(name="htop", description="ดูสถานะการใช้ทรัพยากรของบอท (RAM, Disk, Uptime, Ping)")
@app_commands.checks.has_permissions(administrator=True)
async def htop_cmd(interaction: discord.Interaction) -> None:
    """แสดงสถานะการใช้ทรัพยากรของบอท (RAM, Disk, Uptime, Ping) — เฉพาะแอดมิน."""
    await interaction.response.defer(ephemeral=True)
    if not interaction.guild:
        await interaction.followup.send("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์เท่านั้น", ephemeral=True)
        return

    ram_mb = get_ram_usage_mb()
    disk_gb = await get_disk_usage_gb()
    db_size_mb = get_db_size_mb()
    temp_count = count_temp_files()
    uptime_str = get_uptime_str()
    try:
        _latency = float(bot.latency)
        ping_ms = 0 if _latency != _latency else round(_latency * 1000)
    except Exception as exc:
        logger.warning("Error reading bot latency: %s", exc)
        ping_ms = 0

    embed = discord.Embed(
        title="🖥️ Bot Resource Status (htop)",
        color=0x5865F2,
        timestamp=datetime.datetime.now(datetime.timezone.utc),
    )
    embed.add_field(name="🧠 RAM Usage", value=f"`{ram_mb:.1f} MB`", inline=True)
    embed.add_field(name="💾 Disk Usage", value=f"`{disk_gb:.2f} GB`", inline=True)
    embed.add_field(
        name="🗄️ Database",
        value=f"`{db_size_mb:.2f} MB` (`{config.DATABASE_PATH}`)",
        inline=True,
    )
    embed.add_field(
        name="📁 Temp Files", value=f"`{temp_count}` ไฟล์ใน `.media_tmp/`", inline=True
    )
    embed.add_field(name="⏱️ Uptime", value=f"`{uptime_str}`", inline=True)
    embed.add_field(name="🏓 WebSocket Ping", value=f"`{ping_ms} ms`", inline=True)
    embed.set_footer(text=f"Jev Moderation Bot • {interaction.guild.name}")

    await interaction.followup.send(embed=embed, ephemeral=True)


@bot.tree.error
async def on_app_command_error(interaction: discord.Interaction, error: app_commands.AppCommandError) -> None:
    """Handle application command permission errors gracefully."""
    if isinstance(error, app_commands.MissingPermissions):
        perms = ", ".join(error.missing_permissions)
        try:
            if not interaction.response.is_done():
                await interaction.response.send_message(
                    f"❌ You do not have the required permissions (`{perms}`) to use this command.",
                    ephemeral=True,
                )
            else:
                await interaction.followup.send(
                    f"❌ You do not have the required permissions (`{perms}`) to use this command.",
                    ephemeral=True,
                )
        except (discord.NotFound, discord.HTTPException):
            pass
        return

    logger.error("Command error in %s: %s", interaction.command.name if interaction.command else "unknown", error)
    try:
        if not interaction.response.is_done():
            await interaction.response.send_message(
                f"❌ An error occurred while executing the command: {error}", ephemeral=True
            )
        else:
            await interaction.followup.send(
                f"❌ An error occurred while executing the command: {error}", ephemeral=True
            )
    except (discord.NotFound, discord.HTTPException):
        pass


def main() -> None:
    """Main startup script."""
    if not config.DISCORD_TOKEN:
        logger.error("DISCORD_TOKEN environment variable is not set. Please update .env.")
        sys.exit(1)
    if not config.TYPESAFE_API_KEY:
        logger.warning("TYPESAFE_API_KEY is not set. TypeSafe AI evaluations will fail unless set.")

    try:
        bot.run(config.DISCORD_TOKEN)
    except KeyboardInterrupt:
        logger.info("Received KeyboardInterrupt — initiating clean shutdown...")
        import asyncio as _asyncio
        try:
            _asyncio.get_event_loop().run_until_complete(bot.close())
        except Exception as exc:
            logger.warning("Error during clean shutdown: %s", exc)


if __name__ == "__main__":
    main()
