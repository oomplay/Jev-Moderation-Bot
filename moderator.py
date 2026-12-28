"""Moderation engine for the Discord bot using TypeSafe AI (Jev System One).

Handles:
1. Context extraction & dynamic false-flag in-context learning injection.
2. 4-Stage Progressive Escalation (Offense 1-2: Warning DMs, Offense 3: 10m Timeout, Offense 4+: 1h Timeout).
3. Dual audit logging: native Discord Server Audit Logs + dedicated #mod-log channel.
4. Interactive Admin-only Discord UI views with two-step ephemeral confirmation (Pardon & Ban).
"""

from __future__ import annotations

import asyncio
import datetime
import logging
import re
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
from media_utils import extract_media_from_message

import discord
from discord import ui

from config import (
    APPEAL_COOLDOWN_SECONDS,
    APPEAL_ENABLED,
    ENABLE_PROFILER,
    ENABLE_NSFW_DETECTION,
    MAX_VIDEO_SIZE_MB,
    MEDIA_TEMP_DIR,
    NSFW_THRESHOLD,
    NSFW_SEVERE_THRESHOLD,
    NSFW_GRAY_ZONE_LOW,
    NSFL_SUGGESTIVE_THRESHOLD,
    NSFL_SEVERE_THRESHOLD,
    OFFENSE_DECAY_DAYS,
    STICKER_MODERATION_ENABLED,
    VIDEO_SAMPLE_FRAMES,
    VISION_GROSS_CHECK_ENABLED,
    VISION_API_MODEL,
    VISION_MAX_IMAGE_DIM,
)
import config as _config
from database import Database, GuildSettings, db_instance
from media_utils import (
    extract_media_from_message,
    extract_video_from_message,
    extract_sticker_names,
    _init_media_temp_dir,
    download_image_bytes,
    _image_bytes_to_thumbnail_data_uri,
)
from unicode_sanitizer import (
    hostname_variants,
    normalize_text,
    normalized_hash_key,
)
from views import AppealSubmitButton
from typesafe import (
    AsyncTypeSafe,
    Choice,
    Noul,
    TypeSafeError,
    TypeSafeEvaluationResponse,
    build_emergency_fallback_response,
    build_response_from_d1,
    sanitize_exception_message,
)
from d1_gatekeeper import D1Verdict, get_gatekeeper
from container import create_container, create_container_view

logger = logging.getLogger("moderator")

# ---------------------------------------------------------------------------
# Mid-Air Deduplication: per-message asyncio.Lock + LRU of punished message IDs
# Prevents on_message and on_message_edit from punishing the same message twice.
# ---------------------------------------------------------------------------
_message_locks: "dict[int, asyncio.Lock]" = {}
_message_locks_guard = asyncio.Lock()
_MESSAGE_LOCKS_MAX = 2000
_PUNISHED_MESSAGE_LRU: "OrderedDict[int, None]" = OrderedDict()
_PUNISHED_MESSAGE_MAX = 512
_punished_lru_guard = asyncio.Lock()


async def _get_message_lock(message_id: int) -> asyncio.Lock:
    async with _message_locks_guard:
        lock = _message_locks.get(message_id)
        if lock is None:
            lock = asyncio.Lock()
            _message_locks[message_id] = lock
        return lock


async def _prune_message_locks() -> None:
    """Prune old message locks while skipping currently locked ones.
    
    Prevents unbounded memory growth when bot runs 24/7 for months.
    Skips locks where lock.locked() is True to avoid breaking in-flight operations.
    """
    async with _message_locks_guard:
        if len(_message_locks) <= _MESSAGE_LOCKS_MAX:
            return
        to_remove: "list[int]" = []
        for mid, lock in _message_locks.items():
            if not lock.locked():
                to_remove.append(mid)
                if len(_message_locks) - len(to_remove) <= _MESSAGE_LOCKS_MAX // 2:
                    break
        for mid in to_remove:
            _message_locks.pop(mid, None)


async def _is_message_punished(message_id: int) -> bool:
    async with _punished_lru_guard:
        return message_id in _PUNISHED_MESSAGE_LRU


async def _mark_message_punished(message_id: int) -> None:
    async with _punished_lru_guard:
        _PUNISHED_MESSAGE_LRU[message_id] = None
        _PUNISHED_MESSAGE_LRU.move_to_end(message_id)
        if len(_PUNISHED_MESSAGE_LRU) > _PUNISHED_MESSAGE_MAX:
            _PUNISHED_MESSAGE_LRU.popitem(last=False)

# ---------------------------------------------------------------------------
# Local Pre-filter: short safe messages that never need API call (saves quota)
# ---------------------------------------------------------------------------
_SAFE_SHORT_WORDS = {
    "ครับ", "ค่ะ", "คะ", "นะ", "จ้ะ", "จ้า", "เจ้า",
    "ok", "okay", "โอเค", "โอเคจ้า", "โอเคครับ", "โอเคค่ะ",
    "ขอบคุณ", "ขอบใจ", "ขอบคุณครับ", "ขอบคุณค่ะ",
    "สวัสดี", "สวัสดีครับ", "สวัสดีค่ะ",
    "ใช่", "ไม่ใช่", "ดี", "เยี่ยม", "เยี่ยมมาก",
    "ฮา", "ฮ่า", "555", "5555", "55555", "ฮ่าๆ", "ฮ่าๆๆ",
    "อืม", "อือ", "อ้าว", "อะไรนะ", "จริงเหรอ",
}

# Regex: only digits (with optional +)
_DIGITS_ONLY_RE = re.compile(r"^[\d\s\+\-,\.]+$")

# Regex: extract URLs from message content (http/https)
_URL_RE = re.compile(r"https?://[^\s<>\"]+", re.IGNORECASE)

# Discord invite patterns
_DISCORD_INVITE_RE = re.compile(
    r"https?://(?:www\.)?(?:discord\.gg|discord\.com/invite|discordapp\.com/invite)/[A-Za-z0-9\-]+",
    re.IGNORECASE,
)

# Build blocked domain set from BLOCKED_DOMAINS config (comma-separated)
# Rebuilt dynamically in _extract_blocked_url to allow runtime config changes
_BLOCKED_DOMAIN_SET: set[str] = set()

# Per-guild DB-backed ignored channels (union with .env IGNORED_CHANNEL_IDS)
_DB_IGNORED_CHANNELS: "dict[int, set[int]]" = {}

# Per-guild DB-backed blocked domains (union with .env BLOCKED_DOMAINS)
_DB_BLOCKED_DOMAINS: "dict[int, set[str]]" = {}

# Channel IDs whose messages are completely skipped from moderation
_IGNORED_CHANNEL_SET: set[int] = set()

# Channel IDs where Discord invite links are allowed
_INVITE_ALLOWED_CHANNEL_SET: set[int] = set()

# Message IDs already passed through anti-flood check (prevents double-counting
# when handle_message is re-invoked via on_message_edit delayed embed preview).
_FLOOD_ALREADY_CHECKED: "set[int]" = set()
_FLOOD_CHECKED_MAX = 1024


def _load_channel_config() -> None:
    """Load IGNORED_CHANNEL_IDS and INVITE_ALLOWED_CHANNEL_IDS from config into module sets.

    Called at module import and can be re-called to refresh config changes.
    """
    _IGNORED_CHANNEL_SET.clear()
    _INVITE_ALLOWED_CHANNEL_SET.clear()
    for raw in _config.IGNORED_CHANNEL_IDS.split(","):
        raw = raw.strip()
        if raw:
            try:
                _IGNORED_CHANNEL_SET.add(int(raw))
            except ValueError:
                logger.warning("Invalid channel ID in IGNORED_CHANNEL_IDS: %r", raw)
    for raw in _config.INVITE_ALLOWED_CHANNEL_IDS.split(","):
        raw = raw.strip()
        if raw:
            try:
                _INVITE_ALLOWED_CHANNEL_SET.add(int(raw))
            except ValueError:
                logger.warning("Invalid channel ID in INVITE_ALLOWED_CHANNEL_IDS: %r", raw)


async def load_db_ignored_channels(guild_id: int) -> None:
    """โหลดรายการห้องยกเว้นจากฐานข้อมูลต่อท้ายชุดในหน่วยความจำ (Union กับค่าจาก .env)."""
    try:
        channels = await db_instance.get_ignored_channels(guild_id)
        if channels:
            _DB_IGNORED_CHANNELS.setdefault(guild_id, set()).update(channels)
    except Exception as exc:
        logger.warning("Failed to load DB ignored channels for guild %s: %s", guild_id, exc)


async def load_db_blocked_domains(guild_id: int) -> None:
    """โหลดรายการโดเมนต้องห้ามจากฐานข้อมูลต่อท้ายชุดในหน่วยความจำ (Union กับค่าจาก .env)."""
    try:
        domains = await db_instance.get_blocked_domains(guild_id)
        if domains:
            _DB_BLOCKED_DOMAINS.setdefault(guild_id, set()).update(domains)
    except Exception as exc:
        logger.warning("Failed to load DB blocked domains for guild %s: %s", guild_id, exc)


async def reload_db_channel_config(guild_id: int) -> None:
    """รีโหลดค่าจากฐานข้อมูลสำหรับเซิร์ฟเวอร์นี้ (ใช้หลังจากมีการเปลี่ยนแปลงผ่าน Slash Command)."""
    _DB_IGNORED_CHANNELS.pop(guild_id, None)
    _DB_BLOCKED_DOMAINS.pop(guild_id, None)
    await load_db_ignored_channels(guild_id)
    await load_db_blocked_domains(guild_id)


# Load channel config at module import time
_load_channel_config()


# ---------------------------------------------------------------------------
# Local Anti-Flood & Mention Guard state (LRU-bounded to prevent memory leak)
# ---------------------------------------------------------------------------
_FLOOD_USER_TIMESTAMPS: "dict[int, list[float]]" = {}
_FLOOD_USER_CONTENT: "dict[int, list[tuple[float, str]]]" = {}
_FLOOD_BURST_LAST_OFFENSE: "dict[int, float]" = {}
_GUILD_INVITES_TTL_CACHE: "dict[int, tuple[set[str], float]]" = {}
_GUILD_INVITES_TTL_SECONDS = 300
_FLOOD_MAX_USERS = 5000
_GUILD_INVITES_MAX = 500


def _flood_prune_if_needed() -> None:
    """Prune empty user keys and enforce max user cap (2000) for flood dicts.
    
    Called after filtering old timestamps to remove keys with no remaining data.
    Also enforces a hard cap of 2000 users to prevent memory bloat.
    """
    # Step 1: Remove empty user keys from all three flood dicts
    empty_keys = [
        uid for uid, ts_list in _FLOOD_USER_TIMESTAMPS.items()
        if not ts_list
    ]
    for uid in empty_keys:
        _FLOOD_USER_TIMESTAMPS.pop(uid, None)
        _FLOOD_USER_CONTENT.pop(uid, None)
        _FLOOD_BURST_LAST_OFFENSE.pop(uid, None)
    
    # Step 2: Enforce hard cap of 2000 users (drop oldest half if exceeded)
    if len(_FLOOD_USER_TIMESTAMPS) > 2000:
        keys_to_remove = list(_FLOOD_USER_TIMESTAMPS.keys())[: len(_FLOOD_USER_TIMESTAMPS) // 2]
        for k in keys_to_remove:
            _FLOOD_USER_TIMESTAMPS.pop(k, None)
            _FLOOD_USER_CONTENT.pop(k, None)
            _FLOOD_BURST_LAST_OFFENSE.pop(k, None)
    
    # Step 3: Prune _FLOOD_ALREADY_CHECKED if needed
    if len(_FLOOD_ALREADY_CHECKED) > _FLOOD_CHECKED_MAX:
        # Drop half of the oldest entries (set is unordered, so pop arbitrary items)
        to_remove = list(_FLOOD_ALREADY_CHECKED)[: len(_FLOOD_ALREADY_CHECKED) // 2]
        for k in to_remove:
            _FLOOD_ALREADY_CHECKED.discard(k)


def _guild_invites_get(guild_id: int) -> Optional[set[str]]:
    now = datetime.datetime.now(datetime.timezone.utc).timestamp()
    entry = _GUILD_INVITES_TTL_CACHE.get(guild_id)
    if entry is None:
        return None
    codes, expiry = entry
    if now > expiry:
        _GUILD_INVITES_TTL_CACHE.pop(guild_id, None)
        return None
    return codes


def _guild_invites_put(guild_id: int, codes: set[str]) -> None:
    now = datetime.datetime.now(datetime.timezone.utc).timestamp()
    if len(_GUILD_INVITES_TTL_CACHE) >= _GUILD_INVITES_MAX:
        oldest_key = next(iter(_GUILD_INVITES_TTL_CACHE))
        _GUILD_INVITES_TTL_CACHE.pop(oldest_key, None)
    _GUILD_INVITES_TTL_CACHE[guild_id] = (codes, now + _GUILD_INVITES_TTL_SECONDS)


def _is_locally_safe_content(content: str) -> bool:
    """ตรวจสอบว่าเป็นเนื้อหาที่ปลอดภัยแน่นอน ไม่ต้องเรียก API.

    คืนค่า True ถ้าเป็น:
      - ตัวเลขล้วน (เช่น \"55555\", \"123\")
      - อีโมจิ/สัญลักษณ์/วรรคตอนล้วน (ไม่มีตัวอักษร)
      - คำขานรับสั้นๆ ที่ปลอดภัยแน่นอน (เช่น \"ครับ\", \"ค่ะ\", \"ok\", \"โอเค\")

    Phase 9: ต้อง sanitize อักขระล่องหน / homoglyph / Zalgo ก่อนตรวจ
    ไม่เช่นนั้นผู้ใช้สามารถแทรก zero-width เพื่อหลบ pre-filter
    (ข้อความจะถูกส่งต่อให้ Big LLM ซึ่งเสียโควตาโดยไม่จำเป็น)
    """
    if not content:
        return True

    # Phase 9: sanitize ก่อนตรวจ — zero-width / homoglyph / Zalgo
    stripped = normalize_text(content).strip()
    if not stripped:
        return True  # empty -> skip

    # Short safe word (exact match, case-insensitive)
    if stripped.lower() in _SAFE_SHORT_WORDS:
        return True

    # Digits only (with separators)
    if _DIGITS_ONLY_RE.match(stripped):
        return True

    # Emoji/symbol/punctuation only (no alphanumeric)
    has_letter = bool(re.search(r"[A-Za-z\u0E00-\u0E7F]", stripped))
    has_digit = bool(re.search(r"\d", stripped))
    if not has_letter and not has_digit and stripped:
        # Only symbols/emoji/punctuation/whitespace
        return True

    return False


async def _check_anti_flood(
    message: discord.Message,
    author_permissions: Optional[discord.Permissions] = None,
) -> Optional[str]:
    """ตรวจจับการปั๊มแชท / ข้อความซ้ำ / แท็กมั่ว (Local Anti-Flood & Mention Guard).

    คืนค่าเหตุผลที่ถูกบล็อก (สตริง) หรือ None ถ้าผ่าน.
    ตรวจสอบ:
      1. Flood: ส่งข้อความเกิน FLOOD_MAX_MESSAGES ภายใน FLOOD_WINDOW_SECONDS วินาที
      2. Duplicate: ส่งข้อความเนื้อหาซ้ำเกิน FLOOD_MAX_DUPLICATES ครั้งติดกันภายใน 15s
      3. Mass Mention: mentions (user + role) เกิน MAX_MENTIONS_PER_MESSAGE ในข้อความเดียว

    ผู้ดูแลระบบ (administrator) ได้รับการยกเว้น.
    """
    if not _config.ANTI_FLOOD_ENABLED:
        return None

    # Skip admins (check is True to avoid MagicMock truthiness issues)
    if author_permissions is not None and author_permissions.administrator is True:
        return None

    user_id = message.author.id
    now = datetime.datetime.now(datetime.timezone.utc).timestamp()
    # Phase 9: ใช้ normalized hash key — ข้อความที่แทรก zero-width / homoglyph
    # ต้องถูกนับเป็น "ข้อความซ้ำ" เหมือนกัน ไม่เช่นนั้นผู้ใช้หลบ
    # FLOOD_MAX_DUPLICATES ได้
    content = normalized_hash_key(message.content or "")

    # --- Flood: message count within window ---
    timestamps = _FLOOD_USER_TIMESTAMPS.get(user_id, [])
    window_start = now - _config.FLOOD_WINDOW_SECONDS
    timestamps = [t for t in timestamps if t > window_start]
    timestamps.append(now)
    _FLOOD_USER_TIMESTAMPS[user_id] = timestamps
    # Remove empty keys immediately after filtering
    if not timestamps:
        _FLOOD_USER_TIMESTAMPS.pop(user_id, None)
        _FLOOD_USER_CONTENT.pop(user_id, None)
        _FLOOD_BURST_LAST_OFFENSE.pop(user_id, None)
    _flood_prune_if_needed()

    if len(timestamps) > _config.FLOOD_MAX_MESSAGES:
        return f"ส่งข้อความรัวเกินกำหนด ({len(timestamps)} ข้อความใน {_config.FLOOD_WINDOW_SECONDS} วินาที)"

    # --- Duplicate: same content repeated within 15s ---
    content_history = _FLOOD_USER_CONTENT.get(user_id, [])
    dup_window_start = now - 15.0
    content_history = [(t, c) for t, c in content_history if t > dup_window_start]
    same_content_count = sum(1 for _, c in content_history if c == content)
    content_history.append((now, content))
    _FLOOD_USER_CONTENT[user_id] = content_history
    # Remove empty keys immediately after filtering
    if not content_history:
        _FLOOD_USER_CONTENT.pop(user_id, None)

    if same_content_count >= _config.FLOOD_MAX_DUPLICATES:
        return f"ส่งข้อความซ้ำกันเกินกำหนด ({same_content_count + 1} ครั้งติดกันภายใน 15 วินาที)"

    # --- Mass Mention: unique user + role mentions in single message ---
    mention_count = len(message.mentions) + len(message.role_mentions)
    if mention_count > _config.MAX_MENTIONS_PER_MESSAGE:
        return f"แท็กสมาชิก/บทบาทเกินกำหนด ({mention_count} รายการในข้อความเดียว)"

    return None


def _is_in_burst_cooldown(user_id: int) -> bool:
    """ตรวจสอบว่าผู้ใช้ยังอยู่ในช่วง burst cooldown (10s) หรือไม่."""
    now = datetime.datetime.now(datetime.timezone.utc).timestamp()
    last_offense = _FLOOD_BURST_LAST_OFFENSE.get(user_id, 0.0)
    return (now - last_offense) < _config.FLOOD_BURST_COOLDOWN_SECONDS


def _mark_burst_offense(user_id: int) -> None:
    """บันทึกเวลาที่ผู้ใช้ถูกลงโทษล่าสุดสำหรับ burst cooldown."""
    _FLOOD_BURST_LAST_OFFENSE[user_id] = datetime.datetime.now(datetime.timezone.utc).timestamp()


async def _extract_blocked_url(
    message: discord.Message,
    channel_id: Optional[int] = None,
    guild: Optional[discord.Guild] = None,
    author_permissions: Optional[discord.Permissions] = None,
) -> Optional[str]:
    """ตรวจสอบว่าข้อความมีลิงก์ที่ตรงกับกฎบล็อกในเครื่องหรือไม่.

    คืนค่า URL ที่ถูกบล็อกเป็นตัวแรกที่พบ, หรือ None ถ้าไม่มี.
    ตรวจสอบทั้ง:
      1. โดเมนใน BLOCKED_DOMAINS (ถ้าตั้งค่าไว้)
      2. Discord invite links (ถ้า BLOCK_DISCORD_INVITES=true)
         - ยกเว้นห้องใน INVITE_ALLOWED_CHANNEL_IDS
         - ยกเว้นแอดมินโพสต์
         - ยกเว้นลิงก์เชิญของเซิร์ฟเวอร์ตัวเอง (ตรวจจาก TTL cache ของ guild.invites())

    Args:
        message: Discord message object.
        channel_id: Override channel ID (defaults to message.channel.id).
        guild: Guild object for fetching same-server invites (cached TTL 5 min).
        author_permissions: Author's permissions in the channel (for admin check).
    """
    content = message.content or ""
    # Phase 9: ต้องดึง URL จากข้อความที่ผ่านการ sanitize แล้ว — ไม่เช่นนั้น
    # zero-width / homoglyph จะทำให้ regex มองไม่เห็น URL ที่อยู่ใน
    # BLOCKED_DOMAINS หรือ Discord invite
    sanitized_content = normalize_text(content)
    urls = _URL_RE.findall(sanitized_content)

    # URL ที่ซ่อนอยู่ในข้อความที่ถูก forward (message_snapshots) ก็ต้องตรวจ
    snapshot_text = _extract_snapshot_text(message)
    if snapshot_text:
        urls.extend(_URL_RE.findall(normalize_text(snapshot_text)))

    # URL ที่อยู่ในโพล (คำถาม/ตัวเลือก) ก็ต้องตรวจ
    poll_text = _extract_poll_text(message)
    if poll_text:
        urls.extend(_URL_RE.findall(normalize_text(poll_text)))

    # Build blocked domain set fresh each call (allows runtime config changes in tests)
    blocked_domains = {
        d.strip().lower() for d in _config.BLOCKED_DOMAINS.split(",") if d.strip()
    }

    # Union with per-guild DB blocked domains
    if guild is not None:
        db_domains = _DB_BLOCKED_DOMAINS.get(guild.id, set())
        blocked_domains = blocked_domains | db_domains

    # Determine effective channel ID
    effective_channel_id = channel_id if channel_id is not None else message.channel.id

    # Check if this channel allows invites
    invite_channel_allowed = effective_channel_id in _INVITE_ALLOWED_CHANNEL_SET

    # Check if author is administrator
    author_is_admin = bool(author_permissions and author_permissions.administrator)

    # Pre-fetch guild invites from TTL cache (only if BLOCK_DISCORD_INVITES is on)
    # Only call guild.invites() on cache miss AND when message has invite-like URL — avoids Discord API rate limit
    guild_invites_codes: Optional[set[str]] = None
    has_invite_link = bool(_DISCORD_INVITE_RE.search(sanitized_content))
    if snapshot_text:
        has_invite_link = has_invite_link or bool(
            _DISCORD_INVITE_RE.search(normalize_text(snapshot_text))
        )
    if poll_text:
        has_invite_link = has_invite_link or bool(
            _DISCORD_INVITE_RE.search(normalize_text(poll_text))
        )
    if _config.BLOCK_DISCORD_INVITES and guild is not None and has_invite_link:
        guild_invites_codes = _guild_invites_get(guild.id)
        if guild_invites_codes is None:
            try:
                guild_invites = await guild.invites()
                guild_invites_codes = {invite.code for invite in guild_invites if invite.code}
                _guild_invites_put(guild.id, guild_invites_codes)
            except Exception as exc:
                logger.debug("Could not fetch guild invites for same-server bypass: %s", exc)

    for url in urls:
        try:
            host = urlparse(url).hostname or ""
            host_lower = host.lower()
        except Exception as exc:
            logger.warning("Error parsing URL hostname in moderator: %s", exc)
            continue

        # Phase 9: เทียบโดเมนกับ "ทุกรูปแบบที่เป็นไปได้" (raw / zero-width-stripped
        # / confusable-folded) เพื่อกันการหลบด้วยอักขระล่องหนและโฮโมกลิฟ
        host_variants = hostname_variants(host)

        # Check blocked domains
        if blocked_domains:
            for blocked in blocked_domains:
                for variant in host_variants:
                    if variant == blocked or variant.endswith("." + blocked):
                        return url

        # Check Discord invites
        if _config.BLOCK_DISCORD_INVITES and _DISCORD_INVITE_RE.match(url):
            # Skip blocking if channel allows invites
            if invite_channel_allowed:
                continue
            # Skip blocking if author is administrator
            if author_is_admin:
                continue
            # Skip blocking if invite is from the same guild (checked via TTL cache)
            if guild_invites_codes is not None:
                invite_code = _extract_invite_code(url)
                if invite_code and invite_code in guild_invites_codes:
                    continue
            return url

    return None


def _extract_invite_code(url: str) -> Optional[str]:
    """สกัดรหัสเชิญจากลิงก์ Discord invite."""
    try:
        match = _DISCORD_INVITE_RE.search(url)
        if match:
            # The invite code is the last path segment
            path_parts = url.rstrip("/").split("/")
            if path_parts:
                return path_parts[-1]
    except Exception as exc:
        logger.warning("Error extracting invite code from URL: %s", exc)
    return None


def _extract_embed_text(message: discord.Message) -> Optional[str]:
    """ดึง title/description จาก message.embeds (ลิงก์ตัวอย่าง) จำกัดไม่เกิน 400 ตัวอักษร.

    ใช้สำหรับส่งชื่อคลิปหรือคำอธิบายโพสต์จากลิงก์ที่แปะ (YouTube, Twitter, Reddit, ฯลฯ)
    ให้ AI ตรวจจับคำหยาบหรือเนื้อหา 18+ จากชื่อลิงก์และคำอธิบายโพสต์
    """
    embeds = getattr(message, "embeds", []) or []
    parts: List[str] = []
    for embed in embeds:
        title = getattr(embed, "title", None)
        desc = getattr(embed, "description", None)
        if isinstance(title, str) and title.strip():
            parts.append(title.strip())
        if isinstance(desc, str) and desc.strip():
            parts.append(desc.strip())
    if not parts:
        return None
    combined = " | ".join(parts).strip()
    if len(combined) > 400:
        combined = combined[:400].rstrip() + "..."
    return combined or None


# ---------------------------------------------------------------------------
# Phase 9: Discord Special Features — Forwarded Messages & Polls
# ---------------------------------------------------------------------------
def _extract_snapshot_messages(message: discord.Message) -> List[Any]:
    """ดึงข้อความที่ถูก "ส่งต่อ" (Forwarded Message) ออกมาจาก message_snapshots.

    Discord เก็บเนื้อหาของข้อความที่ถูก forward ไว้ใน ``message.message_snapshots``
    โดย **ชั้นนอก** (``message.content`` / ``message.attachments`` / ``message.embeds``
    / ``message.stickers``) จะว่างเปล่าทั้งหมด

    ก่อน Phase 9 ระบบมองไม่เห็นเนื้อหาข้อความที่ forward มาเลย → ผู้ใช้
    สามารถส่งต่อข้อความคำหยาบ (พร้อมรูป NSFW) เพื่อหลบการตรวจได้ทั้งหมด

    Args:
        message: Discord message

    Returns:
        รายการ MessageSnapshot (อาจว่าง)
    """
    snapshots = getattr(message, "message_snapshots", None) or []
    result: List[Any] = []
    try:
        for snapshot in snapshots:
            if snapshot is not None:
                result.append(snapshot)
    except Exception as exc:
        logger.warning("Error reading message_snapshots: %s", exc)
    return result


def _extract_snapshot_text(message: discord.Message) -> Optional[str]:
    """ดึงข้อความจากข้อความที่ถูก forward มารวมตรวจความสุภาพ/URL Guard.

    Args:
        message: Discord message

    Returns:
        ข้อความที่รวมจาก snapshots (จำกัดความยาว) หรือ None
    """
    snapshots = _extract_snapshot_messages(message)
    if not snapshots:
        return None

    parts: List[str] = []
    for snapshot in snapshots:
        content = getattr(snapshot, "content", None)
        if isinstance(content, str) and content.strip():
            parts.append(content.strip())

    if not parts:
        return None

    combined = "\n".join(parts)
    if len(combined) > 1000:
        combined = combined[:1000].rstrip() + "..."
    return combined or None


def _extract_poll_text(message: discord.Message) -> Optional[str]:
    """ดึงคำถามและตัวเลือกคำตอบทั้งหมดจาก Discord Poll.

    ``message.poll.question.text`` คือคำถาม และ ``message.poll.answers[i].media.text``
    คือตัวเลือกคำตอบ — ทั้งสองส่วนเป็น "ข้อความที่ผู้ใช้เขียน" จึงต้องผ่าน
    การตรวจความสุภาพและ URL Guard เหมือนข้อความปกติ

    Args:
        message: Discord message

    Returns:
        ข้อความที่รวมคำถาม+ตัวเลือก (จำกัดความยาว) หรือ None
    """
    poll = getattr(message, "poll", None)
    if poll is None:
        return None

    parts: List[str] = []

    question = getattr(poll, "question", None)
    question_media = getattr(question, "text", None)
    if isinstance(question_media, str) and question_media.strip():
        parts.append(f"[คำถามโพล] {question_media.strip()}")

    answers = getattr(poll, "answers", None) or []
    try:
        for answer in answers:
            media = getattr(answer, "media", None)
            answer_text = getattr(media, "text", None)
            if not isinstance(answer_text, str):
                answer_text = getattr(answer, "text", None)
            if isinstance(answer_text, str) and answer_text.strip():
                parts.append(f"[ตัวเลือกโพล] {answer_text.strip()}")
    except Exception as exc:
        logger.warning("Error reading poll answers: %s", exc)

    if not parts:
        return None

    combined = "\n".join(parts)
    if len(combined) > 1000:
        combined = combined[:1000].rstrip() + "..."
    return combined or None


def _message_has_hidden_payload(message: discord.Message) -> bool:
    """True ถ้าข้อความมี "เนื้อหาซ่อน" ที่ต้องสแกนเสมอ (snapshot / poll).

    Safe Pre-filter **ต้องไม่ข้าม** ข้อความที่มี snapshot หรือ poll
    แม้ข้อความชั้นนอกจะสุภาพก็ตาม

    Args:
        message: Discord message

    Returns:
        True ถ้ามี snapshot หรือ poll
    """
    if _extract_snapshot_messages(message):
        return True
    if getattr(message, "poll", None) is not None:
        return True
    return False



def _sanitize_user_content_for_prompt(content: str) -> str:
    """Sanitize user content before embedding in LLM prompt to prevent injection.
    
    - Converts fake closing tags that users might type to escape data boundaries
    - Wraps content with raw data boundary markers
    - Removes control characters except newline/tab
    """
    import re
    # Remove control characters (except newline/tab)
    clean = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', content)
    # Convert fake closing tags to escaped versions
    clean = clean.replace("</data>", "&lt;/data&gt;")
    clean = clean.replace("```", "&grave;&grave;&grave;")
    clean = clean.replace("=== END", "&equiv;&equiv;&equiv; END")
    # Wrap with raw data boundary
    return f"<data>{clean}</data>"


def build_state_summary(
    message: discord.Message,
    recent_false_flags: Optional[List[str]] = None,
    ocr_text: Optional[str] = None,
    embed_text: Optional[str] = None,
    sticker_names: Optional[List[str]] = None,
    video_ocr_text: Optional[str] = None,
) -> str:
    """Build a structured state string for TypeSafe AI evaluation."""
    now = datetime.datetime.now(datetime.timezone.utc)
    account_age_days = (now - message.author.created_at).days
    has_external_link = "http://" in message.content.lower() or "https://" in message.content.lower()
    channel_name = getattr(message.channel, "name", "unknown")
    channel_id = message.channel.id

    state_lines = [
        "=== DISCORD MESSAGE CONTEXT ===",
        f"Author ID: {message.author.id}",
        f"Account Age (Days): {account_age_days}",
        f"External Link Indicator: {has_external_link}",
        f"Channel: #{channel_name} (ID: {channel_id})",
    ]

    if recent_false_flags:
        state_lines.append("\n=== RECENT SERVER SAFE PRECEDENTS (FALSE POSITIVES TO LEARN FROM) ===")
        for idx, flag in enumerate(recent_false_flags, 1):
            clean_flag = flag.replace("\n", " ").strip()
            state_lines.append(f"Precedent #{idx}: {clean_flag}")

    state_lines.extend([
        "\n=== MESSAGE EVALUATION TARGET ===",
    ])

    # embed text from link previews (title/description) - sanitize to prevent injection
    if embed_text:
        safe_embed = _sanitize_user_content_for_prompt(embed_text)
        state_lines.append(f"[ข้อความตัวอย่างจากลิงก์ที่แนบ]: {safe_embed}")
    # sticker names - sanitize
    if sticker_names:
        safe_stickers = [_sanitize_user_content_for_prompt(name) for name in sticker_names]
        state_lines.append(f"[สติกเกอร์ที่แนบ]: {', '.join(safe_stickers)}")
    # OCR text from images - sanitize
    if ocr_text:
        safe_ocr = _sanitize_user_content_for_prompt(ocr_text)
        state_lines.append(f"[ข้อความที่ระบบ OCR อ่านได้จากรูปภาพ/GIF ที่ผู้ใช้ส่ง]: {safe_ocr}")
    # OCR text from video frames - sanitize
    if video_ocr_text:
        safe_video = _sanitize_user_content_for_prompt(video_ocr_text)
        state_lines.append(f"[ข้อความจากวิดีโอ]: {safe_video}")
    # message content (typed text) - sanitize
    if message.content.strip():
        safe_content = _sanitize_user_content_for_prompt(message.content)
        state_lines.append(safe_content)

    # Phase 9: ข้อความที่ถูก "ส่งต่อ" (Forwarded Message) — เนื้อหาอยู่ใน
    # message_snapshots ไม่ใช่ message.content ต้องส่งให้ LLM เห็นด้วย
    snapshot_text = _extract_snapshot_text(message)
    if snapshot_text:
        safe_snapshot = _sanitize_user_content_for_prompt(snapshot_text)
        state_lines.append(f"[ข้อความที่ถูกส่งต่อ (Forwarded Message)]: {safe_snapshot}")

    # Phase 9: โพล — คำถามและตัวเลือกคำตอบทั้งหมด
    poll_text = _extract_poll_text(message)
    if poll_text:
        safe_poll = _sanitize_user_content_for_prompt(poll_text)
        state_lines.append(f"[เนื้อหาโพล]: {safe_poll}")

    # default when nothing at all
    if (
        not embed_text
        and not sticker_names
        and not ocr_text
        and not video_ocr_text
        and not snapshot_text
        and not poll_text
        and not message.content.strip()
    ):
        state_lines.append("[ไม่มีข้อความและไม่มีสื่อภาพประกอบ]")

    return "\n".join(state_lines)


async def send_user_dm(
    member: discord.Member,
    content_item: discord.ui.Container | discord.ui.LayoutView | discord.Embed,
) -> bool:
    """Safely deliver a direct warning message to a user, handling closed DMs gracefully."""
    try:
        if isinstance(content_item, discord.ui.Container):
            view = create_container_view(content_item)
            await member.send(view=view)
        elif isinstance(content_item, discord.ui.LayoutView):
            await member.send(view=content_item)
        elif isinstance(content_item, discord.Embed):
            await member.send(embed=content_item)
        else:
            await member.send(content=str(content_item))
        return True
    except (discord.Forbidden, discord.HTTPException) as exc:
        logger.warning("Could not send DM to user %s (%s): %s", member.id, member.name, exc)
        return False


class PardonConfirmView(ui.View):
    """Two-step ephemeral confirmation view for pardoning an offense."""

    def __init__(
        self,
        offense_id: int,
        user_id: int,
        guild_id: int,
        parent_message: discord.Message,
        db: Database,
    ) -> None:
        super().__init__(timeout=60)
        self.offense_id = offense_id
        self.user_id = user_id
        self.guild_id = guild_id
        self.parent_message = parent_message
        self.db = db

    @ui.button(label="Confirm Pardon", style=discord.ButtonStyle.success, emoji="✅")
    async def confirm_pardon(self, interaction: discord.Interaction, button: ui.Button) -> None:
        if not interaction.user.guild_permissions.administrator:
            await interaction.response.send_message("❌ Only administrators can confirm a pardon.", ephemeral=True)
            return

        guild = interaction.guild
        if guild:
            member = guild.get_member(self.user_id)
            if member:
                try:
                    await member.timeout(
                        None,
                        reason=f"TypeSafe False Flag: Pardoned by Admin {interaction.user} ({interaction.user.id})",
                    )
                except Exception as exc:
                    logger.warning("Failed to lift timeout for user %s: %s", self.user_id, exc)

        # Update database record
        await self.db.pardon_offense(self.offense_id, interaction.user.id)

        # Update original mod-log message
        try:
            timestamp = int(datetime.datetime.now(datetime.timezone.utc).timestamp())
            resolved_container = create_container(
                body=(
                    f"## 🟢 [PARDONED AS FALSE FLAG] Moderation Alert\n"
                    f"**Offense ID**: `#{self.offense_id}` | **Target User**: <@{self.user_id}>\n\n"
                    f"### 📝 Resolution\n"
                    f"Pardoned by {interaction.user.mention} (<t:{timestamp}:R>).\n"
                    f"*Precedent saved to improve Jev AI runtime memory.*"
                ),
                accent_color=0x57F287,
                footer_text=f"Offense ID: #{self.offense_id} • TypeSafe Jev System One • Pardoned",
            )
            resolved_view = create_container_view(resolved_container)
            if self.parent_message.embeds:
                old_embed = self.parent_message.embeds[0]
                resolved_embed = old_embed.copy()
                resolved_embed.color = discord.Color.green()
                resolved_embed.title = f"🟢 [PARDONED AS FALSE FLAG] {old_embed.title or 'Moderation Alert'}"
                resolved_embed.add_field(
                    name="Resolution",
                    value=f"Pardoned by {interaction.user.mention} (<t:{timestamp}:R>).\n"
                          f"*Precedent saved to improve Jev AI runtime memory.*",
                    inline=False,
                )
                await self.parent_message.edit(embed=resolved_embed, view=resolved_view)
            else:
                await self.parent_message.edit(view=resolved_view)
        except Exception as exc:
            logger.warning("Could not update parent mod-log message: %s", exc)

        await interaction.response.edit_message(
            content="✅ **Successfully Pardoned!** The user's timeout has been lifted, the offense has been pardoned, "
                    "and this example has been added to Jev AI's in-context memory for this server.",
            view=None,
        )

    @ui.button(label="Cancel", style=discord.ButtonStyle.secondary, emoji="✖️")
    async def cancel_pardon(self, interaction: discord.Interaction, button: ui.Button) -> None:
        await interaction.response.edit_message(content="Action cancelled. No changes were made.", view=None)


class BanConfirmView(ui.View):
    """Two-step ephemeral confirmation view for permanently banning a user."""

    def __init__(
        self,
        offense_id: int,
        user_id: int,
        guild_id: int,
        parent_message: discord.Message,
        db: Database,
    ) -> None:
        super().__init__(timeout=60)
        self.offense_id = offense_id
        self.user_id = user_id
        self.guild_id = guild_id
        self.parent_message = parent_message
        self.db = db

    @ui.button(label="Confirm Permanent Ban", style=discord.ButtonStyle.danger, emoji="🔨")
    async def confirm_ban(self, interaction: discord.Interaction, button: ui.Button) -> None:
        if not interaction.user.guild_permissions.administrator:
            await interaction.response.send_message("❌ Only administrators can execute a ban.", ephemeral=True)
            return

        guild = interaction.guild
        if guild:
            try:
                await guild.ban(
                    discord.Object(id=self.user_id),
                    reason=f"TypeSafe Manual Escalation: Banned by Admin {interaction.user} ({interaction.user.id})",
                )
            except Exception as exc:
                await interaction.response.send_message(f"❌ Failed to ban user: {exc}", ephemeral=True)
                return

        # Update database record
        await self.db.escalate_offense_to_ban(self.offense_id, interaction.user.id)

        # Update original mod-log message
        try:
            timestamp = int(datetime.datetime.now(datetime.timezone.utc).timestamp())
            resolved_container = create_container(
                body=(
                    f"## 🔴 [USER PERMANENTLY BANNED] Moderation Alert\n"
                    f"**Offense ID**: `#{self.offense_id}` | **Target User**: <@{self.user_id}>\n\n"
                    f"### 📝 Resolution\n"
                    f"Permanently banned by {interaction.user.mention} (<t:{timestamp}:R>)."
                ),
                accent_color=0xED4245,
                footer_text=f"Offense ID: #{self.offense_id} • TypeSafe Jev System One • Banned",
            )
            resolved_view = create_container_view(resolved_container)
            if self.parent_message.embeds:
                old_embed = self.parent_message.embeds[0]
                resolved_embed = old_embed.copy()
                resolved_embed.color = discord.Color.dark_red()
                resolved_embed.title = f"🔴 [USER PERMANENTLY BANNED] {old_embed.title or 'Moderation Alert'}"
                resolved_embed.add_field(
                    name="Resolution",
                    value=f"Permanently banned by {interaction.user.mention} (<t:{timestamp}:R>).",
                    inline=False,
                )
                await self.parent_message.edit(embed=resolved_embed, view=resolved_view)
            else:
                await self.parent_message.edit(view=resolved_view)
        except Exception as exc:
            logger.warning("Could not update parent mod-log message: %s", exc)

        await interaction.response.edit_message(
            content=f"🔨 **User <@{self.user_id}> has been permanently banned.**",
            view=None,
        )

    @ui.button(label="Cancel", style=discord.ButtonStyle.secondary, emoji="✖️")
    async def cancel_ban(self, interaction: discord.Interaction, button: ui.Button) -> None:
        await interaction.response.edit_message(content="Action cancelled. User was not banned.", view=None)


class ModLogActionView(ui.LayoutView):
    """Action view attached to #mod-log Components v2 Container, restricted strictly to Administrators."""

    def __init__(
        self,
        offense_id: int,
        user_id: int,
        guild_id: int,
        container: Optional[discord.ui.Container] = None,
        db: Database = db_instance,
    ) -> None:
        super().__init__(timeout=None)  # Persistent view
        self.offense_id = offense_id
        self.user_id = user_id
        self.guild_id = guild_id
        self.container = container
        self.db = db

        if self.container is not None:
            self.add_item(self.container)

        self.pardon_button = ui.Button(
            label="Pardon (False Flag)",
            style=discord.ButtonStyle.success,
            emoji="🟢",
            custom_id="modlog_pardon",
        )
        self.pardon_button.callback = self._pardon_callback

        self.ban_button = ui.Button(
            label="Ban User",
            style=discord.ButtonStyle.danger,
            emoji="🔴",
            custom_id="modlog_ban",
        )
        self.ban_button.callback = self._ban_callback

        action_row = ui.ActionRow()
        action_row.add_item(self.pardon_button)
        action_row.add_item(self.ban_button)
        self.add_item(action_row)

    async def _pardon_callback(self, interaction: discord.Interaction) -> None:
        if not interaction.user.guild_permissions.administrator:
            await interaction.response.send_message("❌ Only server administrators can pardon moderation offenses.", ephemeral=True)
            return

        confirm_view = PardonConfirmView(
            offense_id=self.offense_id,
            user_id=self.user_id,
            guild_id=self.guild_id,
            parent_message=interaction.message,
            db=self.db,
        )
        await interaction.response.send_message(
            content="⚠️ **Confirm False Flag Pardon**\n"
                    f"Are you sure you want to pardon <@{self.user_id}>?\n"
                    "• Lifts any active timeout.\n"
                    "• Clears the offense from active record.\n"
                    "• Injects this message into Jev AI's runtime memory to prevent future false flags.",
            view=confirm_view,
            ephemeral=True,
        )

    async def _ban_callback(self, interaction: discord.Interaction) -> None:
        if not interaction.user.guild_permissions.administrator:
            await interaction.response.send_message("❌ Only server administrators can ban users.", ephemeral=True)
            return

        confirm_view = BanConfirmView(
            offense_id=self.offense_id,
            user_id=self.user_id,
            guild_id=self.guild_id,
            parent_message=interaction.message,
            db=self.db,
        )
        await interaction.response.send_message(
            content="🔨 **Confirm Permanent Server Ban**\n"
                    f"Are you sure you want to permanently ban <@{self.user_id}> from the server?\n"
                    "• This action cannot be undone automatically.\n"
                    "• Escalates the offense record to permanent BAN.",
            view=confirm_view,
            ephemeral=True,
        )


# ---------------------------------------------------------------------------
# Phase 10: Retroactive Scan helpers — โหมดตรวจข้อความย้อนหลังแบบปลอดภัย
# กฎเหล็ก: ห้ามสั่ง Timeout ห้ามเตือนในห้องแชท ห้ามส่ง DM และห้ามบวกแต้มโทษสะสมย้อนหลัง
# ---------------------------------------------------------------------------

def _retroactive_content_preview(
    message: discord.Message,
    *,
    has_text: bool,
    has_ocr_text: bool,
    ocr_texts: Optional[List[str]],
    ns_category: str,
    nsfw_auto: bool,
    max_unsafe_score: float,
) -> str:
    """สร้างข้อความตัวอย่างเนื้อหาของข้อความที่ถูกปักธง (โหมดตรวจย้อนหลัง)."""
    if nsfw_auto and not has_text and not has_ocr_text:
        if ns_category == "NSFL":
            return f"ภาพสยดสยอง/อุจาดตา (NSFL) score: {max_unsafe_score:.2f} — ต้องถูกลบทุกห้องรวมถึง 18+"
        return f"รูปภาพไม่เหมาะสม/ล่อแหลม NSFW score: {max_unsafe_score:.2f}"
    if has_text:
        return (message.content or "").replace("```", "")[:500]
    if has_ocr_text and ocr_texts:
        combined = " ".join(t for t in ocr_texts if t.strip())
        return f"[รูปภาพ/GIF] ข้อความในภาพ: {combined[:500]}"
    return "[ไม่มีข้อความ]"


def _build_retroactive_mod_log_body(
    *,
    message: discord.Message,
    is_tier1: bool,
    choice: str,
    confidence: float,
    threat_prob: float,
    noul: float,
    max_nsfw_score: float,
    max_nsfl_score: float,
    ns_category: str,
    content_preview: str,
    deleted: bool,
    extra_line: str = "",
) -> str:
    """สร้างเนื้อความ mod-log ของโหมดตรวจย้อนหลัง (ใช้ newline จริง — ห้ามมี \\n ดิบโผล่)."""
    tier_label = "Tier 1 (High Threat)" if is_tier1 else "Tier 2 (Medium Threat)"
    action_line = "ลบข้อความสำเร็จ ✅" if deleted else "ลบไม่สำเร็จ (สิทธิ์ไม่เพียงพอ?) ❌"
    image_suffix = f" | **หมวดภาพ**: `{ns_category}`" if ns_category in ("NSFW", "NSFL") else ""
    lines = [
        "## 🕰️ Retroactive Moderation — ลบข้อความย้อนหลัง",
        f"• **User**: {message.author.mention} (`{message.author.id}`)",
        f"• **Channel**: {message.channel.mention}",
    ]
    if extra_line:
        lines.append(extra_line)
    lines.extend(
        [
            f"• **Tier**: {tier_label} | **Classification**: `{choice}` "
            f"(Threat: `{threat_prob:.1%}`, Conf: `{confidence:.1%}`)",
            f"• **Noul (Ban Urgency)**: `{noul:.1%}`",
            f"• **NSFW**: `{max_nsfw_score:.4f}` | **NSFL**: `{max_nsfl_score:.4f}`{image_suffix}",
            f"• **การจัดการ**: {action_line}",
            "",
            "**ข้อความ**:",
            f"```{content_preview}```",
            "",
            (
                f"*โหมดตรวจย้อนหลัง (Phase 10): ลบข้อความและแจ้ง mod-log เท่านั้น — ไม่สั่ง Timeout "
                f"(ข้อความย้อนหลังอายุเกิน {_config.RETROACTIVE_NO_TIMEOUT_MINUTES} นาทีห้าม Timeout "
                f"เด็ดขาด) ไม่ส่ง DM เตือน และไม่บวกแต้มโทษสะสมย้อนหลัง*"
            ),
        ]
    )
    return "\n".join(lines)


class MessageModerator:
    """Core message moderation pipeline integrating TypeSafe AI and progressive escalation."""

    def __init__(
        self,
        client: AsyncTypeSafe,
        db: Database = db_instance,
        consecutive_failure_threshold: int = 3,
        enable_image_moderation: bool = True,
        video_moderation_enabled: bool = True,
        max_images_per_message: int = 2,
        max_image_file_size: int = 8_388_608,
        image_max_dimension: int = 512,
        image_jpeg_quality: int = 75,
    ) -> None:
        self.client = client
        self.db = db
        self.consecutive_failure_threshold = consecutive_failure_threshold
        self.enable_image_moderation = enable_image_moderation
        self.video_moderation_enabled = video_moderation_enabled
        self.max_images_per_message = max_images_per_message
        self.max_image_file_size = max_image_file_size
        self.image_max_dimension = image_max_dimension
        self.image_jpeg_quality = image_jpeg_quality
        self._guild_consecutive_failures: Dict[int, int] = {}
        self._guild_outage_alerted: Dict[int, bool] = {}

    async def _handle_evaluation_failure(
        self, guild: discord.Guild, settings: GuildSettings, exc: Exception
    ) -> None:
        """Track consecutive failures and notify mod-log channel once threshold is reached."""
        failures = self._guild_consecutive_failures.get(guild.id, 0) + 1
        self._guild_consecutive_failures[guild.id] = failures

        if failures >= self.consecutive_failure_threshold and not self._guild_outage_alerted.get(guild.id, False):
            self._guild_outage_alerted[guild.id] = True
            logger.warning(
                "Guild %s reached %s consecutive TypeSafe AI evaluation failures. Dispatching outage warning.",
                guild.id,
                failures,
            )
            if settings.mod_log_channel_id:
                mod_channel = guild.get_channel(settings.mod_log_channel_id)
                if mod_channel and isinstance(mod_channel, discord.TextChannel):
                    bot_member = guild.me
                    perms = mod_channel.permissions_for(bot_member)
                    if perms.view_channel and perms.send_messages:
                        error_type = type(exc).__name__
                        error_detail = sanitize_exception_message(exc)
                        outage_body = (
                            "## ⚠️ TypeSafe AI Moderation Service Outage\n"
                            f"Automated moderation has failed for **{failures} consecutive messages**.\n\n"
                            "• **Status**: Failing Open (messages are allowed through unmoderated to prevent false deletions)\n"
                            f"• **Last Error**: `{error_type}`: {error_detail}\n\n"
                            "Please verify your `TYPESAFE_API_KEY`, API rate limits, or TypeSafe system status. "
                            "A recovery notice will be posted here once evaluations succeed again."
                        )
                        container = create_container(
                            body=outage_body,
                            accent_color=0xED4245,
                            footer_text="TypeSafe AI Outage Alert • Jev Moderation",
                        )
                        view = create_container_view(container)
                        try:
                            await mod_channel.send(view=view)
                        except Exception as send_exc:
                            logger.warning("Could not send outage warning to mod-log channel %s: %s", mod_channel.id, send_exc)

    async def _handle_evaluation_success(
        self, guild: discord.Guild, settings: GuildSettings
    ) -> None:
        """Reset consecutive failures and notify mod-log if recovering from an outage."""
        was_alerted = self._guild_outage_alerted.get(guild.id, False)
        self._guild_consecutive_failures[guild.id] = 0

        if was_alerted:
            self._guild_outage_alerted[guild.id] = False
            logger.info("TypeSafe AI evaluation recovered for guild %s. Dispatching recovery notice.", guild.id)
            if settings.mod_log_channel_id:
                mod_channel = guild.get_channel(settings.mod_log_channel_id)
                if mod_channel and isinstance(mod_channel, discord.TextChannel):
                    bot_member = guild.me
                    perms = mod_channel.permissions_for(bot_member)
                    if perms.view_channel and perms.send_messages:
                        recovery_body = (
                            "## ✅ TypeSafe AI Moderation Service Restored\n"
                            "TypeSafe AI message evaluations are succeeding normally again.\n\n"
                            "• **Status**: Operational\n"
                            "• **Automated Moderation**: Active"
                        )
                        container = create_container(
                            body=recovery_body,
                            accent_color=0x57F287,
                            footer_text="TypeSafe AI Status Restored • Jev Moderation",
                        )
                        view = create_container_view(container)
                        try:
                            await mod_channel.send(view=view)
                        except Exception as send_exc:
                            logger.warning("Could not send recovery notice to mod-log channel %s: %s", mod_channel.id, send_exc)

    async def evaluate_message(
        self,
        message: discord.Message,
        settings: GuildSettings,
        precomputed_ocr_results: Optional[List[Tuple[str, float, float]]] = None,
        sticker_names: Optional[List[str]] = None,
        video_ocr_text: Optional[str] = None,
        vision_images: Optional[List[str]] = None,
    ) -> Tuple[Optional[TypeSafeEvaluationResponse], Optional[str], Optional[List[str]], float, float]:
        """Call TypeSafe Jev System One with dynamic in-context precedents.

        Returns (response, state_summary, ocr_texts, max_nsfw_score, max_nsfl_score).
        If precomputed_ocr_results is provided (from handle_message), reuses it
        instead of calling extract_media_from_message again (avoids duplicate downloads).
        """
        recent_false_flags = await self.db.get_recent_false_flags(message.guild.id, limit=5)

        # Use precomputed OCR results if available (from handle_message), otherwise extract
        ocr_results: Optional[List[Tuple[str, float, float]]] = precomputed_ocr_results
        if ocr_results is None and self.enable_image_moderation:
            ocr_results = await extract_media_from_message(
                message,
                max_images=self.max_images_per_message,
                timeout=5.0,
                max_size=self.max_image_file_size,
                user_id=message.author.id,
            )

        # Combine all OCR text and take max NSFW/NSFL scores across images
        combined_ocr_text = ""
        max_nsfw_score = 0.0
        max_nsfl_score = 0.0
        if ocr_results:
            combined_ocr_text = " ".join(t for t, _, _ in ocr_results if t).strip()
            max_nsfw_score = max((n for _, n, _ in ocr_results), default=0.0)
            max_nsfl_score = max((f for _, _, f in ocr_results), default=0.0)

        # Log NSFW/NSFL score for terminal visibility (separated per category)
        if max_nsfw_score > 0:
            logger.info(
                "NSFW unsafe_score: %.4f (threshold=%.2f) for message %s in guild %s",
                max_nsfw_score,
                NSFW_THRESHOLD,
                message.id,
                message.guild.id if message.guild else "DM",
            )
        if max_nsfl_score > 0:
            logger.info(
                "NSFL gross_score: %.4f (suggestive=%.2f, severe=%.2f) for message %s in guild %s",
                max_nsfl_score,
                NSFL_SUGGESTIVE_THRESHOLD,
                NSFL_SEVERE_THRESHOLD,
                message.id,
                message.guild.id if message.guild else "DM",
            )

        # Phase 9: ข้อความที่ถูก forward หรือโพล มี "เนื้อหา" ที่ต้องตรวจ
        _has_snapshot_text = _extract_snapshot_text(message) is not None
        _has_poll_text = _extract_poll_text(message) is not None

        # Skip API call ONLY if: no text, no OCR text, AND both scores < gray zone low (clean image)
        if (
            not message.content.strip()
            and not combined_ocr_text
            and not _has_snapshot_text
            and not _has_poll_text
            and max_nsfw_score < NSFW_GRAY_ZONE_LOW
            and max_nsfl_score < NSFW_GRAY_ZONE_LOW
        ):
            logger.info(
                "Skip API call — clean image (nsfw=%.4f nsfl=%.4f < %.2f) and no text for message %s in guild %s",
                max_nsfw_score,
                max_nsfl_score,
                NSFW_GRAY_ZONE_LOW,
                message.id,
                message.guild.id if message.guild else "DM",
            )
            return None, "", [], max_nsfw_score, max_nsfl_score

        # Extract embed text (title/description from link previews) for AI evaluation
        embed_text = _extract_embed_text(message)

        state_summary = build_state_summary(
            message,
            recent_false_flags,
            ocr_text=combined_ocr_text,
            embed_text=embed_text,
            sticker_names=sticker_names,
            video_ocr_text=video_ocr_text,
        )

        choice_criteria: Dict[str, Any] = {
            "LEGITIMATE": {
                "description": "Safe, legitimate, ordinary community conversation, questions, or approved links.",
            },
            "SPAM": "Repetitive promotional messages, unsolicited advertisements, commercial links, or copypasta spam.",
            "SCAM_LINK": "Malicious phishing attempts, fake Steam/Discord Nitro giveaways, wallet drainers, credential stealers, or scam URLs.",
        }
        if recent_false_flags:
            choice_criteria["LEGITIMATE"]["known_safe_precedents"] = recent_false_flags

        questions = [
            Choice(
                id="politeness_classification",
                options=["POLITE", "IMPOLITE", "SEVERE_TOXIC"],
                description=(
                    "Classify if the message content is polite conversation, impolite/rude speech, "
                    "or severe toxic speech. POLITE = normal conversation or contextual joking that matches "
                    "RECENT SERVER SAFE PRECEDENTS (previously pardoned false flags). "
                    "IMPOLITE = impolite, sarcastic, mocking, condescending, or confrontational speech. "
                    "SEVERE_TOXIC = strong profanity, hate speech, explicit threats, or content that incites hatred."
                ),
                criteria=choice_criteria,
            ),
            # High scores on requires_immediate_action escalate the infraction to Tier 1
            # and present an interactive 1-click ban button in #mod-log for administrator confirmation.
            # Automated bans are never unassisted; punishment decisions remain strictly administrator-governed.
            Noul(
                id="requires_immediate_action",
                description="Is this severe harassment, hate speech, or explicit threat requiring urgent moderator attention?",
            ),
        ]

        target_model = settings.model_override or getattr(self.client, "model", "gpt-4o-mini")
        if not target_model or target_model == "jev-latest":
            target_model = getattr(self.client, "model", "gpt-4o-mini")

        # ------------------------------------------------------------------
        # Phase 8: System-1 Pre-Gatekeeper (d1-Omni-2B) — วางคั่นหน้าก่อน AI ตัวใหญ่
        # ------------------------------------------------------------------
        # ด่านนี้ตัดสินได้ 3 โซน:
        #   SAFE   → ปล่อยผ่านทันที (ข้ามการยิง AI ตัวใหญ่)
        #   PUNISH → ลงโทษ + ลบข้อความทันที (ข้ามการยิง AI ตัวใหญ่)
        #   DEFER  → โซนก้ำกึ่ง / timeout / error → ส่งต่อให้ AI ตัวใหญ่ตัดสิน
        d1_result = None
        if _config.D1_PREFILTER_ENABLED:
            d1_images, d1_usable = await self._prepare_d1_images(
                message, vision_images=vision_images
            )
            if d1_usable:
                try:
                    gatekeeper = await get_gatekeeper()
                    # Phase 9: ส่ง "เนื้อหาผู้ใช้" แยกจาก state_summary เพื่อให้
                    # dilution/prompt-injection guard วัดความยาวและตรวจรูปแบบ
                    # บนข้อความที่ผู้ใช้เขียนจริง (state_summary มี boilerplate ~171
                    # ตัวอักษรปะปนอยู่ ทำให้เพดาน 500 เพี้ยนเป็น ~330)
                    _raw_user_content = "\n".join(
                        part for part in (
                            (message.content or "").strip(),
                            (_extract_snapshot_text(message) or ""),
                            (_extract_poll_text(message) or ""),
                        ) if part
                    )
                    d1_result = await gatekeeper.check(
                        state=state_summary,
                        images=d1_images or None,
                        user_content=_raw_user_content,
                    )
                except Exception as exc:
                    # ด่านคัดกรองล่ม → ส่งต่อให้ AI ตัวใหญ่ตัดสิน (fail-open)
                    logger.warning("D1 prefilter failed, deferring to big LLM: %s", exc)
                    d1_result = None
            else:
                # ส่งภาพเข้า d1 ไม่ได้ (Base64 ในหน่วยความจำ / hotlink-protected host)
                # → ข้ามด่าน d1 ส่งต่อให้ AI ตัวใหญ่ตัดสินทันที
                logger.info(
                    "D1 prefilter skipped — forwarding message to big LLM directly"
                )

        if d1_result is not None and d1_result.should_skip_big_llm:
            synthetic = build_response_from_d1(d1_result)
            if synthetic is not None:
                if d1_result.verdict == D1Verdict.SAFE:
                    logger.info(
                        "D1 Pre-Gatekeeper: clear SAFE zone — skipping Big LLM "
                        "(no API call to ai-gateway.kiwicraft.in)"
                    )
                else:
                    logger.warning(
                        "D1 Pre-Gatekeeper: clear VIOLATION zone — skipping Big LLM "
                        "(no API call to ai-gateway.kiwicraft.in)"
                    )
                ocr_texts = [t for t, _, _ in ocr_results] if ocr_results else []
                return synthetic, state_summary, ocr_texts, max_nsfw_score, max_nsfl_score

        try:
            response = await self.client.evaluate(
                state=state_summary,
                questions=questions,
                model=target_model,
            )
        except TypeSafeError as exc:
            # Emergency Fallback: AI ตัวใหญ่ล่มครบทุกค่าย — ใช้ผลของ d1
            # ที่เก็บไว้ตัดสินสำรอง (Tier 2) แทนการปล่อยข้อความคำด่าหลุดรอดฟรี
            emergency = build_emergency_fallback_response(d1_result)
            if emergency is None:
                raise
            logger.error(
                "Big LLM failed on every provider (%s: %s) — applying D1 emergency "
                "fallback (choice=%s, noul=%.2f, tier2 punishment)",
                type(exc).__name__,
                sanitize_exception_message(exc),
                d1_result.choice,
                d1_result.noul,
            )
            response = emergency

        # ocr_texts = list of OCR text strings (from tuples)
        ocr_texts = [t for t, _, _ in ocr_results] if ocr_results else []
        return response, state_summary, ocr_texts, max_nsfw_score, max_nsfl_score

    async def _collect_vision_uris(self, message: discord.Message, existing_vision_uris: List[str] | None = None) -> List[str]:
        """รวบรวม base64 thumbnail data URIs ของภาพในข้อความสำหรับ Thumbnail Vision Check.

        ดาวน์โหลดเฉพาะภาพจาก Discord CDN (Anti-SSRF filter ภายใน download_image_bytes),
        ย่อเป็น ≤ VISION_MAX_IMAGE_DIM (384px) JPEG quality=70 แล้วแปลงเป็น data URI.
        เก็บเฉพาะภาพจริง (ไม่ใช่ video/Lottie).
        """
        if not VISION_GROSS_CHECK_ENABLED:
            return existing_vision_uris or []
        uris: List[str] = existing_vision_uris or []
        candidates: List[str] = []

        # image attachments
        for att in getattr(message, "attachments", []) or []:
            filename = getattr(att, "filename", "") or ""
            ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
            if ext in {"png", "jpg", "jpeg", "webp", "gif"}:
                url = getattr(att, "url", None)
                if url:
                    candidates.append(url)

        # embed images (proxy_url preferred)
        for embed in getattr(message, "embeds", []) or []:
            img = getattr(embed, "image", None)
            url = None
            if img:
                url = getattr(img, "proxy_url", None) or getattr(img, "url", None)
            if not url:
                url = getattr(embed, "url", None)
            if url and url.lower().rsplit(".", 1)[-1] in {"png", "jpg", "jpeg", "webp", "gif"}:
                candidates.append(url)

        seen: set = set()
        for url in candidates:
            if url in seen or len(uris) > 3:
                break
            seen.add(url)
            try:
                image_bytes = await download_image_bytes(url, timeout=5.0, max_size=self.max_image_file_size)
                if not image_bytes:
                    continue
                uri = _image_bytes_to_thumbnail_data_uri(image_bytes, VISION_MAX_IMAGE_DIM, 70)
                if uri:
                    uris.append(uri)
            except Exception as exc:
                logger.debug("Vision thumbnail collect failed for %s: %s", url, exc)
        return uris

    async def _prepare_d1_images(
        self,
        message: discord.Message,
        vision_images: Optional[List[str]] = None,
    ) -> Tuple[List[Tuple[str, bytes, str]], bool]:
        """เตรียมภาพไบนารีสำหรับส่งไปยังด่าน System-1 (d1-Omni-2B)

        คืนค่า ``(images, usable)``:
          - ``images``: รายการ (filename, bytes, mime) ที่พร้อมส่งแบบ multipart
            (ไบนารีล้วน — ไม่มี Base64 บนสาย)
          - ``usable``: False เมื่อ **ไม่สามารถ** ส่งภาพเข้า d1 ได้ ต้องข้ามด่าน
            แล้วส่งต่อให้ AI ตัวใหญ่ตัดสินทันที

        กรณีที่ข้ามด่าน d1 (usable=False):
          1. มีภาพใน ``vision_images`` ที่มาจากเว็บต้องใช้ Referer พิเศษ
             (เช่น ``pximg.net`` / pixiv) — ดาวน์โหลดมาไม่ได้โดยไม่มี Referer
          2. เป็นภาพ Storyboard ของวิดีโอที่อยู่ในหน่วยความจำ (base64 data URI)
             และปลายทางไม่รองรับการส่ง Base64
          3. ปลายทางไม่รองรับ ``multipart/form-data`` สำหรับภาพ (ตรวจจาก schema)

        กฎเหล็ก: ห้ามแปลงภาพเป็น Base64 เพื่อส่งไปที่ d1 เด็ดขาด
        """
        images: List[Tuple[str, bytes, str]] = []
        uris = vision_images or []

        # ภาพจากหน่วยความจำ (base64 data URI) — เช่น Storyboard ของวิดีโอ
        # ห้ามส่งไปที่ d1 เพราะปลายทางไม่รองรับ Base64
        for uri in uris:
            if not isinstance(uri, str):
                continue
            lowered = uri.lower()
            if ";base64," in lowered or lowered.startswith("data:"):
                logger.info(
                    "D1 prefilter skipped — message contains in-memory image "
                    "(base64 data URI) which the d1-Omni-2B endpoint does not accept"
                )
                return [], False

        # ภาพจากเว็บภายนอก — ต้องดาวน์โหลดมาเป็นไบนารี (ไม่ใช่ Base64)
        # ข้ามด่าน d1 ถ้าเป็นโดเมนที่ต้องใช้ Referer พิเศษ (pixiv/pximg.net)
        # เพราะดาวน์โหลดโดยไม่มี Referer จะได้ภาพผิด/โดนบล็อก
        candidates: List[Tuple[str, str]] = []
        for att in getattr(message, "attachments", []) or []:
            filename = getattr(att, "filename", "") or "image.png"
            url = getattr(att, "url", None)
            if url:
                candidates.append((url, filename))

        for embed in getattr(message, "embeds", []) or []:
            img = getattr(embed, "image", None)
            url = None
            if img:
                url = getattr(img, "proxy_url", None) or getattr(img, "url", None)
            if not url:
                url = getattr(embed, "url", None)
            if url and url.lower().rsplit(".", 1)[-1] in {"png", "jpg", "jpeg", "webp", "gif"}:
                candidates.append((url, "embed.jpg"))

        for url, filename in candidates:
            try:
                parsed_host = (urlparse(url).hostname or "").lower()
            except Exception:
                parsed_host = ""
            if "pximg.net" in parsed_host or "pixiv.net" in parsed_host:
                logger.info(
                    "D1 prefilter skipped — image from hotlink-protected host %s "
                    "(requires special Referer); forwarding to big LLM",
                    parsed_host,
                )
                return [], False

        # ดาวน์โหลดเป็นไบนารี (ไม่มี Base64) เพื่อส่งแบบ multipart
        seen: set = set()
        for url, filename in candidates:
            if url in seen or len(images) >= 2:
                break
            seen.add(url)
            try:
                image_bytes = await download_image_bytes(
                    url, timeout=5.0, max_size=self.max_image_file_size
                )
            except Exception as exc:
                logger.debug("D1 image download failed for %s: %s", url, exc)
                continue
            if not image_bytes:
                continue
            ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else "png"
            mime = {
                "png": "image/png",
                "jpg": "image/jpeg",
                "jpeg": "image/jpeg",
                "webp": "image/webp",
                "gif": "image/gif",
            }.get(ext, "image/png")
            images.append((filename, image_bytes, mime))

        return images, True

    async def _execute_url_block_action(
        self,
        message: discord.Message,
        guild: discord.Guild,
        settings: GuildSettings,
        blocked_url: str,
    ) -> None:
        """จัดการเมื่อตรวจพบลิงก์ต้องห้ามในเครื่อง (ไม่ต้องเรียก LLM API).

        ลบข้อความ + ส่งเตือนสุภาพภาษาไทยทาง DM + บันทึก mod-log
        """
        try:
            await message.delete()
            logger.info("Deleted blocked-URL message %s in channel #%s", message.id, message.channel.id)
        except discord.NotFound:
            logger.info("Blocked-URL message %s already deleted - skipping", message.id)
        except discord.Forbidden:
            logger.warning("Failed to delete blocked-URL message %s: discord.Forbidden (403)", message.id)
        except discord.HTTPException as exc:
            logger.warning("Failed to delete blocked-URL message %s: %s", message.id, exc)

        # Build DM content
        dm_body = (
            f"## 🛡️ ข้อความของคุณถูกลบใน {guild.name}\n\n"
            f"⚠️ **สาเหตุ**: ส่งลิงก์ที่ไม่ได้รับอนุญาตในเซิร์ฟเวอร์นี้\n"
            f"• **ลิงก์ที่ถูกบล็อก**: `{blocked_url}`\n"
            f"• **สาเหตุ**: โดเมนนี้อยู่ในรายชื่อต้องห้ามของเซิร์ฟเวอร์ หรือเป็นลิงก์เชิญ Discord ที่ปิดกั้นไว้\n\n"
            f"หากคุณคิดว่าเกิดจากความผิดพลาด โปรดติดต่อผู้ดูแลระบบเซิร์ฟเวอร์"
        )
        dm_container = create_container(
            body=dm_body,
            accent_color=0xED4245,
            footer_text=f"เซิร์ฟเวอร์: {guild.name} • Local URL Guard",
        )

        if isinstance(message.author, discord.Member):
            await send_user_dm(message.author, dm_container)

        # Record offense
        await self.db.record_offense(
            guild_id=guild.id,
            user_id=message.author.id,
            channel_id=message.channel.id,
            message_content=message.content,
            state_summary=f"Local URL Guard: blocked {blocked_url}",
            classification="SEVERE_TOXIC",
            confidence=1.0,
            noul=1.0,
            action_taken="URL_BLOCK_DELETE",
            decay_days=OFFENSE_DECAY_DAYS,
        )

        # Mod-log channel
        if settings.mod_log_channel_id:
            mod_channel = guild.get_channel(settings.mod_log_channel_id)
            if mod_channel and isinstance(mod_channel, discord.TextChannel):
                bot_member = guild.me
                perms = mod_channel.permissions_for(bot_member)
                if perms.view_channel and perms.send_messages:
                    alert_body = (
                        f"## 🛡️ TypeSafe Moderation Alert — URL Blocked\n"
                        f"• **User**: {message.author.mention} (`{message.author.id}`)\n"
                        f"• **Channel**: {message.channel.mention}\n"
                        f"• **Action**: URL_BLOCK_DELETE (Local URL Guard — no LLM API)\n"
                        f"• **Blocked URL**: `{blocked_url}`\n\n"
                        f"**Message Content**:\n```{message.content.replace('```', '')[:500]}```\n"
                    )
                    alert_container = create_container(
                        body=alert_body,
                        accent_color=0xED4245,
                        footer_text="TypeSafe Jev System One • Local URL Guard",
                    )
                    action_view = ModLogActionView(
                        offense_id=0,
                        user_id=message.author.id,
                        guild_id=guild.id,
                        container=alert_container,
                        db=self.db,
                    )
                    try:
                        await mod_channel.send(view=action_view)
                    except Exception as exc:
                        logger.warning("Could not send URL block alert to mod-log: %s", exc)

    async def _record_flood_offense(
        self,
        message: discord.Message,
        guild: discord.Guild,
        settings: GuildSettings,
        reason: str,
    ) -> None:
        """บันทึก offense ลง database สำหรับ anti-flood violation."""
        await self.db.record_offense(
            guild_id=guild.id,
            user_id=message.author.id,
            channel_id=message.channel.id,
            message_content=message.content,
            state_summary=f"Anti-Flood Guard: {reason}",
            classification="SEVERE_TOXIC",
            confidence=1.0,
            noul=1.0,
            action_taken="FLOOD_BLOCK_DELETE",
            decay_days=OFFENSE_DECAY_DAYS,
        )

    async def _execute_flood_block_action(
        self,
        message: discord.Message,
        guild: discord.Guild,
        settings: GuildSettings,
        reason: str,
        is_duplicate: bool = False,
    ) -> None:
        """จัดการเมื่อตรวจพบ anti-flood violation (ลบข้อความ + เตือน + mod-log).

        บันทึก add_offense เพียง 1 ครั้งต่อ burst cooldown (10 วินาที)
        เพื่อกันใบเหลืองซ้อนทับเมื่อผู้ใช้สแปมรัวๆ
        """
        user_id = message.author.id
        already_in_cooldown = _is_in_burst_cooldown(user_id)

        try:
            await message.delete()
            logger.info("Deleted flood-spam message %s in channel #%s", message.id, message.channel.id)
        except discord.NotFound:
            logger.info("Flood-spam message %s already deleted - skipping", message.id)
        except discord.Forbidden:
            logger.warning("Failed to delete flood-spam message %s: discord.Forbidden (403)", message.id)
        except discord.HTTPException as exc:
            logger.warning("Failed to delete flood-spam message %s: %s", message.id, exc)

        # Build DM content
        dm_body = (
            f"## 🛡️ ข้อความของคุณถูกลบใน {guild.name}\n\n"
            f"⚠️ **สาเหตุ**: {reason}\n\n"
            f"หากคุณคิดว่าเกิดจากความผิดพลาด โปรดติดต่อผู้ดูแลระบบเซิร์ฟเวอร์"
        )
        dm_container = create_container(
            body=dm_body,
            accent_color=0xED4245,
            footer_text=f"เซิร์ฟเวอร์: {guild.name} • Anti-Flood Guard",
        )

        # ส่ง DM เฉพาะครั้งแรกของระลอกสแปม (กันสแปม DM ซ้อน)
        if isinstance(message.author, discord.Member) and not already_in_cooldown:
            await send_user_dm(message.author, dm_container)

        # บันทึก add_offense เพียง 1 ครั้งต่อ burst cooldown
        if not already_in_cooldown:
            _mark_burst_offense(user_id)
            await self._record_flood_offense(message, guild, settings, reason)

        # Mod-log channel (เฉพาะครั้งแรกของระลอกสแปม)
        if settings.mod_log_channel_id and not already_in_cooldown:
            mod_channel = guild.get_channel(settings.mod_log_channel_id)
            if mod_channel and isinstance(mod_channel, discord.TextChannel):
                bot_member = guild.me
                perms = mod_channel.permissions_for(bot_member)
                if perms.view_channel and perms.send_messages:
                    action_label = "ข้อความซ้ำ" if is_duplicate else "สแปมข้อความรัว"
                    alert_body = (
                        f"## 🛡️ TypeSafe Moderation Alert — Anti-Flood Guard\n"
                        f"• **User**: {message.author.mention} (`{message.author.id}`)\n"
                        f"• **Channel**: {message.channel.mention}\n"
                        f"• **Action**: FLOOD_BLOCK_DELETE (Local Anti-Flood — no LLM API)\n"
                        f"• **เหตุผล**: {reason}\n\n"
                        f"**Message Content**:\n```{message.content.replace('```', '')[:500]}```\n"
                    )
                    alert_container = create_container(
                        body=alert_body,
                        accent_color=0xED4245,
                        footer_text="TypeSafe Jev System One • Anti-Flood Guard",
                    )
                    action_view = ModLogActionView(
                        offense_id=0,
                        user_id=message.author.id,
                        guild_id=guild.id,
                        container=alert_container,
                        db=self.db,
                    )
                    try:
                        await mod_channel.send(view=action_view)
                    except Exception as exc:
                        logger.warning("Could not send flood alert to mod-log: %s", exc)

        if already_in_cooldown:
            logger.debug(
                "User %s in burst cooldown — deleted spam message silently (no add_offense)", user_id
            )

    async def _delete_message_retroactively(self, message: discord.Message, audit_reason: str) -> bool:
        """ลบข้อความย้อนหลัง (Phase 10) — คืนค่า True หากข้อความถูกลบหรือถูกลบไปก่อนแล้ว."""
        try:
            await message.delete()
            await _mark_message_punished(message.id)
            logger.info(
                "Retroactive scan: deleted message %s (%s)", message.id, audit_reason
            )
            return True
        except discord.NotFound:
            # ข้อความถูกลบไปก่อนหน้านี้แล้ว — นับว่าเป้าหมายสำเร็จ
            logger.info("Retroactive scan: message %s already deleted - skipping", message.id)
            return True
        except discord.Forbidden:
            logger.warning(
                "Retroactive scan: failed to delete message %s: discord.Forbidden (403) - "
                "bot needs 'Manage Messages' permission",
                message.id,
            )
            return False
        except discord.HTTPException as exc:
            logger.warning(
                "Retroactive scan: failed to delete message %s: %s", message.id, exc
            )
            return False

    async def _post_retroactive_mod_log(
        self,
        message: discord.Message,
        guild: discord.Guild,
        settings: GuildSettings,
        body: str,
        is_tier1: bool,
    ) -> None:
        """ส่งบันทึกแจ้งโหมดตรวจย้อนหลังไปยังห้อง #mod-log เท่านั้น (ไม่มีปุ่ม action เพราะไม่มี offense record)."""
        if not settings.mod_log_channel_id:
            return
        mod_channel = guild.get_channel(settings.mod_log_channel_id)
        if not mod_channel or not isinstance(mod_channel, discord.TextChannel):
            return
        bot_member = guild.me
        perms = mod_channel.permissions_for(bot_member)
        if not (perms.view_channel and perms.send_messages):
            logger.warning(
                "Retroactive scan: bot lacks permission to post in mod-log channel %s",
                settings.mod_log_channel_id,
            )
            return
        alert_container = create_container(
            body=body,
            accent_color=0xED4245 if is_tier1 else 0xE67E22,
            footer_text="TypeSafe Jev System One • Retroactive Scan (Phase 10)",
        )
        try:
            await mod_channel.send(view=create_container_view(alert_container))
        except Exception as exc:
            logger.warning(
                "Could not send retroactive alert to mod-log channel %s: %s",
                mod_channel.id,
                exc,
            )

    async def _handle_retroactive_flagged(
        self,
        message: discord.Message,
        guild: discord.Guild,
        settings: GuildSettings,
        scan_result: Optional[dict],
        dry_run: bool,
        is_tier1: bool,
        choice: str,
        confidence: float,
        threat_prob: float,
        noul: float,
        max_nsfw_score: float,
        max_nsfl_score: float,
        ns_category: str,
        nsfw_auto: bool,
        has_text: bool,
        has_ocr_text: bool,
        ocr_texts: Optional[List[str]],
    ) -> bool:
        """Phase 10: จัดการข้อความที่ถูกปักธงในโหมดตรวจย้อนหลัง (กฎเหล็ก).

        - dry_run=True: ตรวจครบทุกด่านแล้วคืนผลสรุปเท่านั้น — ห้ามลบข้อความ
          ห้ามส่งแจ้งเตือนในห้อง ห้ามส่ง DM ห้ามสั่ง Timeout และห้ามบวกแต้ม
          ในฐานข้อมูลเด็ดขาด
        - dry_run=False: ลบข้อความ + ส่งบันทึกแจ้งห้อง #mod-log เท่านั้น —
          ห้ามสั่ง member.timeout() ห้ามตอบกลับเตือนในห้องแชท (กันห้องรก)
          และห้ามบวกแต้มโทษสะสมย้อนหลัง (ข้อความย้อนหลังห้าม Timeout เด็ดขาด
          ตามนโยบาย RETROACTIVE_NO_TIMEOUT_MINUTES)
        """
        tier_label = "Tier 1 (High Threat)" if is_tier1 else "Tier 2 (Medium Threat)"
        source_label = (
            ns_category if (nsfw_auto and ns_category in ("NSFW", "NSFL")) else "AI"
        )
        reason = f"{source_label} {choice} (Threat: {threat_prob:.2f}, Conf: {confidence:.2f})"
        content_preview = _retroactive_content_preview(
            message=message,
            has_text=has_text,
            has_ocr_text=has_ocr_text,
            ocr_texts=ocr_texts,
            ns_category=ns_category,
            nsfw_auto=nsfw_auto,
            max_unsafe_score=max(max_nsfw_score, max_nsfl_score),
        )

        if scan_result is not None:
            scan_result.update(
                {
                    "flagged": True,
                    "prefiltered": False,
                    "tier": tier_label,
                    "choice": choice,
                    "reason": reason,
                    "nsfw_score": max_nsfw_score,
                    "nsfl_score": max_nsfl_score,
                    "message_id": message.id,
                    "deleted": False,
                }
            )

        if dry_run:
            logger.info(
                "Retroactive DRY-RUN: message %s flagged as %s (%s) — no action taken",
                message.id,
                tier_label,
                reason,
            )
            return False

        deleted = await self._delete_message_retroactively(message, reason)
        if scan_result is not None:
            scan_result["deleted"] = deleted

        body = _build_retroactive_mod_log_body(
            message=message,
            is_tier1=is_tier1,
            choice=choice,
            confidence=confidence,
            threat_prob=threat_prob,
            noul=noul,
            max_nsfw_score=max_nsfw_score,
            max_nsfl_score=max_nsfl_score,
            ns_category=ns_category,
            content_preview=content_preview,
            deleted=deleted,
        )
        await self._post_retroactive_mod_log(message, guild, settings, body, is_tier1)
        return True

    async def handle_message(
        self,
        message: discord.Message,
        retroactive: bool = False,
        dry_run: bool = False,
        scan_result: Optional[dict] = None,
    ) -> bool:
        """Process a message through the moderation pipeline.

        Returns True if a moderation action was taken (message deleted),
        or False if message was allowed through (Tier 3 or error).

        Uses mid-air dedup lock per message.id to prevent on_message and
        on_message_edit from punishing the same message twice.

        Phase 10 (Retroactive Scan):
            retroactive: True = โหมดตรวจย้อนหลัง (Startup Catch-up / /scan-history) —
                ข้าม Anti-Flood Guard 100% และห้ามสั่ง Timeout / เตือนในห้อง / ส่ง DM /
                บวกแต้มโทษสะสมเด็ดขาด (ลบข้อความ + แจ้ง mod-log เท่านั้น)
            dry_run: True = ตรวจครบทุกด่านแต่ "รายงานอย่างเดียว" ไม่แตะต้องข้อความ
                หรือฐานข้อมูลใดๆ (ใช้คู่กับ retroactive=True)
            scan_result: dict เปล่า (optional) — จะถูกเติมผลสรุปการตรวจ
                (flagged / tier / choice / reason / nsfw_score / nsfl_score /
                prefiltered / deleted / message_id) เพื่อให้ผู้เรียกนำไปสรุปรายงาน
                และคุมความเร็วการสแกน (pace) ได้โดยไม่กระทบค่าที่คืนกลับ
        """
        # ------------------------------------------------------------------
        # Mid-air dedup: acquire per-message lock; skip if already punished
        # ------------------------------------------------------------------
        lock = await _get_message_lock(message.id)
        async with lock:
            if await _is_message_punished(message.id):
                logger.debug("Message %s already punished — skipping duplicate handling", message.id)
                return False

        # ------------------------------------------------------------------
        # Declare ALL variables up front so NSFW fast-path and LLM path
        # both leave every variable defined for the punishment/DM/mod-log
        # section below. Prevents UnboundLocalError.
        # ------------------------------------------------------------------
        guild = None
        settings = None
        response = None
        state_summary = ""
        ocr_texts: Optional[List[str]] = []
        vision_images: Optional[List[str]] = None
        max_unsafe_score = 0.0
        max_nsfw_score = 0.0
        max_nsfl_score = 0.0
        video_ocr_results: Optional[List[Tuple[str, float, float]]] = None
        sticker_names: List[str] = []

        has_text = False
        has_ocr_text = False
        choice = "POLITE"
        confidence = 0.0
        noul = 0.0
        threat_prob = 0.0
        is_tier1 = False
        is_tier2 = False
        politeness_result = None
        action_result = None
        content_preview = "[ไม่มีข้อความ]"
        dm_body = ""
        dm_container = None
        dm_delivered = False
        offense_id = 0
        current_offense_num = 1
        action_taken = ""
        timeout_minutes = 0
        accent_color = 0xE67E22
        tier_label = "Tier 3 (Allowed)"
        tier_label_thai = "ระดับต่ำ (ปลอดภัย)"
        warning_headline = ""
        clean_content = ""
        alert_body = ""
        alert_container = None
        action_view = None
        _nsfw_auto_action = False

        # 1. Ignore bots & DMs
        if message.author.bot or not message.guild:
            return False

        # 1b. Ignore channels in IGNORED_CHANNEL_IDS (including thread parent_id)
        effective_channel_id = message.channel.id
        parent_id = getattr(message.channel, "parent_id", None)
        if effective_channel_id in _IGNORED_CHANNEL_SET or (
            parent_id is not None and parent_id in _IGNORED_CHANNEL_SET
        ) or (
            guild is not None
            and effective_channel_id in _DB_IGNORED_CHANNELS.get(guild.id, set())
        ) or (
            guild is not None
            and parent_id is not None
            and parent_id in _DB_IGNORED_CHANNELS.get(guild.id, set())
        ):
            logger.debug(
                "Skip moderation — channel %s (parent=%s) is in IGNORED_CHANNEL_IDS",
                effective_channel_id,
                parent_id,
            )
            return False

        # 2. Retrieve guild settings
        guild = message.guild
        settings = await self.db.get_guild_settings(guild.id)

        # 2c. Local Anti-Flood & Mention Guard (ค่า API = 0) — ตรวจก่อน URL Guard / Pre-filter
        # Skip flood re-check if this message ID was already processed (e.g. delayed
        # embed preview re-invokes handle_message via on_message_edit). Without this
        # guard, the same message would increment the flood counter twice and could
        # be falsely flagged as spam.
        channel_perms = message.channel.permissions_for(message.author) if hasattr(message.channel, "permissions_for") else None
        if retroactive:
            # Phase 10: กฎเหล็กโหมดตรวจย้อนหลัง — ข้าม Anti-Flood Guard 100%
            # เพราะการดึงข้อความย้อนหลังมาตรวจติดๆ กันจะทำให้ตัวจับเวลา
            # time.monotonic() เข้าใจผิดว่าเป็นสแปมรัว
            logger.debug(
                "Retroactive scan: skipping Anti-Flood Guard for message %s", message.id
            )
        elif message.id not in _FLOOD_ALREADY_CHECKED:
            flood_reason = await _check_anti_flood(message, channel_perms)
            if flood_reason:
                logger.warning(
                    "Anti-Flood blocked message %s in guild %s: %s",
                    message.id,
                    guild.id,
                    flood_reason,
                )
                is_duplicate = "ซ้ำ" in flood_reason
                await self._execute_flood_block_action(message, guild, settings, flood_reason, is_duplicate)
                await _mark_message_punished(message.id)
                return True
            # Mark as checked only when flood check passes (no block). Punished
            # messages are already tracked by _PUNISHED_MESSAGE_LRU mid-air dedup.
            _FLOOD_ALREADY_CHECKED.add(message.id)
            _flood_prune_if_needed()
            await _prune_message_locks()

        # 3. STRICT: skip messages in mod_log_channel_id channel (before OCR and API)
        if settings.mod_log_channel_id and message.channel.id == settings.mod_log_channel_id:
            logger.debug("Skip moderation — message is in mod-log channel %s", message.channel.id)
            return False

        # 3b. Local URL Guard — blocked domains / Discord invites (no LLM API cost)
        channel_perms = message.channel.permissions_for(message.author) if hasattr(message.channel, "permissions_for") else None
        blocked_url = await _extract_blocked_url(
            message,
            channel_id=effective_channel_id,
            guild=guild,
            author_permissions=channel_perms,
        )
        if blocked_url:
            logger.warning(
                "Local URL Guard blocked message %s in guild %s: %s",
                message.id,
                guild.id,
                blocked_url,
            )
            if retroactive:
                # Phase 10: โหมดย้อนหลัง — ลบจริง + แจ้ง mod-log เท่านั้น
                # (ห้าม DM / ห้ามบวกแต้ม / ห้าม Timeout เด็ดขาด)
                if dry_run:
                    if scan_result is not None:
                        scan_result.update(
                            {
                                "flagged": True,
                                "prefiltered": False,
                                "tier": "Tier 1 (High Threat)",
                                "choice": "URL_BLOCK",
                                "reason": f"Local URL Guard: {blocked_url}",
                                "nsfw_score": 0.0,
                                "nsfl_score": 0.0,
                                "message_id": message.id,
                                "deleted": False,
                            }
                        )
                    return False
                deleted = await self._delete_message_retroactively(
                    message, f"Retroactive URL Guard: {blocked_url}"
                )
                if scan_result is not None:
                    scan_result.update(
                        {
                            "flagged": True,
                            "prefiltered": False,
                            "tier": "Tier 1 (High Threat)",
                            "choice": "URL_BLOCK",
                            "reason": f"Local URL Guard: {blocked_url}",
                            "nsfw_score": 0.0,
                            "nsfl_score": 0.0,
                            "message_id": message.id,
                            "deleted": deleted,
                        }
                    )
                await self._post_retroactive_mod_log(
                    message,
                    guild,
                    settings,
                    _build_retroactive_mod_log_body(
                        message=message,
                        is_tier1=True,
                        choice="URL_BLOCK",
                        confidence=1.0,
                        threat_prob=1.0,
                        noul=1.0,
                        max_nsfw_score=0.0,
                        max_nsfl_score=0.0,
                        ns_category="n/a",
                        content_preview=(message.content or "").replace("```", "")[:500],
                        deleted=deleted,
                        extra_line=f"• **สาเหตุ**: Local URL Guard — `{blocked_url}`",
                    ),
                    is_tier1=True,
                )
                return True
            await self._execute_url_block_action(message, guild, settings, blocked_url)
            await _mark_message_punished(message.id)
            return True

        # ------------------------------------------------------------------
        # Phase 2: Video & Sticker Moderation (disk-streaming, ultra-low-RAM)
        # ตรวจสอบวิดีโอแนบและสติกเกอร์ก่อนเรียก LLM API
        # ------------------------------------------------------------------
        # Process video attachments (disk-streaming, Semaphore(1))
        if self.enable_image_moderation and self.video_moderation_enabled:
            video_ocr_results = await extract_video_from_message(
                message,
                timeout=5.0,
                max_size_mb=MAX_VIDEO_SIZE_MB,
                user_id=message.author.id,
                video_moderation_enabled=self.video_moderation_enabled,
            )
            if video_ocr_results:
                combined_video_text = " ".join(t for t, _, _, _ in video_ocr_results if t).strip()
                for _, nf, fl, storyboard_uri in video_ocr_results:
                    max_nsfw_score = max(max_nsfw_score, nf)
                    max_nsfl_score = max(max_nsfl_score, fl)
                    # Collect video storyboard into vision_images
                    if storyboard_uri:
                        vision_images = vision_images or []
                        vision_images.append(storyboard_uri)
                max_unsafe_score = max(max_nsfw_score, max_nsfl_score)
                if combined_video_text:
                    ocr_texts = ocr_texts or []
                    ocr_texts.append(combined_video_text)

        # Process stickers (extract names for context, scan images via normal pipeline)
        if STICKER_MODERATION_ENABLED:
            sticker_names = extract_sticker_names(message)
            # Sticker images are already processed by extract_media_from_message
            # (sticker URLs go through the same image OCR+NSFW pipeline)

        # 4. Local pre-filter: safe short content never calls API (saves quota)
        # IRON RULE: Never skip when message has attachments, embeds, stickers, or URLs
        has_attachments = bool(message.attachments)
        has_embeds = bool(message.embeds)
        has_stickers = bool(getattr(message, "stickers", None))
        # Phase 9: URL ต้องตรวจจากข้อความที่ sanitize แล้ว + รวม snapshot/poll
        _scan_content = normalize_text(message.content or "")
        _snapshot_text = _extract_snapshot_text(message)
        _poll_text = _extract_poll_text(message)
        _hidden_text = " ".join(t for t in (_snapshot_text, _poll_text) if t)
        _all_text = f"{_scan_content} {_hidden_text}".lower()
        has_url = "http://" in _all_text or "https://" in _all_text
        # Phase 9: ข้อความที่มี snapshot หรือ poll ห้ามถูก pre-filter ข้ามเด็ดขาด
        has_hidden_payload = _message_has_hidden_payload(message)
        if (
            message.content.strip()
            and _is_locally_safe_content(message.content)
            and not has_attachments
            and not has_embeds
            and not has_stickers
            and not has_url
            and not has_hidden_payload
        ):
            logger.debug(
                "Skip API call — locally safe content: %r", message.content[:80]
            )
            if scan_result is not None:
                scan_result.update(
                    {
                        "flagged": False,
                        "prefiltered": True,
                        "skipped": "safe_prefilter",
                        "tier": "Prefilter (Safe)",
                        "choice": "POLITE",
                        "reason": "Locally safe content — no API call",
                        "nsfw_score": 0.0,
                        "nsfl_score": 0.0,
                        "message_id": message.id,
                        "deleted": False,
                    }
                )
            return False

        # ------------------------------------------------------------------
        # Age-Restricted 18+ bypass — ข้ามได้เฉพาะ nsfw_score เท่านั้น
        # ห้ามข้าม nsfl_score และภาพอุจาดตาเด็ดขาด (กฏเหล็ก: ภาพเลือด/ศพ/สิ่งปฏิกูล
        # ต้องถูกลบทุกห้องรวมถึงห้อง 18+).
        # ------------------------------------------------------------------
        skip_nsfw = False
        if _config.ALLOW_NSFW_IN_AGE_RESTRICTED:
            try:
                if getattr(message.channel, "is_nsfw", lambda: False)():
                    skip_nsfw = True
                    logger.info(
                        "NSFW detection SCORE bypassed for age-restricted channel %s "
                        "(NSFL/gore still enforced)",
                        message.channel.id,
                    )
            except Exception as exc:
                logger.warning("Error checking age-restricted channel: %s", exc)

        # ------------------------------------------------------------------
        # Extract OCR + NSFW/NSFL FIRST (before LLM) so we can skip LLM entirely
        # when NSFL/NSFW threshold is exceeded — ZERO LLM HTTP requests in that case.
        # สแกนภาพเสมอ (ทั้งภาพและวิดีโอ) แม้ในห้อง 18+ — การข้าม nsfw_score ทำที่ขั้น
        # ตัดสินใจ (step ด้านล่าง) ไม่ใช่ข้ามการสแกน.
        # ------------------------------------------------------------------
        ocr_results: Optional[List[Tuple[str, float, float]]] = None
        if self.enable_image_moderation:
            ocr_results = await extract_media_from_message(
                message,
                max_images=self.max_images_per_message,
                timeout=5.0,
                max_size=self.max_image_file_size,
                user_id=message.author.id,
            )

        # Combine all OCR text and take max NSFW/NSFL scores across images
        combined_ocr_text = ""
        if ocr_results:
            combined_ocr_text = " ".join(t for t, _, _ in ocr_results if t).strip()
            for _, nfw, nfl in ocr_results:
                max_nsfw_score = max(max_nsfw_score, nfw)
                max_nsfl_score = max(max_nsfl_score, nfl)
            max_unsafe_score = max(max_nsfw_score, max_nsfl_score)

        # Log NSFW score for terminal visibility
        if max_nsfw_score > 0:
            logger.info(
                "NSFW unsafe_score: %.4f (threshold=%.2f) for message %s in guild %s",
                max_nsfw_score,
                NSFW_THRESHOLD,
                message.id,
                guild.id if guild else "DM",
            )
        if max_nsfl_score > 0:
            logger.info(
                "NSFL gross_score: %.4f (suggestive=%.2f, severe=%.2f) for message %s in guild %s",
                max_nsfl_score,
                NSFL_SUGGESTIVE_THRESHOLD,
                NSFL_SEVERE_THRESHOLD,
                message.id,
                guild.id if guild else "DM",
            )

        # ห้อง 18+: ล้าง nsfw_score ออก (ตั้งเป็น 0) แต่คง nsfl_score ไว้ จึงจัดการ
        # ได้ใน tier decision ด้านล่างโดยไม่ต้องแยก branch (NSFL ยังทำงานเต็มรูปแบบ).
        effective_nsfw = max_nsfw_score if not skip_nsfw else 0.0

        # Skip API call ONLY if: no text, no OCR text, AND NSFW < gray zone low
        # (considering skip_nsfw) AND NSFL < gray zone low — clean image.
        # Phase 9: ข้อความที่ถูก forward หรือโพล มี "เนื้อหา" ที่ต้องตรวจ
        _has_snapshot_text = _extract_snapshot_text(message) is not None
        _has_poll_text = _extract_poll_text(message) is not None
        if (not VISION_GROSS_CHECK_ENABLED or not vision_images) \
                and not message.content.strip() and not combined_ocr_text \
                and not _has_snapshot_text and not _has_poll_text \
                and effective_nsfw < NSFW_GRAY_ZONE_LOW and max_nsfl_score < NSFW_GRAY_ZONE_LOW:
            logger.info(
                "Skip API call — clean image (nsfw=%.4f nsfl=%.4f < %.2f) and no text for message %s in guild %s",
                effective_nsfw,
                max_nsfl_score,
                NSFW_GRAY_ZONE_LOW,
                message.id,
                guild.id if guild else "DM",
            )
            return False

        # ------------------------------------------------------------------
        # NSFL / Gore Tier Decision — ตรวจก่อน NSFW, ทำงานเต็มรูปแบบในทุกห้อง (รวม 18+)
        # ------------------------------------------------------------------
        ns_auto_action = False
        ns_choice = "POLITE"
        ns_confidence = 0.0
        ns_noul = 0.0
        ns_tier1 = False
        ns_tier2 = False
        ns_category = "n/a"

        # --- NSFL (Gore/disgusting) — ตรวจก่อน NSFW, ไม่ถูกข้ามในห้อง 18+ ---
        if ENABLE_NSFW_DETECTION and max_nsfl_score >= NSFL_SUGGESTIVE_THRESHOLD:
            ns_category = "NSFL"
            ns_auto_action = True
            if max_nsfl_score >= NSFL_SEVERE_THRESHOLD:
                ns_choice = "SEVERE_TOXIC"
                ns_confidence = max_nsfl_score
                ns_noul = 1.0
                ns_tier1 = True
                ns_tier2 = False
                logger.warning(
                    "NSFL SEVERE (nsfl=%.4f >= %.2f) — auto Tier 1 SEVERE_TOXIC, skipping LLM API",
                    max_nsfl_score, NSFL_SEVERE_THRESHOLD,
                )
            else:
                ns_choice = "IMPOLITE"
                ns_confidence = max_nsfl_score
                ns_noul = 0.0
                ns_tier1 = False
                ns_tier2 = True
                logger.warning(
                    "NSFL SUGGESTIVE (nsfl=%.4f >= %.2f) — auto Tier 2 IMPOLITE, skipping LLM API",
                    max_nsfl_score, NSFL_SUGGESTIVE_THRESHOLD,
                )
        elif ENABLE_NSFW_DETECTION and effective_nsfw >= NSFW_THRESHOLD:
            # --- NSFW — ในห้อง 18+ effective_nsfw ถูกตั้งเป็น 0 แล้ว จึงไม่ทำงาน ---
            ns_category = "NSFW"
            ns_auto_action = True
            if effective_nsfw >= NSFW_SEVERE_THRESHOLD:
                ns_choice = "SEVERE_TOXIC"
                ns_confidence = effective_nsfw
                ns_noul = 1.0
                ns_tier1 = True
                ns_tier2 = False
                logger.warning(
                    "NSFW SEVERE (nsfw=%.4f >= %.2f) — auto Tier 1, skipping LLM API",
                    effective_nsfw, NSFW_SEVERE_THRESHOLD,
                )
            else:
                ns_choice = "IMPOLITE"
                ns_confidence = effective_nsfw
                ns_noul = 0.0
                ns_tier1 = False
                ns_tier2 = True
                logger.warning(
                    "NSFW SUGGESTIVE (nsfw=%.4f >= %.2f) — auto Tier 2, skipping LLM API",
                    effective_nsfw, NSFW_THRESHOLD,
                )

        # ------------------------------------------------------------------
        # NSFL/NSFW Tier Decision (auto without LLM API). ns_auto_action ถูกตั้ง
        # ไว้แล้วจากบล็อก NSFL/NSFW ด้านบน — ใช้ _NsResult marker ต่อลงไป.
        # ------------------------------------------------------------------
        if ns_auto_action:
            # Build a minimal response-like object for downstream tier handling
            class _NsResult:
                choice = ns_choice
                confidence = ns_confidence
                probabilities = {ns_choice: ns_confidence}

            class _NsAction:
                noul = ns_noul

            politeness_result = _NsResult()
            action_result = _NsAction()
            threat_prob = ns_confidence
            is_tier1 = ns_tier1
            is_tier2 = ns_tier2
            choice = ns_choice
            confidence = ns_confidence
            noul = ns_noul

            # Extract embed text for state_summary even in NSFW/NSFL fast-path
            embed_text = _extract_embed_text(message)
            parts = []
            if embed_text:
                parts.append(f"[ข้อความตัวอย่างจากลิงก์ที่แนบ]: {embed_text}")
            if sticker_names:
                parts.append(f"[สติกเกอร์ที่แนบ]: {', '.join(sticker_names)}")
            video_text = " ".join(t for t, _, _, _ in (video_ocr_results or []) if t).strip()
            if video_text:
                parts.append(f"[ข้อความจากวิดีโอ]: {video_text}")
            if parts:
                state_summary = "\n".join(parts) + "\n[ไม่มีข้อความพิมพ์ในข้อความ]"
            else:
                state_summary = "[ไม่มีข้อความและไม่มีสื่อภาพประกอบ]"

            # Skip the LLM response block below by setting response to a marker
            _nsfw_auto_action = True
        else:
            _nsfw_auto_action = False

            # 5. Evaluate with TypeSafe AI inside try/except block
            try:
                # Combine video OCR text
                video_ocr_text = " ".join(t for t, _, _, _ in (video_ocr_results or []) if t).strip()
                # Thumbnail Vision Check: เก็บ thumbnail base64 (ถ้าเปิดใช้) เพื่อแนบ
                # ร่วมกับข้อความในรอบเดียว ตรวจภาพอุจาดตาไร้ตัวอักษรได้โดยไม่เสีย API เบิ้ล
                vision_images = await self._collect_vision_uris(message, existing_vision_uris=vision_images)

                # Log Vision check before API call (only when vision images are attached)
                if vision_images:
                    logger.info(
                        "Sending Vision check to LLM (vision_images=%d, max_nsfw=%.4f, max_nsfl=%.4f)",
                        len(vision_images), max_nsfw_score, max_nsfl_score,
                    )

                # ALWAYS evaluate via LLM — text-only messages must reach the API too.
                # vision_images may be empty (plain text) but the moderation call is still required.
                response, state_summary, ocr_texts_from_api, _nsfw_api, _nsfl_api = await self.evaluate_message(
                    message, settings,
                    precomputed_ocr_results=ocr_results,
                    sticker_names=sticker_names,
                    video_ocr_text=video_ocr_text,
                    vision_images=vision_images,
                )
                max_nsfw_score = max(max_nsfw_score, _nsfw_api or 0.0)
                max_nsfl_score = max(max_nsfl_score, _nsfl_api or 0.0)
                ocr_texts = ocr_texts_from_api or []
            except TypeSafeError as exc:
                # TypeSafeError มักมาจาก upstream (503/502 ฯลฯ) — บันทึกเป็น
                # บรรทัดเดียวที่สะอาด ไม่พ่น Traceback ยาว (หน้า HTML ของ
                # Cloudflare ยาวหลายร้อยบรรทัดและมี IP เซิร์ฟเวอร์ติดอยู่)
                logger.error(
                    "TypeSafe AI evaluation failed for message %s: %s: %s",
                    message.id,
                    type(exc).__name__,
                    sanitize_exception_message(exc),
                )
                await self._handle_evaluation_failure(guild, settings, exc)
                if scan_result is not None:
                    scan_result.update(
                        {
                            "flagged": False,
                            "prefiltered": False,
                            "skipped": "evaluation_failed",
                            "tier": "Unknown",
                            "choice": "n/a",
                            "reason": f"Evaluation failed: {sanitize_exception_message(exc)}",
                            "nsfw_score": max_nsfw_score,
                            "nsfl_score": max_nsfl_score,
                            "message_id": message.id,
                            "deleted": False,
                        }
                    )
                return False
            except Exception as exc:
                logger.exception("TypeSafe AI evaluation encountered an error for message %s: %s", message.id, exc)
                await self._handle_evaluation_failure(guild, settings, exc)
                if scan_result is not None:
                    scan_result.update(
                        {
                            "flagged": False,
                            "prefiltered": False,
                            "skipped": "evaluation_failed",
                            "tier": "Unknown",
                            "choice": "n/a",
                            "reason": f"Evaluation failed: {sanitize_exception_message(exc)}",
                            "nsfw_score": max_nsfw_score,
                            "nsfl_score": max_nsfl_score,
                            "message_id": message.id,
                            "deleted": False,
                        }
                    )
                return False

            if not response:
                return False

            # Allow messages with no text but with OCR text, video OCR, sticker names, or embed text to proceed
            has_text = bool(message.content and message.content.strip())
            has_ocr_text = bool(ocr_texts and any(t.strip() for t in ocr_texts))
            has_embed_text = bool(_extract_embed_text(message))
            # has_sticker_or_video: check for sticker names OR video with OCR text OR video storyboard
            has_sticker_or_video = bool(sticker_names) or bool(video_ocr_results and (any(t.strip() for t, _, _, _ in video_ocr_results) or any(sb for _, _, _, sb in video_ocr_results if sb)))
            if not has_text and not has_ocr_text and not has_embed_text and not has_sticker_or_video:
                return False

            politeness_result = response.questions.get("politeness_classification")
            action_result = response.questions.get("requires_immediate_action")

            if not politeness_result:
                return False

            choice = politeness_result.choice or "POLITE"
            confidence = politeness_result.confidence
            noul = getattr(action_result, "noul", 0.0) if action_result else 0.0

            # Calculate combined threat probability from probabilities dictionary
            probs = getattr(politeness_result, "probabilities", {}) or {}
            if probs and ("IMPOLITE" in probs or "SEVERE_TOXIC" in probs):
                threat_prob = float(probs.get("IMPOLITE", 0.0) + probs.get("SEVERE_TOXIC", 0.0))
            else:
                threat_prob = confidence if choice in ["IMPOLITE", "SEVERE_TOXIC"] else 0.0

            # Tier Decision Logic: use threat_prob for sensitivity thresholds
            is_tier1 = (threat_prob >= settings.tier1_threshold and choice in ["IMPOLITE", "SEVERE_TOXIC"]) or (noul >= settings.tier1_threshold)
            is_tier2 = (settings.tier2_threshold <= threat_prob < settings.tier1_threshold and choice in ["IMPOLITE", "SEVERE_TOXIC"]) and not is_tier1

        # Log AI/NSFW/NSFL decision for terminal visibility
        ocr_count = sum(1 for t in (ocr_texts or []) if t.strip())
        tier_label = "Tier 1 (High Threat)" if is_tier1 else ("Tier 2 (Medium Threat)" if is_tier2 else "Tier 3 (Allowed)")
        decision_source = "NSFL" if (ns_category == "NSFL" and _nsfw_auto_action) else ("NSFW" if _nsfw_auto_action else "AI")
        logger.info(
            "%s Decision | Guild: %s | Channel: #%s | User: %s (%s) | OCR Texts: %d | Choice: %s | Confidence: %.2f | Threat: %.2f | Noul: %.2f | NSFW: %.4f | NSFL: %.4f | Result: %s",
            decision_source,
            guild.id,
            getattr(message.channel, "name", "unknown"),
            message.author.id,
            message.author.name,
            ocr_count,
            choice,
            confidence,
            threat_prob,
            noul,
            max_nsfw_score,
            max_nsfl_score,
            tier_label,
        )

        # 4. Handle recovery notice if service was previously in an outage state
        await self._handle_evaluation_success(guild, settings)

        # Tier 3 — Low Confidence / Legitimate: Allow through
        if not is_tier1 and not is_tier2:
            if scan_result is not None:
                scan_result.update(
                    {
                        "flagged": False,
                        "prefiltered": False,
                        "tier": "Tier 3 (Allowed)",
                        "choice": choice,
                        "reason": "Legitimate content (low threat)",
                        "nsfw_score": max_nsfw_score,
                        "nsfl_score": max_nsfl_score,
                        "message_id": message.id,
                        "deleted": False,
                    }
                )
            return False

        # 5. Execute Action: Delete message immediately with Audit Log reason
        tier_label = "Tier 1 (High Threat)" if is_tier1 else "Tier 2 (Medium Threat)"
        if retroactive:
            # Phase 10: ท่อจัดการโทษแบบย้อนหลัง (กฎเหล็กอยู่ใน _handle_retroactive_flagged)
            return await self._handle_retroactive_flagged(
                message=message,
                guild=guild,
                settings=settings,
                scan_result=scan_result,
                dry_run=dry_run,
                is_tier1=is_tier1,
                choice=choice,
                confidence=confidence,
                threat_prob=threat_prob,
                noul=noul,
                max_nsfw_score=max_nsfw_score,
                max_nsfl_score=max_nsfl_score,
                ns_category=ns_category,
                nsfw_auto=_nsfw_auto_action,
                has_text=has_text,
                has_ocr_text=has_ocr_text,
                ocr_texts=ocr_texts,
            )
        if _nsfw_auto_action and ns_category in ("NSFL", "NSFW"):
            audit_reason = (
                f"TypeSafe AI {tier_label}: {ns_category} {choice} "
                f"(score: {max_unsafe_score:.2f}, NSFL: {max_nsfl_score:.2f}, NSFW: {max_nsfw_score:.2f})"
            )
        else:
            audit_reason = f"TypeSafe AI {tier_label}: {choice} (Threat: {threat_prob:.2f}, Conf: {confidence:.2f}, Noul: {noul:.2f})"
        # Delete message FIRST before any other action (timeout, DM, mod-log)
        try:
            await message.delete()
            await _mark_message_punished(message.id)
            logger.info("Deleted offending message %s in channel #%s", message.id, message.channel.id)
        except discord.NotFound:
            # Message already deleted - skip silently
            logger.info("Message %s already deleted - skipping", message.id)
        except discord.Forbidden as exc:
            # 403 Forbidden - bot lacks "Manage Messages" permission
            logger.warning("Failed to delete message %s: discord.Forbidden (403) - bot needs 'Manage Messages' permission", message.id)
        except discord.HTTPException as exc:
            # Other HTTP errors
            logger.warning("Failed to delete message %s: %s", message.id, exc)

        # 6. Progressive Escalation Ladder based on user's active offense count
        prior_active_count = await self.db.get_active_offense_count(guild.id, message.author.id)
        current_offense_num = prior_active_count + 1

        action_taken = ""
        timeout_minutes = 0
        accent_color = 0xED4245 if is_tier1 else 0xE67E22

        if current_offense_num == 1:
            action_taken = "WARN_1_DM"
            warning_headline = (
                "⚠️ **คำเตือนครั้งที่ 1**: ข้อความของคุณถูกลบโดยระบบกลั่นกรองอัตโนมัติ เนื่องจากพบคำพูดไม่สุภาพหรือก้าวร้าว\n"
                "โปรดทบทวนกฎของเซิร์ฟเวอร์ การกระทำผิดซ้ำจะส่งผลให้ถูกพักแชทชั่วคราวและแบนจากเซิร์ฟเวอร์"
            )
        elif current_offense_num == 2:
            action_taken = "WARN_2_DM"
            warning_headline = (
                "⚠️ **คำเตือนครั้งที่ 2 (คำเตือนสุดท้าย)**: นี่เป็นการกระทำผิดครั้งที่ **2** ของคุณในเซิร์ฟเวอร์นี้\n"
                "การกระทำผิดครั้งต่อไปจะส่งผลให้ถูกพักแชททันที"
            )
        elif current_offense_num == 3:
            timeout_minutes = settings.first_timeout_minutes
            action_taken = f"TIMEOUT_{timeout_minutes}M"
            warning_headline = (
                f"⏱️ **ถูกพักแชทชั่วคราว (การกระทำผิดครั้งที่ 3)**: คุณถูกพักแชทเป็นเวลา **{timeout_minutes} นาที**\n"
                "การกระทำผิดครั้งต่อไปจะส่งผลให้ถูกพักแชทนานขึ้น หรือถูกแบนถาวรจากเซิร์ฟเวอร์"
            )
        else:
            timeout_minutes = settings.subsequent_timeout_minutes
            action_taken = f"TIMEOUT_{timeout_minutes}M"
            warning_headline = (
                f"⏱️ **พักแชทเพิ่มเติม (การกระทำผิดครั้งที่ {current_offense_num})**: คุณถูกพักแชทเป็นเวลา **{timeout_minutes} นาที**\n"
                "หากคุณคิดว่าเกิดจากความผิดพลาด โปรดติดต่อผู้ดูแลระบบเซิร์ฟเวอร์"
            )

        tier_label_thai = "ระดับสูง (ภัยคุกคามมาก)" if is_tier1 else "ระดับกลาง (ภัยคุกคามปานกลาง)"
        if _nsfw_auto_action and not has_text and not has_ocr_text:
            if ns_category == "NSFL":
                content_preview = f"ภาพสยดสยอง/อุจาดตา (NSFL) score: {max_unsafe_score:.2f} — ต้องถูกลบทุกห้องรวมถึง 18+"
            else:
                content_preview = f"รูปภาพไม่เหมาะสม/ล่อแหลม NSFW score: {max_unsafe_score:.2f}"
        elif has_text:
            content_preview = message.content[:200]
        elif has_ocr_text and ocr_texts:
            combined_ocr = " ".join(t for t in ocr_texts if t.strip())
            content_preview = f"[รูปภาพ/GIF] ข้อความในภาพ: {combined_ocr[:200]}"
        else:
            content_preview = "[ไม่มีข้อความ]"
        dm_body = (
            f"## 🛡️ ข้อความของคุณถูกลบใน {guild.name}\n"
            f"{warning_headline}\n\n"
            f"• **หมวดหมู่การละเมิด**: `{choice}`\n"
            f"• **ระดับความรุนแรง**: {tier_label_thai}\n"
            + (f"• **หมวดภาพ**: `{ns_category}` (ภาพสยดสยอง/อุจาดตา)\n" if ns_category == "NSFL" else "\n")
            + f"**ข้อความที่ถูกลบ**:\n```{content_preview}```"
        )
        dm_container = create_container(
            body=dm_body,
            accent_color=accent_color,
            footer_text=f"เซิร์ฟเวอร์: {guild.name} • การละเมิดครั้งที่ {current_offense_num}",
        )

        # Apply timeout if applicable (written to Server Audit Log)
        if timeout_minutes > 0 and isinstance(message.author, discord.Member):
            try:
                await message.author.timeout(
                    datetime.timedelta(minutes=timeout_minutes),
                    reason=f"{audit_reason} | Offense #{current_offense_num}",
                )
            except Exception as exc:
                logger.warning("Failed to apply timeout to %s: %s", message.author.id, exc)

        # 7. Record offense in database (with offense decay check)
        offense_id, _ = await self.db.record_offense(
            guild_id=guild.id,
            user_id=message.author.id,
            channel_id=message.channel.id,
            message_content=message.content,
            state_summary=state_summary or "",
            classification=choice,
            confidence=threat_prob,
            noul=noul,
            action_taken=action_taken,
            decay_days=OFFENSE_DECAY_DAYS,
        )

        # Deliver Warning DM (with appeal button if enabled)
        dm_delivered = False
        if isinstance(message.author, discord.Member):
            if APPEAL_ENABLED:
                # Create appeal record and add appeal button to DM
                violation_reason = (
                    f"{choice} (Threat: {threat_prob:.1%}, Conf: {confidence:.1%})"
                )
                await self.db.create_appeal(
                    case_id=offense_id,
                    guild_id=guild.id,
                    user_id=message.author.id,
                    message_content=message.content,
                    violation_reason=violation_reason,
                )
                from container import create_container_view

                dm_view = create_container_view(dm_container)
                # LayoutView จะไม่ห่อปุ่มให้อัตโนมัติ — ต้องใส่ ActionRow (type=1)
                # เพื่อไม่ให้ Button (type=2) โผล่ชั้นบนสุดของ Payload (Discord 50035)
                dm_view.add_item(
                    discord.ui.ActionRow(AppealSubmitButton(offense_id).item)
                )
                try:
                    dm_delivered = await message.author.send(view=dm_view)
                except (discord.Forbidden, discord.HTTPException) as exc:
                    logger.warning(
                        "Could not send appeal DM to user %s (%s): %s",
                        message.author.id,
                        message.author.name,
                        exc,
                    )
                    dm_delivered = False
            else:
                dm_delivered = await send_user_dm(message.author, dm_container)

        # 8. Mod-log Channel Logging (Dual Logging with Audit Log)
        if settings.mod_log_channel_id:
            mod_channel = guild.get_channel(settings.mod_log_channel_id)
            if mod_channel and isinstance(mod_channel, discord.TextChannel):
                # Verify bot permissions in channel
                bot_member = guild.me
                perms = mod_channel.permissions_for(bot_member)
                if perms.view_channel and perms.send_messages:
                    dm_status_str = "Delivered ✅" if dm_delivered else "Undelivered (DMs Closed) ❌"
                    if _nsfw_auto_action and not has_text and not has_ocr_text:
                        if ns_category == "NSFL":
                            clean_content = f"ภาพสยดสยอง/อุจาดตา (NSFL) score: {max_unsafe_score:.2f} — ต้องถูกลบทุกห้องรวมถึง 18+"
                        else:
                            clean_content = f"รูปภาพไม่เหมาะสม/ล่อแหลม NSFW score: {max_unsafe_score:.2f}"
                    elif has_text:
                        clean_content = message.content.replace("```", "")[:500]
                    elif has_ocr_text and ocr_texts:
                        combined_ocr = " ".join(t for t in ocr_texts if t.strip())
                        clean_content = f"[รูปภาพ/GIF] ข้อความในภาพ: {combined_ocr[:500]}"
                    else:
                        clean_content = "[ไม่มีข้อความ]"
                    alert_body = (
                        f"## 🛡️ TypeSafe Moderation Alert — {tier_label}\n"
                        f"• **User**: {message.author.mention} (`{message.author.id}`)\n"
                        f"• **Channel**: {message.channel.mention}\n"
                        f"• **Offense Stage**: **Offense #{current_offense_num}** ({action_taken})\n"
                        f"• **Classification**: `{choice}` (Threat: `{threat_prob:.1%}`, Conf: `{confidence:.1%}`)\n"
                        f"• **Noul (Ban Urgency)**: `{noul:.1%}`\n"
                        f"• **DM Status**: {dm_status_str}\n\n"
                        f"**Message Content**:\n```{clean_content}```"
                    )
                    alert_container = create_container(
                        body=alert_body,
                        accent_color=0xED4245 if is_tier1 else 0xE67E22,
                        footer_text=f"Offense ID: #{offense_id} • TypeSafe Jev System One",
                    )

                    action_view = ModLogActionView(
                        offense_id=offense_id,
                        user_id=message.author.id,
                        guild_id=guild.id,
                        container=alert_container,
                        db=self.db,
                    )
                    try:
                        await mod_channel.send(view=action_view)
                    except Exception as exc:
                        logger.warning("Could not send alert to mod-log channel %s: %s", mod_channel.id, exc)

        return True
