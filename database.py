"""Database layer for the Discord Moderation Bot using aiosqlite.

Manages persistent guild configurations, offense histories, and
TypeSafe AI feedback memory for real-time in-context learning.
"""

from __future__ import annotations

import datetime
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import aiosqlite

logger = logging.getLogger("database")

DEFAULT_DB_PATH = os.environ.get("DATABASE_PATH", "bot_data.db")


@dataclass
class GuildSettings:
    guild_id: int
    mod_log_channel_id: Optional[int] = None
    tier1_threshold: float = 0.95
    tier2_threshold: float = 0.70
    first_timeout_minutes: int = 10
    subsequent_timeout_minutes: int = 60
    model_override: Optional[str] = None


class Database:
    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path

    async def init_db(self) -> None:
        """Initialize all tables and indexes if they do not exist."""
        async with aiosqlite.connect(self.db_path) as db:
            # Enable WAL mode, busy timeout, and synchronous=NORMAL for concurrency and safety
            await db.execute("PRAGMA journal_mode=WAL;")
            await db.execute("PRAGMA busy_timeout=5000;")
            await db.execute("PRAGMA synchronous=NORMAL;")
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS guild_settings (
                    guild_id INTEGER PRIMARY KEY,
                    mod_log_channel_id INTEGER,
                    tier1_threshold REAL DEFAULT 0.95,
                    tier2_threshold REAL DEFAULT 0.70,
                    first_timeout_minutes INTEGER DEFAULT 10,
                    subsequent_timeout_minutes INTEGER DEFAULT 60,
                    model_override TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS user_offenses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    guild_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    channel_id INTEGER NOT NULL,
                    message_content TEXT NOT NULL,
                    state_summary TEXT,
                    classification TEXT,
                    confidence REAL,
                    noul REAL,
                    action_taken TEXT,
                    status TEXT DEFAULT 'ACTIVE',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            await db.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_user_offenses_guild_user
                ON user_offenses (guild_id, user_id, status);
                """
            )
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS moderation_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    guild_id INTEGER NOT NULL,
                    offense_id INTEGER,
                    user_id INTEGER NOT NULL,
                    moderator_id INTEGER NOT NULL,
                    message_content TEXT NOT NULL,
                    state_summary TEXT,
                    original_choice TEXT,
                    original_confidence REAL,
                    original_noul REAL,
                    feedback_type TEXT NOT NULL,
                    notes TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (offense_id) REFERENCES user_offenses(id)
                );
                """
            )
            await db.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_feedback_guild_type
                ON moderation_feedback (guild_id, feedback_type, created_at DESC);
                """
            )
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS user_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    guild_id INTEGER NOT NULL,
                    channel_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    message_id INTEGER UNIQUE NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMP NOT NULL
                );
                """
            )
            await db.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_user_messages_guild_user
                ON user_messages (guild_id, user_id, created_at DESC);
                """
            )
            await db.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_user_messages_message_id
                ON user_messages (message_id);
                """
            )
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS moderation_appeals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id INTEGER UNIQUE NOT NULL,
                    guild_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    message_content TEXT NOT NULL,
                    violation_reason TEXT NOT NULL,
                    status TEXT DEFAULT 'pending',
                    appeal_reason TEXT,
                    reviewed_by INTEGER,
                    reviewed_at TIMESTAMP,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            await db.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_appeals_guild_user_status
                ON moderation_appeals (guild_id, user_id, status);
                """
            )
            await db.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_appeals_case_id
                ON moderation_appeals (case_id);
                """
            )
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS guild_ignored_channels (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    guild_id INTEGER NOT NULL,
                    channel_id INTEGER NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(guild_id, channel_id)
                );
                """
            )
            await db.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_guild_ignored_channels_guild
                ON guild_ignored_channels (guild_id);
                """
            )
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS guild_blocked_domains (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    guild_id INTEGER NOT NULL,
                    domain TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(guild_id, domain)
                );
                """
            )
            await db.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_guild_blocked_domains_guild
                ON guild_blocked_domains (guild_id);
                """
            )
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS channel_watermarks (
                    guild_id INTEGER NOT NULL,
                    channel_id INTEGER NOT NULL,
                    last_message_id INTEGER NOT NULL,
                    updated_at TEXT,
                    PRIMARY KEY (guild_id, channel_id)
                );
                """
            )
            await db.commit()

    async def get_guild_settings(self, guild_id: int) -> GuildSettings:
        """Fetch settings for a guild, or return defaults if unconfigured."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT guild_id, mod_log_channel_id, tier1_threshold,
                       tier2_threshold, first_timeout_minutes,
                       subsequent_timeout_minutes, model_override
                FROM guild_settings WHERE guild_id = ?;
                """,
                (guild_id,),
            )
            row = await cursor.fetchone()
            if row:
                return GuildSettings(
                    guild_id=row["guild_id"],
                    mod_log_channel_id=row["mod_log_channel_id"],
                    tier1_threshold=row["tier1_threshold"],
                    tier2_threshold=row["tier2_threshold"],
                    first_timeout_minutes=row["first_timeout_minutes"],
                    subsequent_timeout_minutes=row["subsequent_timeout_minutes"],
                    model_override=row["model_override"],
                )
            return GuildSettings(guild_id=guild_id)

    async def set_mod_log_channel(self, guild_id: int, channel_id: Optional[int]) -> None:
        """Assign or clear the designated mod-log channel for a guild."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO guild_settings (guild_id, mod_log_channel_id)
                VALUES (?, ?)
                ON CONFLICT(guild_id) DO UPDATE SET
                    mod_log_channel_id = excluded.mod_log_channel_id,
                    updated_at = CURRENT_TIMESTAMP;
                """,
                (guild_id, channel_id),
            )
            await db.commit()

    async def set_guild_timeouts(self, guild_id: int, first_mins: int, subsequent_mins: int) -> None:
        """Update first and subsequent timeout durations (in minutes)."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO guild_settings (guild_id, first_timeout_minutes, subsequent_timeout_minutes)
                VALUES (?, ?, ?)
                ON CONFLICT(guild_id) DO UPDATE SET
                    first_timeout_minutes = excluded.first_timeout_minutes,
                    subsequent_timeout_minutes = excluded.subsequent_timeout_minutes,
                    updated_at = CURRENT_TIMESTAMP;
                """,
                (guild_id, first_mins, subsequent_mins),
            )
            await db.commit()

    async def set_guild_thresholds(self, guild_id: int, tier1: float, tier2: float) -> None:
        """Update confidence thresholds for tier 1 and tier 2."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO guild_settings (guild_id, tier1_threshold, tier2_threshold)
                VALUES (?, ?, ?)
                ON CONFLICT(guild_id) DO UPDATE SET
                    tier1_threshold = excluded.tier1_threshold,
                    tier2_threshold = excluded.tier2_threshold,
                    updated_at = CURRENT_TIMESTAMP;
                """,
                (guild_id, tier1, tier2),
            )
            await db.commit()

    async def get_channel_watermark(self, guild_id: int, channel_id: int) -> Optional[int]:
        """ดึง watermark (last_message_id) ล่าสุดของห้อง หรือ None หากยังไม่เคยบันทึก."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT last_message_id FROM channel_watermarks
                WHERE guild_id = ? AND channel_id = ?;
                """,
                (guild_id, channel_id),
            )
            row = await cursor.fetchone()
            return row["last_message_id"] if row else None

    async def upsert_channel_watermark(self, guild_id: int, channel_id: int, message_id: int) -> bool:
        """บันทึก watermark รายห้องแบบ monotonic (Parameterized Query 100%, รองรับ WAL mode เดิม).

        อัปเดตเฉพาะเมื่อ message_id ใหม่กว่า watermark เดิมเท่านั้น (message_id > last_message_id)
        เพื่อไม่ให้ย้อนกลับไปตรวจข้อความเดิมซ้ำอีกครั้ง.

        Returns:
            True หากมีการอัปเดตจริง, False หากข้าม (message_id เก่ากว่าหรือเท่ากับ watermark เดิม)
        """
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                INSERT INTO channel_watermarks (guild_id, channel_id, last_message_id, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(guild_id, channel_id) DO UPDATE SET
                    last_message_id = excluded.last_message_id,
                    updated_at = excluded.updated_at
                WHERE excluded.last_message_id > channel_watermarks.last_message_id;
                """,
                (
                    guild_id,
                    channel_id,
                    message_id,
                    datetime.datetime.now(datetime.timezone.utc).isoformat(),
                ),
            )
            await db.commit()
            return (cursor.rowcount or 0) > 0

    async def get_all_channel_watermarks(self) -> List[Dict[str, int]]:
        """ดึง watermark ของทุกห้อง (ใช้สำหรับ Startup Catch-up ตอนบอทสตาร์ท)."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT guild_id, channel_id, last_message_id
                FROM channel_watermarks
                ORDER BY guild_id, channel_id;
                """
            )
            rows = await cursor.fetchall()
            return [
                {
                    "guild_id": row["guild_id"],
                    "channel_id": row["channel_id"],
                    "last_message_id": row["last_message_id"],
                }
                for row in rows
            ]

    async def check_and_apply_decay(self, guild_id: int, user_id: int, decay_days: int) -> None:
        """หากความผิดครั้งล่าสุดของผู้ใช้เก่ากว่า decay_days วัน ให้เปลี่ยนสถานะความผิด ACTIVE ทั้งหมดเป็น EXPIRED."""
        if decay_days <= 0:
            return
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                SELECT MAX(created_at) FROM user_offenses
                WHERE guild_id = ? AND user_id = ? AND status = 'ACTIVE';
                """,
                (guild_id, user_id),
            )
            row = await cursor.fetchone()
            if row and row[0]:
                latest = datetime.datetime.fromisoformat(row[0])
                now = datetime.datetime.now(datetime.timezone.utc)
                # Make latest timezone-aware if it isn't
                if latest.tzinfo is None:
                    latest = latest.replace(tzinfo=datetime.timezone.utc)
                age_days = (now - latest).days
                if age_days >= decay_days:
                    await db.execute(
                        """
                        UPDATE user_offenses SET status = 'EXPIRED'
                        WHERE guild_id = ? AND user_id = ? AND status = 'ACTIVE';
                        """,
                        (guild_id, user_id),
                    )
                    await db.commit()

    async def get_active_offense_count(self, guild_id: int, user_id: int, decay_days: int = 0) -> int:
        """Get the number of currently ACTIVE infractions for a user.

        Applies offense decay first if decay_days > 0.
        """
        if decay_days > 0:
            await self.check_and_apply_decay(guild_id, user_id, decay_days)
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                SELECT COUNT(*) FROM user_offenses
                WHERE guild_id = ? AND user_id = ? AND status = 'ACTIVE';
                """,
                (guild_id, user_id),
            )
            row = await cursor.fetchone()
            return row[0] if row else 0

    async def record_offense(
        self,
        guild_id: int,
        user_id: int,
        channel_id: int,
        message_content: str,
        state_summary: str,
        classification: str,
        confidence: float,
        noul: float,
        action_taken: str,
        decay_days: int = 0,
    ) -> Tuple[int, int]:
        """Record an offense and return (offense_id, new_active_offense_count).

        Applies offense decay first if decay_days > 0.
        """
        if decay_days > 0:
            await self.check_and_apply_decay(guild_id, user_id, decay_days)
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                INSERT INTO user_offenses (
                    guild_id, user_id, channel_id, message_content,
                    state_summary, classification, confidence, noul,
                    action_taken, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE');
                """,
                (
                    guild_id,
                    user_id,
                    channel_id,
                    message_content,
                    state_summary,
                    classification,
                    confidence,
                    noul,
                    action_taken,
                ),
            )
            offense_id = cursor.lastrowid or 0

            count_cursor = await db.execute(
                """
                SELECT COUNT(*) FROM user_offenses
                WHERE guild_id = ? AND user_id = ? AND status = 'ACTIVE';
                """,
                (guild_id, user_id),
            )
            count_row = await count_cursor.fetchone()
            total_active = count_row[0] if count_row else 1

            await db.commit()
            return offense_id, total_active

    # ---------------------------------------------------------------------------
    # Appeal System
    # ---------------------------------------------------------------------------

    async def create_appeal(
        self,
        case_id: int,
        guild_id: int,
        user_id: int,
        message_content: str,
        violation_reason: str,
    ) -> int:
        """สร้างเคสอุทธรณ์ใหม่ คืนค่า appeal id."""
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                INSERT INTO moderation_appeals (
                    case_id, guild_id, user_id, message_content,
                    violation_reason, status, created_at
                ) VALUES (?, ?, ?, ?, ?, 'pending', CURRENT_TIMESTAMP);
                """,
                (case_id, guild_id, user_id, message_content, violation_reason),
            )
            appeal_id = cursor.lastrowid or 0
            await db.commit()
            return appeal_id

    async def get_appeal(self, case_id: int) -> Optional[Dict[str, Any]]:
        """ดึงข้อมูลเคสอุทธรณ์ตาม case_id."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT id, case_id, guild_id, user_id, message_content,
                       violation_reason, status, appeal_reason, reviewed_by,
                       reviewed_at, created_at
                FROM moderation_appeals WHERE case_id = ?;
                """,
                (case_id,),
            )
            row = await cursor.fetchone()
            return dict(row) if row else None

    async def get_pending_appeal_by_user(self, guild_id: int, user_id: int) -> Optional[Dict[str, Any]]:
        """ดึงเคสอุทธรณ์ที่ยัง pending ของผู้ใช้ในเซิร์ฟเวอร์นี้ (ถ้ามี)."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT id, case_id, guild_id, user_id, message_content,
                       violation_reason, status, appeal_reason, reviewed_by,
                       reviewed_at, created_at
                FROM moderation_appeals
                WHERE guild_id = ? AND user_id = ? AND status = 'pending'
                ORDER BY created_at DESC LIMIT 1;
                """,
                (guild_id, user_id),
            )
            row = await cursor.fetchone()
            return dict(row) if row else None

    async def update_appeal_status(
        self,
        case_id: int,
        status: str,
        appeal_reason: str = "",
        reviewed_by: int = 0,
    ) -> bool:
        """อัปเดตสถานะเคสอุทธรณ์ (approved/rejected) พ้อมบันทึกผู้ตรวจสอบและเวลา."""
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                UPDATE moderation_appeals
                SET status = ?, appeal_reason = ?, reviewed_by = ?, reviewed_at = CURRENT_TIMESTAMP
                WHERE case_id = ?;
                """,
                (status, appeal_reason, reviewed_by, case_id),
            )
            await db.commit()
            return cursor.rowcount > 0

    async def cleanup_expired_appeals(self, retention_days: int = 30) -> int:
        """ลบเคสอุทธรณ์ที่จบแล้ว (approved/rejected) และเกิน retention_days วัน."""
        if retention_days <= 0:
            return 0
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                DELETE FROM moderation_appeals
                WHERE status IN ('approved', 'rejected')
                  AND reviewed_at IS NOT NULL
                  AND reviewed_at < datetime('now', '-' || ? || ' days');
                """,
                (retention_days,),
            )
            deleted = cursor.rowcount or 0
            await db.commit()
            return deleted

    # ---------------------------------------------------------------------------
    # Per-Guild Ignored Channels (DB-backed, union with .env IGNORED_CHANNEL_IDS)
    # ---------------------------------------------------------------------------

    async def add_ignored_channel(self, guild_id: int, channel_id: int) -> bool:
        """เพิ่มห้องเข้าในรายการยกเว้นการตรวจสอบของเซิร์ฟเวอร์นี้."""
        async with aiosqlite.connect(self.db_path) as db:
            try:
                await db.execute(
                    """
                    INSERT INTO guild_ignored_channels (guild_id, channel_id)
                    VALUES (?, ?);
                    """,
                    (guild_id, channel_id),
                )
                await db.commit()
                return True
            except aiosqlite.IntegrityError:
                return False

    async def remove_ignored_channel(self, guild_id: int, channel_id: int) -> bool:
        """ลบห้องออกจากรายการยกเว้นการตรวจสอบของเซิร์ฟเวอร์นี้."""
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                DELETE FROM guild_ignored_channels
                WHERE guild_id = ? AND channel_id = ?;
                """,
                (guild_id, channel_id),
            )
            await db.commit()
            return cursor.rowcount > 0

    async def get_ignored_channels(self, guild_id: int) -> List[int]:
        """คืนรายการ channel_id ทั้งหมดที่ถูกยกเว้นในเซิร์ฟเวอร์นี้."""
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                SELECT channel_id FROM guild_ignored_channels
                WHERE guild_id = ?;
                """,
                (guild_id,),
            )
            rows = await cursor.fetchall()
            return [row[0] for row in rows]

    # ---------------------------------------------------------------------------
    # Per-Guild Blocked Domains (DB-backed, union with .env BLOCKED_DOMAINS)
    # ---------------------------------------------------------------------------

    async def add_blocked_domain(self, guild_id: int, domain: str) -> bool:
        """เพิ่มโดเมนเข้าในรายการต้องห้ามของเซิร์ฟเวอร์นี้."""
        domain = domain.strip().lower()
        async with aiosqlite.connect(self.db_path) as db:
            try:
                await db.execute(
                    """
                    INSERT INTO guild_blocked_domains (guild_id, domain)
                    VALUES (?, ?);
                    """,
                    (guild_id, domain),
                )
                await db.commit()
                return True
            except aiosqlite.IntegrityError:
                return False

    async def remove_blocked_domain(self, guild_id: int, domain: str) -> bool:
        """ลบโดเมนออกจากรายการต้องห้ามของเซิร์ฟเวอร์นี้."""
        domain = domain.strip().lower()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                DELETE FROM guild_blocked_domains
                WHERE guild_id = ? AND domain = ?;
                """,
                (guild_id, domain),
            )
            await db.commit()
            return cursor.rowcount > 0

    async def get_blocked_domains(self, guild_id: int) -> List[str]:
        """คืนรายการ domain ทั้งหมดที่ถูกต้องห้ามในเซิร์ฟเวอร์นี้."""
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                SELECT domain FROM guild_blocked_domains
                WHERE guild_id = ?;
                """,
                (guild_id,),
            )
            rows = await cursor.fetchall()
            return [row[0] for row in rows]

    async def get_user_offenses(
        self, guild_id: int, user_id: int, limit: int = 10
    ) -> List[Dict[str, Any]]:
        """Fetch past infractions for a user in chronological order (newest first)."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT id, channel_id, message_content, classification,
                       confidence, noul, action_taken, status, created_at
                FROM user_offenses
                WHERE guild_id = ? AND user_id = ?
                ORDER BY id DESC
                LIMIT ?;
                """,
                (guild_id, user_id, limit),
            )
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]

    async def pardon_offense(
        self, offense_id: int, moderator_id: int, notes: str = ""
    ) -> bool:
        """Mark an offense as PARDONED and record it into moderation_feedback as FALSE_FLAG."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT id, guild_id, user_id, message_content, state_summary,
                       classification, confidence, noul, status
                FROM user_offenses WHERE id = ?;
                """,
                (offense_id,),
            )
            offense = await cursor.fetchone()
            if not offense:
                return False

            # Update status to PARDONED
            await db.execute(
                "UPDATE user_offenses SET status = 'PARDONED' WHERE id = ?;",
                (offense_id,),
            )

            # Insert into moderation_feedback
            await db.execute(
                """
                INSERT INTO moderation_feedback (
                    guild_id, offense_id, user_id, moderator_id,
                    message_content, state_summary, original_choice,
                    original_confidence, original_noul, feedback_type, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'FALSE_FLAG', ?);
                """,
                (
                    offense["guild_id"],
                    offense["id"],
                    offense["user_id"],
                    moderator_id,
                    offense["message_content"],
                    offense["state_summary"],
                    offense["classification"],
                    offense["confidence"],
                    offense["noul"],
                    notes or "Pardoned as false flag by administrator",
                ),
            )
            await db.commit()
            return True

    async def pardon_offense_by_case(
        self, case_id: int, moderator_id: int, notes: str = ""
    ) -> bool:
        """Pardons the offense associated with the given appeal case.

        Used when an appeal is approved — marks the offense as PARDONED and
        records it into moderation_feedback as FALSE_FLAG.
        """
        appeal = await self.get_appeal(case_id)
        if not appeal:
            return False

        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT id, guild_id, user_id, message_content, state_summary,
                       classification, confidence, noul, status
                FROM user_offenses
                WHERE id = (
                    SELECT offense_id FROM appeal_cases WHERE id = ?
                ) AND status = 'ACTIVE';
                """,
                (case_id,),
            )
            offense = await cursor.fetchone()
            if not offense:
                return False

            await db.execute(
                "UPDATE user_offenses SET status = 'PARDONED' WHERE id = ?;",
                (offense["id"],),
            )

            await db.execute(
                """
                INSERT INTO moderation_feedback (
                    guild_id, offense_id, user_id, moderator_id,
                    message_content, state_summary, original_choice,
                    original_confidence, original_noul, feedback_type, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'FALSE_FLAG', ?);
                """,
                (
                    appeal["guild_id"],
                    offense["id"],
                    appeal["user_id"],
                    moderator_id,
                    offense["message_content"],
                    offense["state_summary"],
                    offense["classification"],
                    offense["confidence"],
                    offense["noul"],
                    notes or f"Appeal approved (Case #{case_id})",
                ),
            )
            await db.commit()
            return True

    async def escalate_offense_to_ban(
        self, offense_id: int, moderator_id: int, notes: str = ""
    ) -> bool:
        """Mark an offense as BANNED and record it into moderation_feedback as CONFIRMED_THREAT."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT id, guild_id, user_id, message_content, state_summary,
                       classification, confidence, noul
                FROM user_offenses WHERE id = ?;
                """,
                (offense_id,),
            )
            offense = await cursor.fetchone()
            if not offense:
                return False

            await db.execute(
                "UPDATE user_offenses SET status = 'BANNED' WHERE id = ?;",
                (offense_id,),
            )

            await db.execute(
                """
                INSERT INTO moderation_feedback (
                    guild_id, offense_id, user_id, moderator_id,
                    message_content, state_summary, original_choice,
                    original_confidence, original_noul, feedback_type, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'CONFIRMED_THREAT', ?);
                """,
                (
                    offense["guild_id"],
                    offense["id"],
                    offense["user_id"],
                    moderator_id,
                    offense["message_content"],
                    offense["state_summary"],
                    offense["classification"],
                    offense["confidence"],
                    offense["noul"],
                    notes or "Confirmed threat by administrator (escalated to ban)",
                ),
            )
            await db.commit()
            return True

    async def get_recent_false_flags(self, guild_id: int, limit: int = 5) -> List[str]:
        """Fetch the most recent pardoned false-positive message contents for this guild.

        These are dynamically injected into Jev AI's prompt criteria on subsequent
        evaluations, improving model performance in real time on the fly.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT message_content FROM moderation_feedback
                WHERE guild_id = ? AND feedback_type = 'FALSE_FLAG'
                ORDER BY id DESC
                LIMIT ?;
                """,
                (guild_id, limit),
            )
            rows = await cursor.fetchall()
            return [row["message_content"] for row in rows if row["message_content"]]

    async def get_feedback_records(
        self, guild_id: int, limit: int = 100
    ) -> List[Dict[str, Any]]:
        """Export feedback records (false flags & confirmed threats) for auditing/evaluation."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT id, offense_id, user_id, moderator_id, message_content,
                       original_choice, original_confidence, original_noul,
                       feedback_type, notes, created_at
                FROM moderation_feedback
                WHERE guild_id = ?
                ORDER BY id DESC
                LIMIT ?;
                """,
                (guild_id, limit),
            )
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]

    async def save_user_message(
        self,
        guild_id: int,
        channel_id: int,
        user_id: int,
        message_id: int,
        content: str,
        created_at: str,
    ) -> bool:
        """Save a single user message with its original Discord created_at timestamp.

        Duplicate message IDs are safely ignored via INSERT OR IGNORE.
        """
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT OR IGNORE INTO user_messages (
                    guild_id, channel_id, user_id, message_id, content, created_at
                ) VALUES (?, ?, ?, ?, ?, ?);
                """,
                (guild_id, channel_id, user_id, message_id, content, created_at),
            )
            await db.commit()
            return True

    async def save_user_messages_bulk(
        self,
        messages_data: List[Tuple[int, int, int, int, str, str]],
    ) -> int:
        """Bulk insert messages for multiple users with INSERT OR IGNORE.

        Tuples are: (guild_id, channel_id, user_id, message_id, content, created_at).
        Returns the number of rows processed.
        """
        if not messages_data:
            return 0
        async with aiosqlite.connect(self.db_path) as db:
            await db.executemany(
                """
                INSERT OR IGNORE INTO user_messages (
                    guild_id, channel_id, user_id, message_id, content, created_at
                ) VALUES (?, ?, ?, ?, ?, ?);
                """,
                messages_data,
            )
            await db.commit()
            return len(messages_data)

    async def get_user_recent_messages(
        self, guild_id: int, user_id: int, limit: int = 50
    ) -> List[Dict[str, Any]]:
        """Retrieve the most recent messages for a specific user in a guild, ordered newest first."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT id, guild_id, channel_id, user_id, message_id, content, created_at
                FROM user_messages
                WHERE guild_id = ? AND user_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT ?;
                """,
                (guild_id, user_id, limit),
            )
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]

    async def count_user_messages(self, guild_id: int, user_id: int) -> int:
        """Return the total number of cached messages for a user in a guild."""
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                SELECT COUNT(*) FROM user_messages
                WHERE guild_id = ? AND user_id = ?;
                """,
                (guild_id, user_id),
            )
            row = await cursor.fetchone()
            return row[0] if row else 0

    async def prune_old_messages(self, days: int = 30) -> int:
        """Prune messages older than a specified number of days."""
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                DELETE FROM user_messages
                WHERE created_at < datetime('now', '-' || ? || ' days');
                """,
                (days,),
            )
            await db.commit()
            return cursor.rowcount

    async def cleanup_old_records(self, retention_days: int = 30) -> int:
        """ลบประวัติข้อความแชทเก่าสำหรับบริบทที่อายุเกิน retention_days วัน.

        ห้ามลบตัวอย่างที่แอดมินกด Pardon สอนบอทไว้ (moderation_feedback)
        และห้ามลบประวัติความผิด (user_offenses) — ลบเฉพาะ user_messages เท่านั้น.
        รัน PRAGMA optimize เพื่อรักษาประสิทธิภาพของ SQLite.

        Returns the number of deleted rows.
        """
        if retention_days <= 0:
            logger.info("DB retention cleanup disabled (retention_days=0), skipping.")
            return 0

        deleted = 0
        async with aiosqlite.connect(self.db_path) as db:
            # Enable WAL mode, busy timeout, and synchronous=NORMAL for concurrency and safety
            await db.execute("PRAGMA journal_mode=WAL;")
            await db.execute("PRAGMA busy_timeout=5000;")
            await db.execute("PRAGMA synchronous=NORMAL;")
            # ลบเฉพาะ user_messages ที่เก่ากว่า retention_days วัน
            # เก็บ moderation_feedback (Pardon examples) และ user_offenses ไว้ครบ
            cursor = await db.execute(
                """
                DELETE FROM user_messages
                WHERE created_at < datetime('now', '-' || ? || ' days');
                """,
                (retention_days,),
            )
            deleted = cursor.rowcount or 0

            # ลบเคสอุทธรณ์ที่จบแล้วและเกิน retention_days วัน (ใน connection เดียวกัน)
            if retention_days > 0:
                cursor2 = await db.execute(
                    """
                    DELETE FROM moderation_appeals
                    WHERE status IN ('approved', 'rejected')
                      AND reviewed_at IS NOT NULL
                      AND reviewed_at < datetime('now', '-' || ? || ' days');
                    """,
                    (retention_days,),
                )
                deleted += cursor2.rowcount or 0

            # รัน PRAGMA optimize เพื่อรักษาประสิทธิภาพของ SQLite
            await db.execute("PRAGMA optimize;")
            await db.commit()

        logger.info(
            "DB retention cleanup: deleted %d rows older than %d day(s)",
            deleted,
            retention_days,
        )
        return deleted


db_instance = Database()

