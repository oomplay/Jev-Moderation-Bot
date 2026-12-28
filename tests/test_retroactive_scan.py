"""Phase 10 tests: Retroactive Scan (Startup Catch-up + /scan-history) & channel watermarks.

ครอบคลุม:
  1. SQLite watermark รายห้อง (upsert แบบ monotonic — ไม่ย้อนหลัง)
  2. โหมด retroactive=True ของ handle_message: ข้าม Anti-Flood 100%, ห้าม Timeout /
     ห้ามเตือนในห้อง / ห้าม DM / ห้ามบวกแต้ม, โหมด dry_run รายงานอย่างเดียว
  3. Startup Catch-up: ข้ามข้อความเก่าเกิน 15 นาที, จำกัด 25 ข้อความ, ข้ามห้อง
     ignored/#mod-log, ไม่รันซ้ำเมื่อ on_ready เด้งรอบ 2
  4. /scan-history: dry_run ไม่ลบ, delete ลบ + แจ้ง mod-log, Per-Channel Lock
"""

from __future__ import annotations

import datetime
import os
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest
import pytest_asyncio

import config
import main
import moderator as moderator_module
from database import Database
from moderator import MessageModerator
from typesafe import AsyncTypeSafe, QuestionResult, TypeSafeEvaluationResponse

TEST_DB = "test_retroactive_data.db"

_message_id_counter = 0


def _next_message_id() -> int:
    global _message_id_counter
    _message_id_counter += 1
    # ใช้ id ขนาด snowflake เพื่อให้ทดสอบ watermark monotonic ได้สมจริง
    return 1_300_000_000_000_000_000 + _message_id_counter


@pytest_asyncio.fixture
async def db():
    if os.path.exists(TEST_DB):
        os.remove(TEST_DB)
    database = Database(db_path=TEST_DB)
    await database.init_db()
    yield database
    if os.path.exists(TEST_DB):
        os.remove(TEST_DB)


@pytest.fixture(autouse=True)
def reset_phase10_state():
    """รีเซ็ตสถานะ Phase 10 ของ main/moderator รอบแต่ละเทสต์ + ปิด pace เพื่อความเร็ว."""
    main._ACTIVE_RETRO_SCANS.clear()
    main.bot._catchup_started = False
    main.bot._catchup_task = None
    _orig_pace = config.RETROACTIVE_PACE_SECONDS
    config.RETROACTIVE_PACE_SECONDS = 0.0
    yield
    config.RETROACTIVE_PACE_SECONDS = _orig_pace
    main._ACTIVE_RETRO_SCANS.clear()
    main.bot._catchup_started = False
    main.bot._catchup_task = None


def make_mock_message(
    guild_id: int = 100,
    author_id: int = 200,
    is_bot: bool = False,
    content: str = "Hello everyone",
    created_at: datetime.datetime | None = None,
    channel_id: int = 300,
):
    msg = AsyncMock(spec=discord.Message)
    msg.id = _next_message_id()
    msg.content = content
    msg.created_at = created_at or datetime.datetime.now(datetime.timezone.utc)
    msg.attachments = []
    msg.embeds = []
    msg.stickers = []
    msg.poll = None
    msg.message_snapshots = []
    msg.reference = None

    author = AsyncMock(spec=discord.Member)
    author.id = author_id
    author.name = "TestUser"
    author.bot = is_bot
    author.mention = f"<@{author_id}>"
    author.created_at = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=45)
    author.timeout = AsyncMock()
    author.send = AsyncMock()
    author.is_timed_out = MagicMock(return_value=False)
    msg.author = author

    channel = AsyncMock(spec=discord.TextChannel)
    channel.id = channel_id
    channel.name = "general"
    channel.mention = f"<#{channel_id}>"
    channel.is_nsfw = MagicMock(return_value=False)
    channel.parent_id = None
    perms = MagicMock(spec=discord.Permissions)
    perms.view_channel = True
    perms.send_messages = True
    perms.embed_links = True
    perms.read_message_history = True
    perms.administrator = False
    channel.permissions_for = MagicMock(return_value=perms)
    msg.channel = channel

    guild = AsyncMock(spec=discord.Guild)
    guild.id = guild_id
    guild.name = "Test Server"
    guild.me = MagicMock(spec=discord.Member)
    guild.get_channel = MagicMock(return_value=None)
    msg.guild = guild

    msg.delete = AsyncMock()
    msg.jump_url = f"https://discord.com/channels/{guild_id}/{channel_id}/{msg.id}"
    return msg


def make_typesafe_response(
    choice: str,
    confidence: float,
    noul: float,
    probabilities: dict[str, float] | None = None,
) -> TypeSafeEvaluationResponse:
    choice_data: dict[str, Any] = {"choice": choice, "confidence": confidence}
    if probabilities is not None:
        choice_data["probabilities"] = probabilities
    q_politeness = QuestionResult("politeness_classification", "choice", choice_data)
    q_action = QuestionResult("requires_immediate_action", "noul", {"noul": noul})
    return TypeSafeEvaluationResponse(
        model="gpt-4o-mini",
        questions={"politeness_classification": q_politeness, "requires_immediate_action": q_action},
    )


def _flagged_typesafe_response() -> TypeSafeEvaluationResponse:
    return make_typesafe_response(
        "SEVERE_TOXIC", 0.97, 0.95, probabilities={"SEVERE_TOXIC": 0.97}
    )


def make_moderator(db: Database) -> MessageModerator:
    client = AsyncMock(spec=AsyncTypeSafe)
    mod = MessageModerator(
        client=client,
        db=db,
        enable_image_moderation=False,
        video_moderation_enabled=False,
    )
    mod._collect_vision_uris = AsyncMock(return_value=[])
    mod._handle_evaluation_success = AsyncMock()
    mod._handle_evaluation_failure = AsyncMock()
    return mod


def _history_factory(messages):
    async def _gen():
        for m in messages:
            yield m

    def factory(*args, **kwargs):
        return _gen()

    return factory


def _make_history_channel(messages, channel_id: int = 300, name: str = "general", guild_id: int = 100):
    channel = AsyncMock(spec=discord.TextChannel)
    channel.id = channel_id
    channel.name = name
    channel.mention = f"<#{channel_id}>"
    guild = AsyncMock(spec=discord.Guild)
    guild.id = guild_id
    guild.me = MagicMock(spec=discord.Member)
    perms = MagicMock(spec=discord.Permissions)
    perms.view_channel = True
    perms.send_messages = True
    perms.read_message_history = True
    channel.permissions_for = MagicMock(return_value=perms)
    channel.guild = guild
    channel.history = MagicMock(side_effect=_history_factory(messages))
    return channel


def _make_interaction(channel):
    interaction = AsyncMock(spec=discord.Interaction)
    interaction.response = AsyncMock()
    interaction.followup = AsyncMock()
    interaction.user = AsyncMock(spec=discord.Member)
    interaction.user.id = 777
    interaction.guild = AsyncMock(spec=discord.Guild)
    interaction.guild.id = 100
    interaction.guild.name = "Test Server"
    interaction.channel = channel
    return interaction


# ---------------------------------------------------------------------------
# 1) SQLite channel watermarks — upsert แบบ monotonic (ไม่ย้อนหลัง)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_watermark_monotonic_upsert(db: Database):
    guild_id, channel_id = 4242, 555
    assert await db.get_channel_watermark(guild_id, channel_id) is None

    # insert ครั้งแรก
    assert await db.upsert_channel_watermark(guild_id, channel_id, 100) is True
    assert await db.get_channel_watermark(guild_id, channel_id) == 100

    # message_id เก่ากว่า → ต้องไม่อัปเดต (monotonic)
    assert await db.upsert_channel_watermark(guild_id, channel_id, 50) is False
    assert await db.get_channel_watermark(guild_id, channel_id) == 100

    # เท่ากัน → ไม่อัปเดต
    assert await db.upsert_channel_watermark(guild_id, channel_id, 100) is False
    assert await db.get_channel_watermark(guild_id, channel_id) == 100

    # ใหม่กว่า → อัปเดตได้
    assert await db.upsert_channel_watermark(guild_id, channel_id, 300) is True
    assert await db.get_channel_watermark(guild_id, channel_id) == 300

    all_wm = await db.get_all_channel_watermarks()
    assert {"guild_id": guild_id, "channel_id": channel_id, "last_message_id": 300} in all_wm


# ---------------------------------------------------------------------------
# 2) โหมด retroactive=True — กฎเหล็กของท่อตรวจย้อนหลัง
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_retroactive_skips_anti_flood_entirely(db: Database):
    mod = make_moderator(db)
    flood_mock = AsyncMock(return_value=None)
    with patch.object(moderator_module, "_check_anti_flood", new=flood_mock), \
         patch.object(moderator_module, "_extract_blocked_url", new=AsyncMock(return_value=None)):
        scan_result: dict = {}
        msg = make_mock_message(content="55555")
        await mod.handle_message(msg, retroactive=True, dry_run=False, scan_result=scan_result)
    # กฎเหล็ก: โหมดย้อนหลังต้องข้าม Anti-Flood Guard 100%
    flood_mock.assert_not_awaited()
    assert scan_result.get("prefiltered") is True

    # Control: โหมดปกติต้องเรียก flood check จริง
    moderator_module._FLOOD_ALREADY_CHECKED.clear()
    flood_mock.reset_mock()
    msg2 = make_mock_message(content="55555")
    with patch.object(moderator_module, "_check_anti_flood", new=flood_mock), \
         patch.object(moderator_module, "_extract_blocked_url", new=AsyncMock(return_value=None)):
        await mod.handle_message(msg2)
    flood_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_retroactive_delete_mode_no_timeout_no_warn_no_offense(db: Database):
    mod = make_moderator(db)
    mod.evaluate_message = AsyncMock(
        return_value=(_flagged_typesafe_response(), "state summary", [], 0.0, 0.0)
    )
    msg = make_mock_message(content="ไอ้โง่ กากที่สุด เวอร์มาก")
    with patch.object(moderator_module, "_check_anti_flood", new=AsyncMock(return_value=None)), \
         patch.object(moderator_module, "_extract_blocked_url", new=AsyncMock(return_value=None)):
        scan_result: dict = {}
        was_moderated = await mod.handle_message(
            msg, retroactive=True, dry_run=False, scan_result=scan_result
        )

    assert was_moderated is True
    msg.delete.assert_awaited_once()
    # กฎเหล็ก: ห้ามสั่ง Timeout ห้ามส่ง DM และห้ามบวกแต้มโทษสะสมย้อนหลัง
    msg.author.timeout.assert_not_awaited()
    msg.author.send.assert_not_awaited()
    assert await db.get_active_offense_count(msg.guild.id, msg.author.id) == 0
    # ผลสรุปครบตามสเปค
    assert scan_result["flagged"] is True
    assert scan_result["deleted"] is True
    assert scan_result["tier"] == "Tier 1 (High Threat)"
    assert scan_result["choice"] == "SEVERE_TOXIC"
    assert "reason" in scan_result
    assert scan_result["nsfw_score"] == 0.0
    assert scan_result["nsfl_score"] == 0.0
    assert mod.evaluate_message.await_count == 1


@pytest.mark.asyncio
async def test_retroactive_dry_run_reports_without_actions(db: Database):
    mod = make_moderator(db)
    mod.evaluate_message = AsyncMock(
        return_value=(_flagged_typesafe_response(), "state summary", [], 0.0, 0.0)
    )
    msg = make_mock_message(content="ไอ้โง่ กากที่สุด เวอร์มาก")
    with patch.object(moderator_module, "_check_anti_flood", new=AsyncMock(return_value=None)), \
         patch.object(moderator_module, "_extract_blocked_url", new=AsyncMock(return_value=None)):
        scan_result: dict = {}
        was_moderated = await mod.handle_message(
            msg, retroactive=True, dry_run=True, scan_result=scan_result
        )

    # โหมด Dry-Run: รายงานอย่างเดียว — ห้ามลบ/ห้ามเตือน/ห้าม DM/ห้าม Timeout/ห้ามบวกแต้ม
    assert was_moderated is False
    msg.delete.assert_not_awaited()
    msg.author.timeout.assert_not_awaited()
    msg.author.send.assert_not_awaited()
    assert await db.get_active_offense_count(msg.guild.id, msg.author.id) == 0
    assert scan_result["flagged"] is True
    assert scan_result["deleted"] is False
    assert scan_result["tier"] == "Tier 1 (High Threat)"
    assert scan_result["choice"] == "SEVERE_TOXIC"
    assert "reason" in scan_result
    assert "nsfw_score" in scan_result and "nsfl_score" in scan_result
    # ยังตรวจครบทุกด่าน (เรียก LLM จริงแต่ไม่ลงโทษ)
    assert mod.evaluate_message.await_count == 1


@pytest.mark.asyncio
async def test_retroactive_prefilter_marks_result_and_skips_api(db: Database):
    mod = make_moderator(db)
    msg = make_mock_message(content="55555")
    with patch.object(moderator_module, "_check_anti_flood", new=AsyncMock(return_value=None)), \
         patch.object(moderator_module, "_extract_blocked_url", new=AsyncMock(return_value=None)):
        scan_result: dict = {}
        was = await mod.handle_message(
            msg, retroactive=True, dry_run=True, scan_result=scan_result
        )
    assert was is False
    assert scan_result["prefiltered"] is True
    assert scan_result["flagged"] is False
    assert scan_result["tier"] == "Prefilter (Safe)"
    # ไม่เรียก AI เลย (ประหยัดโควต้า)
    mod.client.evaluate.assert_not_called()


@pytest.mark.asyncio
async def test_retroactive_delete_mode_posts_mod_log_without_literal_newline(db: Database):
    mod = make_moderator(db)
    mod.evaluate_message = AsyncMock(
        return_value=(_flagged_typesafe_response(), "state summary", [], 0.0, 0.0)
    )
    await db.set_mod_log_channel(100, 999)
    mod_channel = AsyncMock(spec=discord.TextChannel)
    mod_channel.id = 999
    perms = MagicMock(spec=discord.Permissions)
    perms.view_channel = True
    perms.send_messages = True
    mod_channel.permissions_for = MagicMock(return_value=perms)
    msg = make_mock_message(content="ไอ้โง่ กากที่สุด")
    msg.guild.get_channel = MagicMock(return_value=mod_channel)

    captured: dict = {}
    real_create_container = moderator_module.create_container

    def spy_create_container(**kwargs):
        captured["body"] = kwargs.get("body", "")
        return real_create_container(**kwargs)

    with patch.object(moderator_module, "_check_anti_flood", new=AsyncMock(return_value=None)), \
         patch.object(moderator_module, "_extract_blocked_url", new=AsyncMock(return_value=None)), \
         patch.object(moderator_module, "create_container", side_effect=spy_create_container):
        was = await mod.handle_message(msg, retroactive=True, dry_run=False, scan_result={})

    assert was is True
    mod_channel.send.assert_awaited_once()
    body = captured.get("body", "")
    assert "Retroactive Moderation" in body
    assert "ห้าม Timeout" in body
    assert "\\n" not in body  # ห้ามมี backslash-n ดิบโผล่ในข้อความที่ส่งจริง


# ---------------------------------------------------------------------------
# 3) Startup Catch-up — ตามเก็บช่วงบอทออฟไลน์
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_catchup_skips_old_bot_messages_and_advances_watermark():
    now = datetime.datetime.now(datetime.timezone.utc)
    old_msg = make_mock_message(content="ข้อความเก่า", created_at=now - datetime.timedelta(minutes=20))
    fresh_msg = make_mock_message(content="ข้อความใหม่", created_at=now - datetime.timedelta(minutes=2))
    bot_msg = make_mock_message(content="บอทพูด", is_bot=True, created_at=now - datetime.timedelta(minutes=1))
    channel = _make_history_channel([old_msg, fresh_msg, bot_msg])

    checked_ids: list = []

    async def fake_handle(message, retroactive=False, dry_run=False, scan_result=None):
        checked_ids.append(message.id)
        if scan_result is not None:
            scan_result.update(
                {
                    "flagged": False,
                    "prefiltered": True,
                    "tier": "Prefilter (Safe)",
                    "choice": "POLITE",
                    "reason": "x",
                    "nsfw_score": 0.0,
                    "nsfl_score": 0.0,
                    "message_id": message.id,
                    "deleted": False,
                }
            )
        return False

    with patch.object(main.moderator, "handle_message", new=fake_handle), \
         patch.object(config, "CATCHUP_MAX_AGE_MINUTES", 15), \
         patch.object(main.db_instance, "upsert_channel_watermark", new=AsyncMock()) as wm_mock:
        summary = await main.bot._catchup_scan_channel(channel, last_message_id=5)

    # ข้อความเก่าเกิน 15 นาทีและข้อความบอทถูกข้าม (ไม่เข้า handle_message)
    assert checked_ids == [fresh_msg.id]
    assert summary["skipped_old"] == 1
    assert summary["skipped_bot"] == 1
    assert summary["checked"] == 1
    # watermark ถูกอัปเดต "ทุก" ข้อความที่เห็น (รวมข้อความเก่า/บอท) ตามลำดับ
    assert wm_mock.await_count == 3
    advanced_ids = [c.args[2] for c in wm_mock.await_args_list]
    assert advanced_ids == [old_msg.id, fresh_msg.id, bot_msg.id]
    # ตรวจอาร์กิวเมนต์ history: limit 25 + after watermark + เก่าสุดก่อน
    kwargs = channel.history.call_args.kwargs
    assert kwargs["limit"] == 25
    assert kwargs["after"].id == 5
    assert kwargs["oldest_first"] is True


@pytest.mark.asyncio
async def test_catchup_counts_flagged_and_paces_non_prefiltered():
    now = datetime.datetime.now(datetime.timezone.utc)
    messages = [
        make_mock_message(content=f"ข้อความ {i}", created_at=now - datetime.timedelta(minutes=i + 1))
        for i in range(2)
    ]
    channel = _make_history_channel(messages)

    async def fake_handle(message, retroactive=False, dry_run=False, scan_result=None):
        if scan_result is not None:
            scan_result.update(
                {
                    "flagged": True,
                    "prefiltered": False,
                    "tier": "Tier 1 (High Threat)",
                    "choice": "SEVERE_TOXIC",
                    "reason": "AI SEVERE_TOXIC",
                    "nsfw_score": 0.0,
                    "nsfl_score": 0.0,
                    "message_id": message.id,
                    "deleted": True,
                }
            )
        return True

    with patch.object(main.moderator, "handle_message", new=fake_handle), \
         patch.object(config, "CATCHUP_MAX_AGE_MINUTES", 15), \
         patch.object(main.db_instance, "upsert_channel_watermark", new=AsyncMock()):
        summary = await main.bot._catchup_scan_channel(channel, last_message_id=5)

    assert summary["checked"] == 2
    assert summary["skipped_prefilter"] == 0
    assert summary["flagged"] == 2
    assert summary["deleted"] == 2


def test_catchup_channel_eligibility():
    saved_env_ignored = set(moderator_module._IGNORED_CHANNEL_SET)
    saved_db_ignored = dict(moderator_module._DB_IGNORED_CHANNELS)
    try:
        good = _make_history_channel([], channel_id=300)
        # ห้องปกติที่มีสิทธิ์ครบ → ผ่าน
        assert main._is_catchup_eligible_channel(good, mod_log_channel_id=None) is True
        # ไม่ใช่ TextChannel / เป็น None → ไม่ผ่าน
        assert main._is_catchup_eligible_channel(None, mod_log_channel_id=None) is False
        assert main._is_catchup_eligible_channel(MagicMock(), mod_log_channel_id=None) is False
        # ห้อง #mod-log → ไม่ผ่าน
        assert main._is_catchup_eligible_channel(good, mod_log_channel_id=300) is False
        # ignored channels (.env) → ไม่ผ่าน
        moderator_module._IGNORED_CHANNEL_SET.add(300)
        assert main._is_catchup_eligible_channel(good, mod_log_channel_id=None) is False
        moderator_module._IGNORED_CHANNEL_SET.clear()
        # ignored channels (ฐานข้อมูล) → ไม่ผ่าน
        moderator_module._DB_IGNORED_CHANNELS[100] = {300}
        assert main._is_catchup_eligible_channel(good, mod_log_channel_id=None) is False
        moderator_module._DB_IGNORED_CHANNELS.clear()
        # ไม่มีสิทธิ์ read_message_history → ไม่ผ่าน
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.read_message_history = False
        good.permissions_for = MagicMock(return_value=perms)
        assert main._is_catchup_eligible_channel(good, mod_log_channel_id=None) is False
    finally:
        moderator_module._IGNORED_CHANNEL_SET.clear()
        moderator_module._IGNORED_CHANNEL_SET.update(saved_env_ignored)
        moderator_module._DB_IGNORED_CHANNELS.clear()
        moderator_module._DB_IGNORED_CHANNELS.update(saved_db_ignored)


@pytest.mark.asyncio
async def test_start_catchup_once_only_runs_on_first_on_ready():
    with patch.object(config, "STARTUP_CATCHUP_ENABLED", True), \
         patch.object(main.JevModerationBot, "_run_startup_catchup", new=AsyncMock()):
        assert main.bot._catchup_started is False
        first = main.bot._start_catchup_once()
        second = main.bot._start_catchup_once()
    assert first is True
    assert second is False  # on_ready เด้งรอบ 2 (reconnect) ต้องไม่รันซ้ำ
    assert main.bot._catchup_started is True
    task = main.bot._catchup_task
    assert task is not None
    await task  # AsyncMock ที่ถูก patch — จบทันที


@pytest.mark.asyncio
async def test_start_catchup_disabled_by_config():
    with patch.object(config, "STARTUP_CATCHUP_ENABLED", False):
        started = main.bot._start_catchup_once()
    assert started is False
    assert main.bot._catchup_task is None
    # ตั้ง flag กัน retry ซ้ำภายใน process เดียวกัน
    assert main.bot._catchup_started is True


@pytest.mark.asyncio
async def test_pace_retroactive_scan_skips_prefiltered():
    with patch.object(config, "RETROACTIVE_PACE_SECONDS", 0.05), \
         patch.object(main.asyncio, "sleep", new=AsyncMock()) as sleep_mock:
        # ข้อความที่ถูก Local Safe Pre-filter ข้าม → ไม่หน่วงเวลา
        await main._pace_retroactive_scan({"prefiltered": True})
        assert sleep_mock.await_count == 0
        # ข้อความที่ผ่านด่าน AI/D1 → หน่วงเวลาตาม RETROACTIVE_PACE_SECONDS
        await main._pace_retroactive_scan({"prefiltered": False})
        assert sleep_mock.await_count == 1
        # scan_result ว่าง/ไม่มี → หน่วงเวลา (ปลอดภัยไว้ก่อน)
        await main._pace_retroactive_scan(None)
        assert sleep_mock.await_count == 2
        await main._pace_retroactive_scan({})
        assert sleep_mock.await_count == 3


# ---------------------------------------------------------------------------
# 4) /scan-history — โหมด Dry-Run / Delete และ Per-Channel Lock
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_scan_history_dry_run_reports_without_deleting():
    messages = [make_mock_message(content=f"ข้อความย้อนหลัง {i}") for i in range(3)]
    channel = _make_history_channel(messages)
    interaction = _make_interaction(channel)
    calls: list = []

    async def fake_handle(message, retroactive=False, dry_run=False, scan_result=None):
        calls.append({"retroactive": retroactive, "dry_run": dry_run})
        if scan_result is not None:
            scan_result.update(
                {
                    "flagged": True,
                    "prefiltered": False,
                    "tier": "Tier 1 (High Threat)",
                    "choice": "SEVERE_TOXIC",
                    "reason": "AI SEVERE_TOXIC",
                    "nsfw_score": 0.0,
                    "nsfl_score": 0.0,
                    "message_id": message.id,
                    "deleted": False,
                }
            )
        return False

    with patch.object(main.moderator, "handle_message", new=fake_handle):
        await main.scan_history_command.callback(
            interaction, limit=10, mode="dry_run", channel=channel
        )

    # Defer ทันทีบรรทัดแรก (กัน Interaction Timeout)
    interaction.response.defer.assert_awaited_once_with(ephemeral=True)
    assert len(calls) == 3
    assert all(c["retroactive"] and c["dry_run"] for c in calls)
    # Dry-Run: ไม่ลบข้อความใดๆ
    for m in messages:
        m.delete.assert_not_awaited()
    text = interaction.followup.send.await_args.args[0]
    assert "โหมด**: `dry_run`" in text
    assert "ตรวจทั้งหมด**: `3`" in text
    assert "พบผิดกฎ**: `3`" in text
    assert "ลบสำเร็จ**: `0`" in text
    assert "https://discord.com/channels/100/300/" in text  # ลิงก์ jump_url ในรายงาน
    assert "\\n" not in text  # ห้ามมี backslash-n ดิบในรายงาน
    # Per-Channel Lock ถูกปลดล็อกใน finally เสมอ
    assert main._ACTIVE_RETRO_SCANS == set()


@pytest.mark.asyncio
async def test_scan_history_delete_mode_deletes_messages():
    messages = [make_mock_message(content=f"ข้อความย้อนหลัง {i}") for i in range(2)]
    channel = _make_history_channel(messages)
    interaction = _make_interaction(channel)

    async def fake_handle(message, retroactive=False, dry_run=False, scan_result=None):
        assert retroactive is True  # /scan-history ต้องใช้ท่อ retroactive เสมอ
        if scan_result is not None:
            scan_result.update(
                {
                    "flagged": True,
                    "prefiltered": False,
                    "tier": "Tier 1 (High Threat)",
                    "choice": "SEVERE_TOXIC",
                    "reason": "AI SEVERE_TOXIC",
                    "nsfw_score": 0.0,
                    "nsfl_score": 0.0,
                    "message_id": message.id,
                    "deleted": not dry_run,
                }
            )
        if not dry_run:
            await message.delete()
        return not dry_run

    with patch.object(main.moderator, "handle_message", new=fake_handle):
        await main.scan_history_command.callback(
            interaction, limit=10, mode="delete", channel=channel
        )

    for m in messages:
        m.delete.assert_awaited_once()
    text = interaction.followup.send.await_args.args[0]
    assert "โหมด**: `delete`" in text
    assert "ลบสำเร็จ**: `2`" in text
    assert messages[0].jump_url in text
    assert main._ACTIVE_RETRO_SCANS == set()


@pytest.mark.asyncio
async def test_scan_history_per_channel_lock_rejects_concurrent_scan():
    messages = [make_mock_message(content="ข้อความ")]
    channel = _make_history_channel(messages)
    interaction = _make_interaction(channel)
    # จำลองว่ามีการสแกนห้องนี้ค้างอยู่แล้ว
    main._ACTIVE_RETRO_SCANS.add(channel.id)
    try:
        await main.scan_history_command.callback(
            interaction, limit=10, mode="dry_run", channel=channel
        )
        text = interaction.followup.send.await_args.args[0]
        assert "กำลังถูกสแกนอยู่แล้ว" in text
        channel.history.assert_not_called()  # ห้ามรันซ้อนกัน — ไม่สแกนซ้ำ
    finally:
        main._ACTIVE_RETRO_SCANS.discard(channel.id)


def test_scan_history_command_registered_with_admin_gate():
    cmd = main.scan_history_command
    assert cmd.name == "scan-history"
    # จำกัดสิทธิ์แอดมิน (manage_messages หรือ administrator) ผ่าน has_permissions check
    assert len(cmd.checks) >= 1
    params = {p.name: p for p in cmd.parameters}
    assert params["limit"].default == 30
    assert params["mode"].default == "dry_run"


# ---------------------------------------------------------------------------
# 5) Report builders — ห้ามมี \\n ดิบโผล่ในข้อความที่ส่งจริง
# ---------------------------------------------------------------------------

def test_retroactive_mod_log_body_uses_real_newlines():
    msg = make_mock_message(content="ข้อความหยาบ")
    body = moderator_module._build_retroactive_mod_log_body(
        message=msg,
        is_tier1=True,
        choice="SEVERE_TOXIC",
        confidence=0.97,
        threat_prob=0.97,
        noul=1.0,
        max_nsfw_score=0.0,
        max_nsfl_score=0.0,
        ns_category="n/a",
        content_preview="ข้อความหยาบ",
        deleted=True,
    )
    assert "\\n" not in body
    assert "\n" in body
    assert "Retroactive Moderation" in body
    assert "ห้าม Timeout" in body


def test_scan_history_report_uses_real_newlines_and_caps_at_10_links():
    report = main._build_scan_history_report(
        "general",
        "dry_run",
        10,
        4,
        1,
        0,
        [
            {
                "jump_url": "https://discord.com/channels/1/2/3",
                "choice": "SEVERE_TOXIC",
                "tier": "Tier 1 (High Threat)",
            }
        ],
    )
    assert "\\n" not in report
    assert "\n" in report
    assert "Scan History Report — #general" in report
    assert "https://discord.com/channels/1/2/3" in report

    many = [
        {"jump_url": f"https://x/{i}", "choice": "IMPOLITE", "tier": "Tier 2 (Medium Threat)"}
        for i in range(20)
    ]
    report2 = main._build_scan_history_report("c", "delete", 20, 0, 20, 20, many)
    # ลิงก์ไปยังข้อความที่ถูกปักธงสูงสุด 10 รายการแรกเท่านั้น
    assert report2.count("https://x/") == 10
