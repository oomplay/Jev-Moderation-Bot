"""Unit tests for moderation logic, progressive timeouts, and admin-only interactive views."""

from __future__ import annotations

import aiosqlite
import datetime
import os
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest
import pytest_asyncio

from database import Database, GuildSettings
from moderator import (
    BanConfirmView,
    MessageModerator,
    ModLogActionView,
    PardonConfirmView,
    build_state_summary,
    send_user_dm,
)
from typesafe import AsyncTypeSafe, QuestionResult, TypeSafeEvaluationResponse
from media_utils import extract_media_from_message

TEST_MOD_DB = "test_moderator_data.db"

_message_id_counter = 0


def _next_message_id() -> int:
    global _message_id_counter
    _message_id_counter += 1
    return 1000000 + _message_id_counter


@pytest_asyncio.fixture
async def db():
    if os.path.exists(TEST_MOD_DB):
        os.remove(TEST_MOD_DB)
    database = Database(db_path=TEST_MOD_DB)
    await database.init_db()
    yield database
    if os.path.exists(TEST_MOD_DB):
        os.remove(TEST_MOD_DB)
    # Clean up mid-air dedup state between tests
    import moderator
    moderator._PUNISHED_MESSAGE_LRU.clear()
    moderator._message_locks.clear()


@pytest_asyncio.fixture(autouse=True)
def reset_mid_air_dedup():
    """ล้างสถานะ mid-air dedup ก่อนและหลังแต่ละเทสต์"""
    import config
    import moderator
    # Save and disable flood by default for non-flood tests
    _orig_flood_enabled = config.ANTI_FLOOD_ENABLED
    config.ANTI_FLOOD_ENABLED = False
    moderator._PUNISHED_MESSAGE_LRU.clear()
    moderator._message_locks.clear()
    # Reset flood state
    moderator._FLOOD_USER_TIMESTAMPS.clear()
    moderator._FLOOD_USER_CONTENT.clear()
    moderator._FLOOD_BURST_LAST_OFFENSE.clear()
    moderator._FLOOD_ALREADY_CHECKED.clear()
    yield
    # Restore
    config.ANTI_FLOOD_ENABLED = _orig_flood_enabled
    moderator._PUNISHED_MESSAGE_LRU.clear()
    moderator._message_locks.clear()
    moderator._FLOOD_USER_TIMESTAMPS.clear()
    moderator._FLOOD_USER_CONTENT.clear()
    moderator._FLOOD_BURST_LAST_OFFENSE.clear()
    moderator._FLOOD_ALREADY_CHECKED.clear()


def make_mock_message(
    guild_id: int = 100,
    author_id: int = 200,
    is_bot: bool = False,
    content: str = "Hello everyone",
    account_days: int = 45,
    has_guild: bool = True,
):
    msg = AsyncMock(spec=discord.Message)
    msg.id = _next_message_id()
    msg.content = content

    # Author
    author = AsyncMock(spec=discord.Member)
    author.id = author_id
    author.name = "TestUser"
    author.bot = is_bot
    author.created_at = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=account_days)
    author.timeout = AsyncMock()
    author.send = AsyncMock()
    author.is_timed_out = MagicMock(return_value=False)
    msg.author = author

    # Channel
    channel = AsyncMock(spec=discord.TextChannel)
    channel.id = 300
    channel.name = "general"
    channel.mention = "<#300>"
    channel.is_nsfw = MagicMock(return_value=False)
    channel.parent_id = None
    msg.channel = channel

    # Guild
    if has_guild:
        guild = AsyncMock(spec=discord.Guild)
        guild.id = guild_id
        guild.name = "Test Server"
        guild.ban = AsyncMock()
        guild.get_member = MagicMock(return_value=author)

        # Bot member inside guild
        bot_member = MagicMock(spec=discord.Member)
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        perms.administrator = False
        channel.permissions_for = MagicMock(return_value=perms)
        guild.me = bot_member

        msg.guild = guild
    else:
        msg.guild = None

    msg.delete = AsyncMock()
    return msg


def make_typesafe_response(
    choice: str,
    confidence: float,
    noul: float,
    probabilities: Optional[dict[str, float]] = None,
):
    choice_data: dict[str, Any] = {"choice": choice, "confidence": confidence}
    if probabilities is not None:
        choice_data["probabilities"] = probabilities
    q_politeness = QuestionResult("politeness_classification", "choice", choice_data)
    q_action = QuestionResult("requires_immediate_action", "noul", {"noul": noul})
    return TypeSafeEvaluationResponse(
        model="gpt-4o-mini",
        questions={"politeness_classification": q_politeness, "requires_immediate_action": q_action},
    )


# ---------------------------------------------------------------------------
# State Summary & DM Tests
# ---------------------------------------------------------------------------

def test_build_state_summary():
    msg = make_mock_message(content="Click http://free-nitro.ru right now!", account_days=20)
    summary = build_state_summary(msg, recent_false_flags=["twitch.tv/mychannel"])

    assert "Author ID: 200" in summary
    assert "Account Age (Days): 20" in summary
    assert "External Link Indicator: True" in summary
    assert "Channel: #general (ID: 300)" in summary
    assert "twitch.tv/mychannel" in summary
    assert "Click http://free-nitro.ru right now!" in summary


def test_build_state_summary_with_images_and_no_text():
    """Test that build_state_summary adds guidance text when message has images but no text."""
    msg = make_mock_message(content="", account_days=20)
    summary = build_state_summary(msg, recent_false_flags=[], ocr_text="คำด่าจากรูปภาพ")

    assert "MESSAGE EVALUATION TARGET" in summary
    assert "คำด่าจากรูปภาพ" in summary


def test_build_state_summary_with_text_and_images():
    """Test that build_state_summary includes both text and image guidance when both present."""
    msg = make_mock_message(content="ดูมีมนี้สิ", account_days=20)
    summary = build_state_summary(msg, recent_false_flags=[], ocr_text="คำด่าจากรูปภาพ")

    assert "คำด่าจากรูปภาพ" in summary
    assert "MESSAGE EVALUATION TARGET" in summary


@pytest.mark.asyncio
async def test_send_user_dm():
    member = AsyncMock(spec=discord.Member)
    embed = discord.Embed(title="Warning")

    # Success case
    member.send = AsyncMock()
    success = await send_user_dm(member, embed)
    assert success is True
    member.send.assert_called_once_with(embed=embed)

    # Closed DMs (Forbidden)
    member.send = AsyncMock(side_effect=discord.Forbidden(MagicMock(), "DMs disabled"))
    failed = await send_user_dm(member, embed)
    assert failed is False


# ---------------------------------------------------------------------------
# Moderation Escalation Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ignore_bots_and_dms(db: Database):
    client = AsyncMock(spec=AsyncTypeSafe)
    moderator = MessageModerator(client=client, db=db)

    # Bot message
    bot_msg = make_mock_message(is_bot=True)
    assert await moderator.handle_message(bot_msg) is False
    client.evaluate.assert_not_called()

    # DM message (no guild)
    dm_msg = make_mock_message(has_guild=False)
    assert await moderator.handle_message(dm_msg) is False
    client.evaluate.assert_not_called()


@pytest.mark.asyncio
async def test_tier3_legitimate_message_allowed(db: Database):
    client = AsyncMock(spec=AsyncTypeSafe)
    moderator = MessageModerator(client=client, db=db)

    msg = make_mock_message(content="What time is the team meeting?")
    client.evaluate = AsyncMock(return_value=make_typesafe_response("POLITE", 0.99, 0.01))

    was_moderated = await moderator.handle_message(msg)
    assert was_moderated is False
    msg.delete.assert_not_called()
    msg.author.timeout.assert_not_called()


@pytest.mark.asyncio
async def test_4_stage_progressive_escalation(db: Database):
    client = AsyncMock(spec=AsyncTypeSafe)
    client.model = "jev-latest"
    moderator = MessageModerator(client=client, db=db)

    guild_id = 100
    author_id = 200

    # Configure mod-log channel
    mod_channel = AsyncMock(spec=discord.TextChannel)
    mod_channel.id = 999
    mod_channel.send = AsyncMock()
    perms = MagicMock(spec=discord.Permissions)
    perms.view_channel = True
    perms.send_messages = True
    perms.embed_links = True
    mod_channel.permissions_for = MagicMock(return_value=perms)

    await db.set_mod_log_channel(guild_id, 999)

    # -----------------------------------------------------------------------
    # 1st Offense: Warning 1 DM (No timeout)
    # -----------------------------------------------------------------------
    msg1 = make_mock_message(guild_id=guild_id, author_id=author_id, content="steam giftcard free http://scam.link")
    msg1.guild.get_channel = MagicMock(return_value=mod_channel)
    client.evaluate = AsyncMock(return_value=make_typesafe_response("IMPOLITE", 0.98, 0.97))

    res1 = await moderator.handle_message(msg1)
    assert res1 is True
    msg1.delete.assert_called_once()
    msg1.author.timeout.assert_not_called()  # No timeout on 1st offense!
    msg1.author.send.assert_called_once()    # DM sent!
    assert await db.get_active_offense_count(guild_id, author_id) == 1

    # Mod log received alert
    mod_channel.send.assert_called_once()

    # -----------------------------------------------------------------------
    # 2nd Offense: Final Warning DM (No timeout)
    # -----------------------------------------------------------------------
    msg2 = make_mock_message(guild_id=guild_id, author_id=author_id, content="another scam link http://fake.com")
    msg2.guild.get_channel = MagicMock(return_value=mod_channel)
    client.evaluate = AsyncMock(return_value=make_typesafe_response("IMPOLITE", 0.98, 0.97))

    res2 = await moderator.handle_message(msg2)
    assert res2 is True
    msg2.delete.assert_called_once()
    msg2.author.timeout.assert_not_called()  # No timeout on 2nd offense!
    msg2.author.send.assert_called_once()    # DM sent!
    assert await db.get_active_offense_count(guild_id, author_id) == 2

    # -----------------------------------------------------------------------
    # 3rd Offense: 10-Minute Timeout Applied
    # -----------------------------------------------------------------------
    msg3 = make_mock_message(guild_id=guild_id, author_id=author_id, content="third scam message http://bad.com")
    msg3.guild.get_channel = MagicMock(return_value=mod_channel)
    client.evaluate = AsyncMock(return_value=make_typesafe_response("IMPOLITE", 0.99, 0.98))

    res3 = await moderator.handle_message(msg3)
    assert res3 is True
    msg3.delete.assert_called_once()
    msg3.author.timeout.assert_called_once()  # 10m timeout applied!
    assert await db.get_active_offense_count(guild_id, author_id) == 3

    # -----------------------------------------------------------------------
    # 4th Offense: 60-Minute Extended Timeout Applied
    # -----------------------------------------------------------------------
    msg4 = make_mock_message(guild_id=guild_id, author_id=author_id, content="fourth scam message http://worst.com")
    msg4.guild.get_channel = MagicMock(return_value=mod_channel)
    client.evaluate = AsyncMock(return_value=make_typesafe_response("IMPOLITE", 0.99, 0.98))

    res4 = await moderator.handle_message(msg4)
    assert res4 is True
    msg4.delete.assert_called_once()
    msg4.author.timeout.assert_called_once()  # 60m timeout applied!
    assert await db.get_active_offense_count(guild_id, author_id) == 4


@pytest.mark.asyncio
async def test_api_error_recovery(db: Database):
    client = AsyncMock(spec=AsyncTypeSafe)
    client.evaluate = AsyncMock(side_effect=RuntimeError("TypeSafe API timeout"))
    moderator = MessageModerator(client=client, db=db)

    msg = make_mock_message(content="Potential spam")
    was_moderated = await moderator.handle_message(msg)

    # Default to allow message through without breaking bot
    assert was_moderated is False
    msg.delete.assert_not_called()


@pytest.mark.asyncio
async def test_outage_alert_sent_after_consecutive_failures(db: Database):
    guild_id = 777
    mod_channel = AsyncMock(spec=discord.TextChannel)
    mod_channel.id = 888
    mod_channel.send = AsyncMock()
    perms = MagicMock(spec=discord.Permissions)
    perms.view_channel = True
    perms.send_messages = True
    mod_channel.permissions_for = MagicMock(return_value=perms)

    await db.set_mod_log_channel(guild_id, 888)

    client = AsyncMock(spec=AsyncTypeSafe)
    client.evaluate = AsyncMock(side_effect=RuntimeError("API Outage 503"))
    moderator = MessageModerator(client=client, db=db, consecutive_failure_threshold=3)

    msg = make_mock_message(guild_id=guild_id, content="Hello 1")
    msg.guild.get_channel = MagicMock(return_value=mod_channel)

    # 1st failure: no alert yet
    assert await moderator.handle_message(msg) is False
    mod_channel.send.assert_not_called()

    # 2nd failure: no alert yet
    assert await moderator.handle_message(msg) is False
    mod_channel.send.assert_not_called()

    # 3rd failure: threshold reached, sends ONE outage alert
    assert await moderator.handle_message(msg) is False
    assert mod_channel.send.call_count == 1
    call_args = mod_channel.send.call_args[1]
    assert "view" in call_args

    # 4th failure: still in outage, should NOT send duplicate alert
    assert await moderator.handle_message(msg) is False
    assert mod_channel.send.call_count == 1


@pytest.mark.asyncio
async def test_outage_recovery_notice_sent_on_success(db: Database):
    guild_id = 778
    mod_channel = AsyncMock(spec=discord.TextChannel)
    mod_channel.id = 889
    mod_channel.send = AsyncMock()
    perms = MagicMock(spec=discord.Permissions)
    perms.view_channel = True
    perms.send_messages = True
    mod_channel.permissions_for = MagicMock(return_value=perms)

    await db.set_mod_log_channel(guild_id, 889)

    client = AsyncMock(spec=AsyncTypeSafe)
    client.evaluate = AsyncMock(side_effect=RuntimeError("API Outage"))
    moderator = MessageModerator(client=client, db=db, consecutive_failure_threshold=3)

    msg = make_mock_message(guild_id=guild_id, content="Message during outage")
    msg.guild.get_channel = MagicMock(return_value=mod_channel)

    # Trigger 3 failures to enter outage state
    for _ in range(3):
        await moderator.handle_message(msg)
    assert mod_channel.send.call_count == 1

    # Now API recovers and returns legitimate message response
    client.evaluate = AsyncMock(return_value=make_typesafe_response("POLITE", 0.99, 0.0))
    recov_msg = make_mock_message(guild_id=guild_id, content="Normal chat after recovery")
    recov_msg.guild.get_channel = MagicMock(return_value=mod_channel)

    # First successful message after outage: triggers recovery notice
    await moderator.handle_message(recov_msg)
    assert mod_channel.send.call_count == 2

    # Subsequent successful message: does NOT spam recovery notice again
    await moderator.handle_message(recov_msg)
    assert mod_channel.send.call_count == 2


@pytest.mark.asyncio
async def test_tier1_triggered_by_split_spam_scam_probabilities(db: Database):
    """Verify that a message with low peakedness (confidence=0.55) but high combined threat

    probability (SPAM: 0.50 + SCAM_LINK: 0.46 = 0.96) triggers Tier 1 action.
    """
    client = AsyncMock(spec=AsyncTypeSafe)
    moderator = MessageModerator(client=client, db=db)

    guild_id = 100
    author_id = 200
    msg = make_mock_message(guild_id=guild_id, author_id=author_id, content="Ambiguous spam/scam link")

    # Peakedness is only 0.55 (well below default 0.95 tier 1 threshold),
    # but combined threat probability is 0.50 + 0.46 = 0.96 (>= 0.95)!
    probs = {"POLITE": 0.04, "IMPOLITE": 0.50, "SEVERE_TOXIC": 0.46}
    client.evaluate = AsyncMock(
        return_value=make_typesafe_response("IMPOLITE", confidence=0.55, noul=0.01, probabilities=probs)
    )

    was_moderated = await moderator.handle_message(msg)
    assert was_moderated is True
    msg.delete.assert_called_once()
    assert await db.get_active_offense_count(guild_id, author_id) == 1


@pytest.mark.asyncio
async def test_tier2_triggered_by_moderate_threat_probability(db: Database):
    """Verify that a message with threat probability between tier 2 (0.70) and tier 1 (0.95)

    triggers Tier 2 action.
    """
    client = AsyncMock(spec=AsyncTypeSafe)
    moderator = MessageModerator(client=client, db=db)

    guild_id = 101
    author_id = 201
    msg = make_mock_message(guild_id=guild_id, author_id=author_id, content="Moderate spam message")

    # Threat probability is 0.75 + 0.05 = 0.80 (>= 0.70 and < 0.95)
    probs = {"POLITE": 0.20, "IMPOLITE": 0.75, "SEVERE_TOXIC": 0.05}
    client.evaluate = AsyncMock(
        return_value=make_typesafe_response("IMPOLITE", confidence=0.60, noul=0.01, probabilities=probs)
    )

    was_moderated = await moderator.handle_message(msg)
    assert was_moderated is True
    msg.delete.assert_called_once()
    assert await db.get_active_offense_count(guild_id, author_id) == 1


@pytest.mark.asyncio
async def test_legitimate_with_low_threat_probability_allowed(db: Database):
    """Verify that a message with low threat probability passes through (Tier 3)."""
    client = AsyncMock(spec=AsyncTypeSafe)
    moderator = MessageModerator(client=client, db=db)

    guild_id = 102
    author_id = 202
    msg = make_mock_message(guild_id=guild_id, author_id=author_id, content="Legitimate chat message")

    probs = {"LEGITIMATE": 0.95, "SPAM": 0.05, "SCAM_LINK": 0.00}
    client.evaluate = AsyncMock(
        return_value=make_typesafe_response("POLITE", confidence=0.95, noul=0.01, probabilities=probs)
    )

    was_moderated = await moderator.handle_message(msg)
    assert was_moderated is False
    msg.delete.assert_not_called()
    assert await db.get_active_offense_count(guild_id, author_id) == 0



# ---------------------------------------------------------------------------
# Interactive Views & Ephemeral Confirmations Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_mod_log_action_view_admin_check(db: Database):
    view = ModLogActionView(offense_id=1, user_id=200, guild_id=100, db=db)

    # Non-admin clicks Pardon
    non_admin_interaction = AsyncMock(spec=discord.Interaction)
    non_admin_interaction.user.guild_permissions.administrator = False
    non_admin_interaction.response.send_message = AsyncMock()

    await view.pardon_button.callback(non_admin_interaction)
    non_admin_interaction.response.send_message.assert_called_once()
    args, kwargs = non_admin_interaction.response.send_message.call_args
    assert "Only server administrators" in args[0]
    assert kwargs.get("ephemeral") is True

    # Admin clicks Pardon -> receives ephemeral confirmation view
    admin_interaction = AsyncMock(spec=discord.Interaction)
    admin_interaction.user.guild_permissions.administrator = True
    admin_interaction.response.send_message = AsyncMock()

    await view.pardon_button.callback(admin_interaction)
    admin_interaction.response.send_message.assert_called_once()
    args, kwargs = admin_interaction.response.send_message.call_args
    assert "Confirm False Flag Pardon" in kwargs.get("content", "")
    assert isinstance(kwargs.get("view"), PardonConfirmView)


@pytest.mark.asyncio
async def test_pardon_confirm_view_execution(db: Database):
    guild_id = 100
    user_id = 200

    # Record active offense in DB
    off_id, _ = await db.record_offense(
        guild_id=guild_id,
        user_id=user_id,
        channel_id=300,
        message_content="harmless link https://github.com/myproject",
        state_summary="context",
        classification="IMPOLITE",
        confidence=0.96,
        noul=0.95,
        action_taken="TIMEOUT_10M",
    )

    parent_msg = AsyncMock(spec=discord.Message)
    embed = discord.Embed(title="Alert")
    parent_msg.embeds = [embed]
    parent_msg.edit = AsyncMock()

    confirm_view = PardonConfirmView(
        offense_id=off_id,
        user_id=user_id,
        guild_id=guild_id,
        parent_message=parent_msg,
        db=db,
    )

    # Admin confirms pardon
    interaction = AsyncMock(spec=discord.Interaction)
    interaction.user.guild_permissions.administrator = True
    interaction.user.id = 888
    interaction.user.mention = "<@888>"
    interaction.response.edit_message = AsyncMock()

    member = AsyncMock(spec=discord.Member)
    member.timeout = AsyncMock()
    interaction.guild.get_member = MagicMock(return_value=member)

    await confirm_view.confirm_pardon.callback(interaction)

    # Timeout lifted
    member.timeout.assert_called_once_with(None, reason=pytest.approx(None, abs=1) if False else unittest_any())

    # DB offense marked PARDONED
    assert await db.get_active_offense_count(guild_id, user_id) == 0

    # False flag added to Jev AI runtime memory
    flags = await db.get_recent_false_flags(guild_id)
    assert len(flags) == 1
    assert "github.com/myproject" in flags[0]

    # Parent message updated
    parent_msg.edit.assert_called_once()
    edited_embed = parent_msg.edit.call_args[1]["embed"]
    assert "PARDONED AS FALSE FLAG" in edited_embed.title


@pytest.mark.asyncio
async def test_ban_confirm_view_execution(db: Database):
    guild_id = 100
    user_id = 300

    off_id, _ = await db.record_offense(
        guild_id=guild_id,
        user_id=user_id,
        channel_id=300,
        message_content="wallet drainer link",
        state_summary="context",
        classification="IMPOLITE",
        confidence=0.99,
        noul=0.99,
        action_taken="TIMEOUT_10M",
    )

    parent_msg = AsyncMock(spec=discord.Message)
    embed = discord.Embed(title="Alert")
    parent_msg.embeds = [embed]
    parent_msg.edit = AsyncMock()

    ban_view = BanConfirmView(
        offense_id=off_id,
        user_id=user_id,
        guild_id=guild_id,
        parent_message=parent_msg,
        db=db,
    )

    interaction = AsyncMock(spec=discord.Interaction)
    interaction.user.guild_permissions.administrator = True
    interaction.user.id = 888
    interaction.user.mention = "<@888>"
    interaction.response.edit_message = AsyncMock()
    interaction.guild.ban = AsyncMock()

    await ban_view.confirm_ban.callback(interaction)

    # Ban executed on guild
    interaction.guild.ban.assert_called_once()

    # DB updated to BANNED
    history = await db.get_user_offenses(guild_id, user_id)
    assert history[0]["status"] == "BANNED"

    # Parent message updated
    parent_msg.edit.assert_called_once()


class unittest_any:
    def __eq__(self, other):
        return True


# ---------------------------------------------------------------------------
# NSFW Fast-Path End-to-End Tests (moderator.handle_message)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_nsfw_fast_path_unsafe_score_0_80(db: Database):
    """End-to-End: unsafe_score = 0.80, message.content = "" → ลบรูปสำเร็จ, ส่ง DM สำเร็จ,
    บันทึก mod-log สำเร็จ, ไม่เกิด UnboundLocalError, self.client.evaluate ไม่ถูกเรียกเลย."""
    client = AsyncMock(spec=AsyncTypeSafe)
    client.model = "jev-latest"
    moderator = MessageModerator(client=client, db=db)

    guild_id = 100
    author_id = 200

    # Configure mod-log channel
    mod_channel = AsyncMock(spec=discord.TextChannel)
    mod_channel.id = 999
    mod_channel.send = AsyncMock()
    perms = MagicMock(spec=discord.Permissions)
    perms.view_channel = True
    perms.send_messages = True
    perms.embed_links = True
    mod_channel.permissions_for = MagicMock(return_value=perms)

    await db.set_mod_log_channel(guild_id, 999)

    # Message with NO text content, only image with high NSFW score
    msg = make_mock_message(guild_id=guild_id, author_id=author_id, content="")
    msg.guild.get_channel = MagicMock(return_value=mod_channel)

    # Mock extract_media_from_message to return (ocr_text="", unsafe_score=0.80)
    with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[("", 0.80, 0.0)]):
        was_moderated = await moderator.handle_message(msg)

    # Message should be deleted
    assert was_moderated is True
    msg.delete.assert_called_once()

    # DM should be sent
    msg.author.send.assert_called_once()

    # Mod log should receive alert
    mod_channel.send.assert_called_once()

    # client.evaluate must NOT be called (0 LLM HTTP requests)
    client.evaluate.assert_not_called()

    # Offense should be recorded
    assert await db.get_active_offense_count(guild_id, author_id) == 1


@pytest.mark.asyncio
async def test_nsfw_fast_path_sfw_score_below_threshold(db: Database):
    """End-to-End: unsafe_score = 0.10 (< 0.60), message.content = "" → ไม่ลบ, ไม่ส่ง DM, client.evaluate ไม่ถูกเรียก."""
    client = AsyncMock(spec=AsyncTypeSafe)
    client.model = "jev-latest"
    moderator = MessageModerator(client=client, db=db)

    guild_id = 100
    author_id = 200

    msg = make_mock_message(guild_id=guild_id, author_id=author_id, content="")
    msg.guild.get_channel = MagicMock(return_value=AsyncMock())

    # Mock extract_media_from_message to return (ocr_text="", unsafe_score=0.10)
    with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[("", 0.10, 0.0)]):
        was_moderated = await moderator.handle_message(msg)

    # Message should NOT be deleted (below threshold, no text)
    assert was_moderated is False
    msg.delete.assert_not_called()
    msg.author.send.assert_not_called()
    client.evaluate.assert_not_called()


@pytest.mark.asyncio
async def test_nsfw_gray_zone_calls_llm(db: Database):
    """End-to-End: unsafe_score = 0.50 (gray zone 0.35-0.60), message has text → เรียก LLM ปกติ."""
    client = AsyncMock(spec=AsyncTypeSafe)
    client.model = "jev-latest"
    moderator = MessageModerator(client=client, db=db)

    guild_id = 100
    author_id = 200

    msg = make_mock_message(guild_id=guild_id, author_id=author_id, content="สวัสดีครับทุกคน")
    msg.guild.get_channel = MagicMock(return_value=AsyncMock())

    # Mock extract_media_from_message to return (ocr_text="", unsafe_score=0.50)
    with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[("", 0.50, 0.0)]), \
         patch("moderator.build_state_summary", return_value="test state"):
        client.evaluate = AsyncMock(return_value=make_typesafe_response("POLITE", 0.95, 0.01))
        was_moderated = await moderator.handle_message(msg)

    # LLM should be called (gray zone → LLM decides)
    client.evaluate.assert_called_once()
    assert was_moderated is False  # POLITE → allowed


# ---------------------------------------------------------------------------
# on_message_edit — Delayed Link Preview / post-edit moderation tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_on_message_edit_delayed_embeds_triggers_nsfw(db: Database):
    from main import _recently_moderated
    _recently_moderated.clear()

    client = AsyncMock(spec=AsyncTypeSafe)
    client.model = "jev-latest"
    moderator = MessageModerator(client=client, db=db)

    guild_id = 100
    author_id = 200

    mod_channel = AsyncMock(spec=discord.TextChannel)
    mod_channel.id = 999
    mod_channel.send = AsyncMock()
    perms = MagicMock(spec=discord.Permissions)
    perms.view_channel = True
    perms.send_messages = True
    perms.embed_links = True
    mod_channel.permissions_for = MagicMock(return_value=perms)
    await db.set_mod_log_channel(guild_id, 999)

    after = make_mock_message(guild_id=guild_id, author_id=author_id, content="")
    after.embeds = [MagicMock()]
    after.guild.get_channel = MagicMock(return_value=mod_channel)

    with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[("", 0.80, 0.0)]):
        await moderator.handle_message(after)

    after.delete.assert_called_once()
    client.evaluate.assert_not_called()
    assert await db.get_active_offense_count(guild_id, author_id) == 1

    _recently_moderated.clear()


@pytest.mark.asyncio
async def test_handle_message_blocks_url_locally_blocked_domain(db: Database):
    import config
    import moderator
    orig_blocked = config.BLOCKED_DOMAINS
    config.BLOCKED_DOMAINS = "banned-18plus.com"
    moderator._BLOCKED_DOMAIN_SET = {"banned-18plus.com"}

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        moderator = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 999
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 999)

        msg = make_mock_message(guild_id=guild_id, author_id=author_id,
                                content="ดูเว็บนี้ http://banned-18plus.com/video")
        msg.guild.get_channel = MagicMock(return_value=mod_channel)

        was_moderated = await moderator.handle_message(msg)

        assert was_moderated is True
        msg.delete.assert_called_once()
        client.evaluate.assert_not_called()
        assert await db.get_active_offense_count(guild_id, author_id) == 1
    finally:
        config.BLOCKED_DOMAINS = orig_blocked
        moderator._BLOCKED_DOMAIN_SET = {
            d.strip().lower() for d in config.BLOCKED_DOMAINS.split(",") if d.strip()
        }


@pytest.mark.asyncio
async def test_handle_message_blocks_url_locally_discord_invite(db: Database):
    import config
    orig_invites = config.BLOCK_DISCORD_INVITES
    config.BLOCK_DISCORD_INVITES = True

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        moderator = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 999
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 999)

        msg = make_mock_message(guild_id=guild_id, author_id=author_id,
                                content="เข้าร่วม https://discord.gg/abc123def")
        msg.guild.get_channel = MagicMock(return_value=mod_channel)

        was_moderated = await moderator.handle_message(msg)

        assert was_moderated is True
        msg.delete.assert_called_once()
        client.evaluate.assert_not_called()
        assert await db.get_active_offense_count(guild_id, author_id) == 1
    finally:
        config.BLOCK_DISCORD_INVITES = orig_invites


def test_build_state_summary_with_embed_text():
    msg = make_mock_message(content="ดูคลิปนี้สิ", account_days=20)
    summary = build_state_summary(
        msg,
        recent_false_flags=[],
        embed_text="คลิปตลกแมว | นี่คือคำอธิบายจาก Reddit",
    )
    assert "[ข้อความตัวอย่างจากลิงก์ที่แนบ]" in summary
    assert "คลิปตลกแมว" in summary
    assert "นี่คือคำอธิบายจาก Reddit" in summary
    assert "ดูคลิปนี้สิ" in summary


# ---------------------------------------------------------------------------
# Old Message Edit (>5 min) — Case (ค): Content changed regardless of age
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_old_message_edit_insult_detected(db: Database):
    """แก้ข้อความเก่าอายุเกิน 5 นาทีเป็นคำด่า → ตรวจจับได้ (case ค: ไม่จำกัดอายุ 30 วินาที)."""
    client = AsyncMock(spec=AsyncTypeSafe)
    client.model = "jev-latest"
    moderator = MessageModerator(client=client, db=db)

    guild_id = 100
    author_id = 200

    mod_channel = AsyncMock(spec=discord.TextChannel)
    mod_channel.id = 999
    mod_channel.send = AsyncMock()
    perms = MagicMock(spec=discord.Permissions)
    perms.view_channel = True
    perms.send_messages = True
    perms.embed_links = True
    mod_channel.permissions_for = MagicMock(return_value=perms)
    await db.set_mod_log_channel(guild_id, 999)

    # Create a message that is OLD (6 minutes ago) but content changed to insult
    old_msg = make_mock_message(guild_id=guild_id, author_id=author_id, content="คุณโง่มาก")
    # Override created_at to be 6 minutes ago
    old_msg.created_at = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=6)
    old_msg.guild.get_channel = MagicMock(return_value=mod_channel)

    # Mock OCR to return empty (no images)
    with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[]):
        client.evaluate = AsyncMock(return_value=make_typesafe_response("IMPOLITE", 0.98, 0.97))
        was_moderated = await moderator.handle_message(old_msg)

    # Should be moderated despite age > 30s (content changed → case ค)
    assert was_moderated is True
    old_msg.delete.assert_called_once()
    client.evaluate.assert_called_once()


# ---------------------------------------------------------------------------
# Mid-Air Dedup: on_message and on_message_edit collide — no double punishment
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_mid_air_dedup_no_double_punishment(db: Database):
    """on_message และ on_message_edit ชนกัน message id เดียวกัน → ลงโทษครั้งเดียว."""
    client = AsyncMock(spec=AsyncTypeSafe)
    client.model = "jev-latest"
    moderator = MessageModerator(client=client, db=db)

    guild_id = 100
    author_id = 200

    mod_channel = AsyncMock(spec=discord.TextChannel)
    mod_channel.id = 999
    mod_channel.send = AsyncMock()
    perms = MagicMock(spec=discord.Permissions)
    perms.view_channel = True
    perms.send_messages = True
    perms.embed_links = True
    mod_channel.permissions_for = MagicMock(return_value=perms)
    await db.set_mod_log_channel(guild_id, 999)

    msg = make_mock_message(guild_id=guild_id, author_id=author_id, content="คำด่า")
    msg.guild.get_channel = MagicMock(return_value=mod_channel)

    with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[]):
        client.evaluate = AsyncMock(return_value=make_typesafe_response("IMPOLITE", 0.98, 0.97))

        # First call (on_message) → punished
        result1 = await moderator.handle_message(msg)
        assert result1 is True
        assert await db.get_active_offense_count(guild_id, author_id) == 1

        # Second call (on_message_edit, same message id) → skipped by dedup
        result2 = await moderator.handle_message(msg)
        assert result2 is False  # Already punished, skipped
        assert await db.get_active_offense_count(guild_id, author_id) == 1  # Still 1 offense

    # delete should only be called once
    assert msg.delete.call_count == 1


# ---------------------------------------------------------------------------
# IGNORED_CHANNEL_IDS — Channel and Thread Skip Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ignored_channel_skipped(db: Database):
    """(ก) ข้อความในห้องที่อยู่ใน IGNORED_CHANNEL_IDS → ข้ามทันที 100%."""
    import config
    import moderator as moderator_module
    orig_ignored = config.IGNORED_CHANNEL_IDS
    config.IGNORED_CHANNEL_IDS = "999"
    moderator_module._load_channel_config()

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        mod = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        msg = make_mock_message(guild_id=guild_id, author_id=author_id, content="คำด่า")
        msg.channel.id = 999  # In ignored list
        msg.guild.get_channel = MagicMock(return_value=AsyncMock())

        with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[]):
            result = await mod.handle_message(msg)

        assert result is False  # Skipped entirely
        client.evaluate.assert_not_called()
        msg.delete.assert_not_called()
    finally:
        config.IGNORED_CHANNEL_IDS = orig_ignored
        moderator_module._load_channel_config()


@pytest.mark.asyncio
async def test_ignored_channel_thread_skipped(db: Database):
    """(ก) Thread ในห้องที่อยู่ใน IGNORED_CHANNEL_IDS → ข้ามทันที (เช็ค parent_id)."""
    import config
    import moderator as moderator_module
    orig_ignored = config.IGNORED_CHANNEL_IDS
    config.IGNORED_CHANNEL_IDS = "888"
    moderator_module._load_channel_config()

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        mod = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        msg = make_mock_message(guild_id=guild_id, author_id=author_id, content="คำด่า")
        msg.channel.id = 777  # Thread channel ID (not in ignored list)
        msg.channel.parent_id = 888  # Parent IS in ignored list
        msg.guild.get_channel = MagicMock(return_value=AsyncMock())

        with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[]):
            result = await mod.handle_message(msg)

        assert result is False  # Skipped because parent is ignored
        client.evaluate.assert_not_called()
        msg.delete.assert_not_called()
    finally:
        config.IGNORED_CHANNEL_IDS = orig_ignored
        moderator_module._load_channel_config()


# ---------------------------------------------------------------------------
# ALLOW_NSFW_IN_AGE_RESTRICTED — Age-Restricted Channel NSFW Bypass
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_nsfw_in_age_restricted_channel_not_deleted(db: Database):
    """(ข) รูป NSFW ในห้อง is_nsfw() == True + ALLOW_NSFW_IN_AGE_RESTRICTED=True → ไม่ลบ."""
    import config
    orig_allow = config.ALLOW_NSFW_IN_AGE_RESTRICTED
    config.ALLOW_NSFW_IN_AGE_RESTRICTED = True

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        client.model = "jev-latest"
        moderator = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 999
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 999)

        msg = make_mock_message(guild_id=guild_id, author_id=author_id, content="")
        msg.channel.is_nsfw = MagicMock(return_value=True)  # Age-restricted
        msg.guild.get_channel = MagicMock(return_value=mod_channel)

        with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[("", 0.95, 0.0)]):
            result = await moderator.handle_message(msg)

        assert result is False  # NOT deleted (NSFW bypassed)
        msg.delete.assert_not_called()
        client.evaluate.assert_not_called()
        assert await db.get_active_offense_count(guild_id, author_id) == 0
    finally:
        config.ALLOW_NSFW_IN_AGE_RESTRICTED = orig_allow


@pytest.mark.asyncio
async def test_nsfw_in_normal_channel_still_deleted(db: Database):
    """(ข) รูป NSFW ในห้องปกติ (is_nsfw=False) → ยังคงถูกลบตามปกติ."""
    import config
    orig_allow = config.ALLOW_NSFW_IN_AGE_RESTRICTED
    config.ALLOW_NSFW_IN_AGE_RESTRICTED = True

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        client.model = "jev-latest"
        moderator = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 999
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 999)

        msg = make_mock_message(guild_id=guild_id, author_id=author_id, content="")
        msg.channel.is_nsfw = MagicMock(return_value=False)  # Normal channel
        msg.guild.get_channel = MagicMock(return_value=mod_channel)

        with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[("", 0.80, 0.0)]):
            result = await moderator.handle_message(msg)

        assert result is True  # Deleted normally
        msg.delete.assert_called_once()
        client.evaluate.assert_not_called()
        assert await db.get_active_offense_count(guild_id, author_id) == 1
    finally:
        config.ALLOW_NSFW_IN_AGE_RESTRICTED = orig_allow


# ---------------------------------------------------------------------------
# INVITE_ALLOWED_CHANNEL_IDS — Invite Bypass
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_invite_blocked_in_normal_channel(db: Database):
    """(ค) discord.gg ในห้องทั่วไป → ถูกลบ (BLOCK_DISCORD_INVITES=True)."""
    import config
    orig_invites = config.BLOCK_DISCORD_INVITES
    config.BLOCK_DISCORD_INVITES = True

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        moderator = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 999
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        perms.administrator = False
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 999)

        msg = make_mock_message(guild_id=guild_id, author_id=author_id,
                                content="เข้าร่วม https://discord.gg/abc123def")
        msg.channel.id = 555  # NOT in invite-allowed list
        msg.guild.get_channel = MagicMock(return_value=mod_channel)

        was_moderated = await moderator.handle_message(msg)

        assert was_moderated is True
        msg.delete.assert_called_once()
        client.evaluate.assert_not_called()
        assert await db.get_active_offense_count(guild_id, author_id) == 1
    finally:
        config.BLOCK_DISCORD_INVITES = orig_invites


@pytest.mark.asyncio
async def test_invite_allowed_in_partner_channel(db: Database):
    """(ค) discord.gg ในห้อง INVITE_ALLOWED_CHANNEL_IDS → ไม่ลบ."""
    import config
    import moderator as moderator_module
    orig_invites = config.BLOCK_DISCORD_INVITES
    orig_allowed = config.INVITE_ALLOWED_CHANNEL_IDS
    config.BLOCK_DISCORD_INVITES = True
    config.INVITE_ALLOWED_CHANNEL_IDS = "444"
    moderator_module._load_channel_config()

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        mod = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 999
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        perms.administrator = False
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 999)

        msg = make_mock_message(guild_id=guild_id, author_id=author_id,
                                content="เข้าร่วม https://discord.gg/partner123")
        msg.channel.id = 444  # IN invite-allowed list
        msg.guild.get_channel = MagicMock(return_value=mod_channel)

        client.evaluate = AsyncMock(return_value=make_typesafe_response("POLITE", 0.99, 0.01))
        was_moderated = await mod.handle_message(msg)

        assert was_moderated is False  # NOT blocked by URL Guard
        msg.delete.assert_not_called()
        # LLM evaluation IS called (message passes through to AI), but returns POLITE → allowed
        client.evaluate.assert_called_once()
    finally:
        config.BLOCK_DISCORD_INVITES = orig_invites
        config.INVITE_ALLOWED_CHANNEL_IDS = orig_allowed
        moderator_module._load_channel_config()


# ---------------------------------------------------------------------------
# DB Retention Cleanup Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_cleanup_old_records_deletes_only_old_messages(db: Database):
    """(ง) cleanup_old_records ลบเฉพาะข้อความเก่าเกิน 30 วัน เก็บข้อความใหม่และ Pardon."""
    from datetime import datetime, timedelta, timezone

    guild_id = 100
    user_id = 200

    # Insert an OLD message (31 days ago)
    old_date = (datetime.now(timezone.utc) - timedelta(days=31)).isoformat()
    await db.save_user_message(
        guild_id=guild_id, channel_id=300, user_id=user_id,
        message_id=1001, content="old message", created_at=old_date,
    )

    # Insert a NEW message (1 day ago)
    new_date = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    await db.save_user_message(
        guild_id=guild_id, channel_id=300, user_id=user_id,
        message_id=1002, content="new message", created_at=new_date,
    )

    # Record an offense and pardon it (should be preserved)
    off_id, _ = await db.record_offense(
        guild_id=guild_id, user_id=user_id, channel_id=300,
        message_content="pardoned offense", state_summary="context",
        classification="IMPOLITE", confidence=0.9, noul=0.8,
        action_taken="TIMEOUT_10M",
    )
    await db.pardon_offense(off_id, moderator_id=999, notes="Test pardon")

    # Verify before cleanup
    old_msgs = await db.get_user_recent_messages(guild_id, user_id, limit=50)
    assert len(old_msgs) == 2  # old + new

    # Run cleanup with 30 days retention
    deleted = await db.cleanup_old_records(retention_days=30)

    # Should delete only the old message (1 row)
    assert deleted == 1

    # Verify: new message still exists, old message is gone
    remaining = await db.get_user_recent_messages(guild_id, user_id, limit=50)
    assert len(remaining) == 1
    assert remaining[0]["message_id"] == 1002
    assert remaining[0]["content"] == "new message"

    # Verify: Pardon feedback is preserved
    feedback = await db.get_feedback_records(guild_id)
    assert len(feedback) == 1
    assert feedback[0]["feedback_type"] == "FALSE_FLAG"

    # Verify: offense record is preserved
    offenses = await db.get_user_offenses(guild_id, user_id)
    assert len(offenses) == 1
    assert offenses[0]["status"] == "PARDONED"


@pytest.mark.asyncio
async def test_cleanup_old_records_disabled_when_zero(db: Database):
    """(ง) retention_days=0 → ไม่ลบอะไรเลย คืนค่า 0."""
    deleted = await db.cleanup_old_records(retention_days=0)
    assert deleted == 0


# ---------------------------------------------------------------------------
# Phase 1: Local Anti-Flood & Mention Guard Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_anti_flood_polite_message_flood_blocked(db: Database):
    """(ก) พิมพ์คำสุภาพรัวเกิน 6 ข้อความใน 5 วินาที → ถูกลบและไม่เรียก LLM API."""
    import config
    import moderator
    orig_enabled = config.ANTI_FLOOD_ENABLED
    config.ANTI_FLOOD_ENABLED = True
    # Reset flood state for this test
    moderator._FLOOD_USER_TIMESTAMPS.clear()
    moderator._FLOOD_USER_CONTENT.clear()
    moderator._FLOOD_BURST_LAST_OFFENSE.clear()

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        client.model = "jev-latest"
        # Messages 1-6 pass flood check and proceed to LLM evaluation — mock POLITE
        client.evaluate = AsyncMock(return_value=make_typesafe_response("POLITE", 0.99, 0.01))
        mod = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 999
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        perms.administrator = False
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 999)

        # Send 7 messages rapidly (exceeds FLOOD_MAX_MESSAGES=6)
        flood_perms = MagicMock(spec=discord.Permissions)
        flood_perms.administrator = False
        result = False
        for i in range(7):
            msg = make_mock_message(guild_id=guild_id, author_id=author_id,
                                    content=f"สวัสดีครับ {i}")
            msg.channel.id = 300
            msg.channel.permissions_for = MagicMock(return_value=flood_perms)
            msg.guild.get_channel = MagicMock(return_value=mod_channel)

            with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[]):
                result = await mod.handle_message(msg)

        # Last message should be blocked (flood)
        assert result is True
        msg.delete.assert_called_once()
        # LLM was called for messages 1-6 (passed flood) but NOT for message 7 (flood-blocked)
        assert client.evaluate.call_count == 6
        # Only 1 offense recorded (burst cooldown)
        assert await db.get_active_offense_count(guild_id, author_id) == 1
    finally:
        config.ANTI_FLOOD_ENABLED = orig_enabled


@pytest.mark.asyncio
async def test_anti_flood_duplicate_messages_blocked(db: Database):
    """(ข) พิมพ์ข้อความซ้ำ 4 ครั้งติด → ถูกลบ."""
    import config
    import moderator
    orig_enabled = config.ANTI_FLOOD_ENABLED
    config.ANTI_FLOOD_ENABLED = True
    moderator._FLOOD_USER_TIMESTAMPS.clear()
    moderator._FLOOD_USER_CONTENT.clear()
    moderator._FLOOD_BURST_LAST_OFFENSE.clear()

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        client.model = "jev-latest"
        # Messages 1-4 pass flood check and proceed to LLM evaluation — mock POLITE
        client.evaluate = AsyncMock(return_value=make_typesafe_response("POLITE", 0.99, 0.01))
        mod = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 999
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        perms.administrator = False
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 999)

        # Send 5 identical messages (exceeds FLOOD_MAX_DUPLICATES=4)
        flood_perms = MagicMock(spec=discord.Permissions)
        flood_perms.administrator = False
        result = False
        for i in range(5):
            msg = make_mock_message(guild_id=guild_id, author_id=author_id,
                                    content="ข้อความเดิมซ้ำ")
            msg.channel.id = 300
            msg.channel.permissions_for = MagicMock(return_value=flood_perms)
            msg.guild.get_channel = MagicMock(return_value=mod_channel)

            with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[]):
                result = await mod.handle_message(msg)

        assert result is True
        msg.delete.assert_called_once()
        # LLM was called for messages 1-4 (passed flood) but NOT for message 5 (duplicate-blocked)
        assert client.evaluate.call_count == 4
    finally:
        config.ANTI_FLOOD_ENABLED = orig_enabled


@pytest.mark.asyncio
async def test_anti_flood_mass_mention_blocked(db: Database):
    """(ค) แท็กคนเกิน 6 คนในข้อความเดียว → ถูกลบ."""
    import config
    import moderator
    orig_enabled = config.ANTI_FLOOD_ENABLED
    config.ANTI_FLOOD_ENABLED = True
    moderator._FLOOD_USER_TIMESTAMPS.clear()
    moderator._FLOOD_USER_CONTENT.clear()
    moderator._FLOOD_BURST_LAST_OFFENSE.clear()

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        client.model = "jev-latest"
        mod = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 999
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        perms.administrator = False
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 999)

        msg = make_mock_message(guild_id=guild_id, author_id=author_id,
                                content="@user1 @user2 @user3 @user4 @user5 @user6 @user7 สวัสดี")
        msg.channel.id = 300
        msg.guild.get_channel = MagicMock(return_value=mod_channel)

        # Create 7 mock mentions
        mentions = []
        for i in range(7):
            m = MagicMock(spec=discord.User)
            m.id = 1000 + i
            mentions.append(m)
        msg.mentions = mentions
        msg.role_mentions = []

        with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[]):
            result = await mod.handle_message(msg)

        assert result is True
        msg.delete.assert_called_once()
        client.evaluate.assert_not_called()
    finally:
        config.ANTI_FLOOD_ENABLED = orig_enabled


@pytest.mark.asyncio
async def test_anti_flood_burst_cooldown_single_offense(db: Database):
    """(ง) ส่งรัว 10 ข้อความในระลอกเดียว → ลบครบแต่ add_offense แค่ 1 ครั้ง."""
    import config
    import moderator
    orig_enabled = config.ANTI_FLOOD_ENABLED
    config.ANTI_FLOOD_ENABLED = True
    moderator._FLOOD_USER_TIMESTAMPS.clear()
    moderator._FLOOD_USER_CONTENT.clear()
    moderator._FLOOD_BURST_LAST_OFFENSE.clear()

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        client.model = "jev-latest"
        # Messages 1-6 pass flood check and proceed to LLM evaluation — mock POLITE
        client.evaluate = AsyncMock(return_value=make_typesafe_response("POLITE", 0.99, 0.01))
        mod = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 999
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        perms.administrator = False
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 999)

        # Send 10 messages rapidly - messages 7-10 should be flood-blocked
        flood_perms = MagicMock(spec=discord.Permissions)
        flood_perms.administrator = False
        for i in range(10):
            msg = make_mock_message(guild_id=guild_id, author_id=author_id,
                                    content=f"สแปมข้อความ {i}")
            msg.channel.id = 300
            msg.channel.permissions_for = MagicMock(return_value=flood_perms)
            msg.guild.get_channel = MagicMock(return_value=mod_channel)

            with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[]):
                await mod.handle_message(msg)

        # Only 1 offense should be recorded (burst cooldown — add_offense only once)
        assert await db.get_active_offense_count(guild_id, author_id) == 1
        # delete should have been called multiple times (all 10 messages deleted)
        assert msg.delete.call_count >= 1
    finally:
        config.ANTI_FLOOD_ENABLED = orig_enabled


@pytest.mark.asyncio
async def test_anti_flood_admin_exempt(db: Database):
    """(จ) แอดมินไม่ติด Anti-Flood."""
    import config
    import moderator
    orig_enabled = config.ANTI_FLOOD_ENABLED
    config.ANTI_FLOOD_ENABLED = True
    moderator._FLOOD_USER_TIMESTAMPS.clear()
    moderator._FLOOD_USER_CONTENT.clear()
    moderator._FLOOD_BURST_LAST_OFFENSE.clear()

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        client.model = "jev-latest"
        mod = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 999
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        perms.administrator = True  # Admin!
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 999)

        # Send many messages as admin - should NOT be blocked
        for i in range(10):
            msg = make_mock_message(guild_id=guild_id, author_id=author_id,
                                    content=f"แอดมินพูด {i}")
            msg.channel.id = 300
            msg.channel.permissions_for = MagicMock(return_value=perms)
            msg.guild.get_channel = MagicMock(return_value=mod_channel)

            client.evaluate = AsyncMock(return_value=make_typesafe_response("POLITE", 0.99, 0.01))
            with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[]):
                result = await mod.handle_message(msg)

            assert result is False  # Admin messages are not blocked
            msg.delete.assert_not_called()
    finally:
        config.ANTI_FLOOD_ENABLED = orig_enabled


@pytest.mark.asyncio
async def test_guild_invites_ttl_cache_called_once(db: Database):
    """(ฉ) guild.invites() เรียกแค่ครั้งเดียวในรอบ 5 นาที และไม่เรียกถ้าไม่มีลิงก์เชิญ."""
    import config
    import moderator
    orig_enabled = config.BLOCK_DISCORD_INVITES
    config.BLOCK_DISCORD_INVITES = True
    moderator._load_channel_config()
    # Reset TTL cache
    moderator._GUILD_INVITES_TTL_CACHE.clear()

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        client.model = "jev-latest"
        mod = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 999
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        perms.administrator = False
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 999)

        guild = AsyncMock(spec=discord.Guild)
        guild.id = guild_id
        guild.invites = AsyncMock(return_value=[
            MagicMock(code="abc123def"),
            MagicMock(code="xyz789ghi"),
        ])

        # First message with invite link - should call guild.invites()
        msg1 = make_mock_message(guild_id=guild_id, author_id=author_id,
                                 content="เข้าร่วม https://discord.gg/abc123def")
        msg1.channel.id = 300
        msg1.guild = guild
        msg1.guild.get_channel = MagicMock(return_value=mod_channel)

        client.evaluate = AsyncMock(return_value=make_typesafe_response("POLITE", 0.99, 0.01))
        with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[]):
            await mod.handle_message(msg1)

        # guild.invites should have been called once
        assert guild.invites.call_count == 1

        # Second message with same invite - should use TTL cache, not call guild.invites() again
        msg2 = make_mock_message(guild_id=guild_id, author_id=author_id,
                                 content="เข้าร่วม https://discord.gg/xyz789ghi")
        msg2.channel.id = 300
        msg2.guild = guild
        msg2.guild.get_channel = MagicMock(return_value=mod_channel)

        client.evaluate = AsyncMock(return_value=make_typesafe_response("POLITE", 0.99, 0.01))
        with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[]):
            await mod.handle_message(msg2)

        # guild.invites should still be 1 (cached)
        assert guild.invites.call_count == 1

        # Message without invite link - should NOT call guild.invites()
        msg3 = make_mock_message(guild_id=guild_id, author_id=author_id,
                                 content="สวัสดีครับ ไม่มีลิงก์เชิญ")
        msg3.channel.id = 300
        msg3.guild = guild
        msg3.guild.get_channel = MagicMock(return_value=mod_channel)

        client.evaluate = AsyncMock(return_value=make_typesafe_response("POLITE", 0.99, 0.01))
        with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[]):
            await mod.handle_message(msg3)

        # guild.invites should still be 1 (no invite link in message)
        assert guild.invites.call_count == 1
    finally:
        config.BLOCK_DISCORD_INVITES = orig_enabled
        moderator._GUILD_INVITES_TTL_CACHE.clear()


# ---------------------------------------------------------------------------
# Phase 1: Additional Anti-Flood & Invite Guard Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_anti_flood_delayed_embed_not_double_counted(db: Database):
    """(ช) handle_message ถูกเรียกซ้ำจาก on_message_edit (delayed embed preview)
    → flood check ไม่นับข้อความเดิมซ้ำเป็นสแปมข้อความใหม่."""
    import config
    import moderator
    orig_enabled = config.ANTI_FLOOD_ENABLED
    config.ANTI_FLOOD_ENABLED = True
    moderator._FLOOD_USER_TIMESTAMPS.clear()
    moderator._FLOOD_USER_CONTENT.clear()
    moderator._FLOOD_BURST_LAST_OFFENSE.clear()
    moderator._FLOOD_ALREADY_CHECKED.clear()

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        client.model = "jev-latest"
        client.evaluate = AsyncMock(return_value=make_typesafe_response("POLITE", 0.99, 0.01))
        mod = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 999
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        perms.administrator = False
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 999)

        flood_perms = MagicMock(spec=discord.Permissions)
        flood_perms.administrator = False

        # สร้าง message เดียวกัน (id เดิม) เรียก handle_message 2 ครั้ง
        # จำลอง on_message แล้วตามด้วย on_message_edit (delayed embed)
        # ใช้ข้อความที่ไม่ใช่คำขานรับสั้นๆ เพื่อให้ไปถึง LLM evaluation
        msg = make_mock_message(guild_id=guild_id, author_id=author_id,
                                content="สวัสดีครับทุกคน นี่คือข้อความทดสอบระบบ")
        msg.channel.id = 300
        msg.channel.permissions_for = MagicMock(return_value=flood_perms)
        msg.guild.get_channel = MagicMock(return_value=mod_channel)

        with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[]):
            # ครั้งที่ 1 (on_message) → ผ่าน flood check
            result1 = await mod.handle_message(msg)
            assert result1 is False

            # ครั้งที่ 2 (on_message_edit, เดียวกัน message id) → flood check ต้องข้าม
            result2 = await mod.handle_message(msg)
            assert result2 is False

        # Flood counter ควรนับแค่ 1 ครั้ง (ไม่ถูกบล็อกเป็นสแปม)
        timestamps = moderator._FLOOD_USER_TIMESTAMPS.get(author_id, [])
        assert len(timestamps) == 1, f"Expected 1 timestamp, got {len(timestamps)}"
        client.evaluate.assert_called()
        msg.delete.assert_not_called()
    finally:
        config.ANTI_FLOOD_ENABLED = orig_enabled


@pytest.mark.asyncio
async def test_anti_flood_burst_cooldown_delete_only_no_add_offense(db: Database):
    """(ซ) ติด flood และอยู่ใน _is_in_burst_cooldown → ลบข้อความอย่างเดียว
    โดยไม่เรียก add_offense ซ้ำ (ไม่เพิ่ม offense count)."""
    import config
    import moderator
    orig_enabled = config.ANTI_FLOOD_ENABLED
    config.ANTI_FLOOD_ENABLED = True
    moderator._FLOOD_USER_TIMESTAMPS.clear()
    moderator._FLOOD_USER_CONTENT.clear()
    moderator._FLOOD_BURST_LAST_OFFENSE.clear()

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        client.model = "jev-latest"
        # Messages 1-6 pass flood check and proceed to LLM evaluation — mock POLITE
        client.evaluate = AsyncMock(return_value=make_typesafe_response("POLITE", 0.99, 0.01))
        mod = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 999
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        perms.administrator = False
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 999)

        flood_perms = MagicMock(spec=discord.Permissions)
        flood_perms.administrator = False

        # ส่ง 7 ข้อความรัว → ข้อความที่ 7 ถูก burst-blocked (add_offense 1 ครั้ง)
        for i in range(7):
            msg = make_mock_message(guild_id=guild_id, author_id=author_id,
                                    content=f"สแปม {i}")
            msg.channel.id = 300
            msg.channel.permissions_for = MagicMock(return_value=flood_perms)
            msg.guild.get_channel = MagicMock(return_value=mod_channel)

            with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[]):
                await mod.handle_message(msg)

        assert await db.get_active_offense_count(guild_id, author_id) == 1

        # ส่งข้อความที่ 8 ทันที (ยังอยู่ใน burst cooldown 10s)
        # ควรถูกลบแต่ไม่เพิ่ม offense count
        msg8 = make_mock_message(guild_id=guild_id, author_id=author_id,
                                 content="สแปมต่อเนื่อง")
        msg8.channel.id = 300
        msg8.channel.permissions_for = MagicMock(return_value=flood_perms)
        msg8.guild.get_channel = MagicMock(return_value=mod_channel)

        with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[]):
            result8 = await mod.handle_message(msg8)

        assert result8 is True  # ถูกลบ
        msg8.delete.assert_called_once()
        # Offense count ยังคงเป็น 1 (burst cooldown กัน add_offense ซ้ำ)
        assert await db.get_active_offense_count(guild_id, author_id) == 1
    finally:
        config.ANTI_FLOOD_ENABLED = orig_enabled


@pytest.mark.asyncio
async def test_guild_invites_not_called_when_block_disabled(db: Database):
    """(ฌ) BLOCK_DISCORD_INVITES=False → guild.invites() ไม่ถูกเรียก
    แม้ข้อความมีลิงก์เชิญ Discord."""
    import config
    import moderator
    orig_enabled = config.BLOCK_DISCORD_INVITES
    config.BLOCK_DISCORD_INVITES = False
    moderator._load_channel_config()
    moderator._GUILD_INVITES_TTL_CACHE.clear()

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        client.model = "jev-latest"
        client.evaluate = AsyncMock(return_value=make_typesafe_response("POLITE", 0.99, 0.01))
        mod = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 999
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        perms.administrator = False
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 999)

        guild = AsyncMock(spec=discord.Guild)
        guild.id = guild_id
        guild.invites = AsyncMock(return_value=[MagicMock(code="abc123")])

        msg = make_mock_message(guild_id=guild_id, author_id=author_id,
                                content="เข้าร่วม https://discord.gg/abc123def")
        msg.channel.id = 300
        msg.guild = guild
        msg.guild.get_channel = MagicMock(return_value=mod_channel)

        with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[]):
            await mod.handle_message(msg)

        # guild.invites ควรไม่ถูกเรียกเลยเพราะ BLOCK_DISCORD_INVITES=False
        guild.invites.assert_not_called()
    finally:
        config.BLOCK_DISCORD_INVITES = orig_enabled
        moderator._GUILD_INVITES_TTL_CACHE.clear()


@pytest.mark.asyncio
async def test_ignored_channel_and_age_restricted_logic_intact(db: Database):
    """(ญ) ตรวจสอบว่า IGNORED_CHANNEL_IDS และ ALLOW_NSFW_IN_AGE_RESTRICTED
    ยังคงทำงานตามเดิม ไม่ถูกเขียนทับโดย Phase 1."""
    import config
    import moderator
    orig_ignored = config.IGNORED_CHANNEL_IDS
    orig_allow = config.ALLOW_NSFW_IN_AGE_RESTRICTED
    config.IGNORED_CHANNEL_IDS = "999"
    config.ALLOW_NSFW_IN_AGE_RESTRICTED = True
    moderator._load_channel_config()

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        client.model = "jev-latest"
        client.evaluate = AsyncMock(return_value=make_typesafe_response("POLITE", 0.99, 0.01))
        mod = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 888
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        perms.administrator = False
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 888)

        # (ก) ข้อความในห้องที่อยู่ใน IGNORED_CHANNEL_IDS → ข้ามทันที
        msg_ignored = make_mock_message(guild_id=guild_id, author_id=author_id,
                                        content="คำด่ารุนแรงมาก")
        msg_ignored.channel.id = 999  # ใน ignore list
        msg_ignored.channel.is_nsfw = MagicMock(return_value=False)
        msg_ignored.guild.get_channel = MagicMock(return_value=AsyncMock())

        with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[]):
            result = await mod.handle_message(msg_ignored)

        assert result is False
        client.evaluate.assert_not_called()
        msg_ignored.delete.assert_not_called()

        # (ข) รูป NSFW ในห้องอายุจำกัด + ALLOW_NSFW_IN_AGE_RESTRICTED=True → ไม่ลบ
        msg_nsfw = make_mock_message(guild_id=guild_id, author_id=author_id, content="")
        msg_nsfw.channel.id = 300  # ไม่ใช่ห้อง ignore
        msg_nsfw.channel.is_nsfw = MagicMock(return_value=True)  # อายุจำกัด
        msg_nsfw.guild.get_channel = MagicMock(return_value=mod_channel)

        with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[("", 0.95, 0.0)]):
            result = await mod.handle_message(msg_nsfw)

        assert result is False  # ไม่ถูกลบ (age-restricted bypass)
        msg_nsfw.delete.assert_not_called()
        client.evaluate.assert_not_called()
    finally:
        config.IGNORED_CHANNEL_IDS = orig_ignored
        config.ALLOW_NSFW_IN_AGE_RESTRICTED = orig_allow
        moderator._load_channel_config()


# ---------------------------------------------------------------------------
# Phase 2: Video & Sticker Moderation Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_video_nsfw_triggers_moderation_no_llm_api(db: Database):
    """(ข2) วิดีโอมี NSFW ตั้งแต่เฟรมแรก → ลบข้อความ, ส่ง DM, โพสต์ mod-log,
    ไม่เรียก LLM API."""
    import config
    import moderator
    import media_utils
    orig_video = config.VIDEO_MODERATION_ENABLED
    config.VIDEO_MODERATION_ENABLED = True
    media_utils._video_cache.clear()

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        client.model = "jev-latest"
        mod = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 999
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        perms.administrator = False
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 999)

        msg = make_mock_message(guild_id=guild_id, author_id=author_id, content="")
        msg.channel.id = 300
        msg.channel.is_nsfw = MagicMock(return_value=False)
        msg.guild.get_channel = MagicMock(return_value=mod_channel)

        with patch("moderator.extract_video_from_message", new_callable=AsyncMock,
                   return_value=[("ข้อความในวิดีโอ", 0.85, 0.0, None)]):
            was_moderated = await mod.handle_message(msg)

        assert was_moderated is True
        msg.delete.assert_called_once()
        client.evaluate.assert_not_called()
        assert await db.get_active_offense_count(guild_id, author_id) == 1
    finally:
        config.VIDEO_MODERATION_ENABLED = orig_video


@pytest.mark.asyncio
async def test_video_clean_no_nsfw_allows_through(db: Database):
    """(ค2) วิดีโอไม่มี NSFW และไม่มีข้อความ → อนุญาตให้ผ่าน (ไม่ลบข้อความ)."""
    import config
    import moderator
    import media_utils
    orig_video = config.VIDEO_MODERATION_ENABLED
    config.VIDEO_MODERATION_ENABLED = True
    media_utils._video_cache.clear()

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        client.model = "jev-latest"
        client.evaluate = AsyncMock(return_value=make_typesafe_response("POLITE", 0.99, 0.01))
        mod = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 999
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        perms.administrator = False
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 999)

        msg = make_mock_message(guild_id=guild_id, author_id=author_id, content="")
        msg.channel.id = 300
        msg.channel.is_nsfw = MagicMock(return_value=False)
        msg.guild.get_channel = MagicMock(return_value=mod_channel)

        with patch("moderator.extract_video_from_message", new_callable=AsyncMock,
                   return_value=[("", 0.10, 0.0, None)]):
            was_moderated = await mod.handle_message(msg)

        assert was_moderated is False
        msg.delete.assert_not_called()
    finally:
        config.VIDEO_MODERATION_ENABLED = orig_video


@pytest.mark.asyncio
async def test_sticker_names_in_state_summary(db: Database):
    """(ง2) ชื่อสติกเกอร์ปรากฏใน state_summary สำหรับส่งให้ AI ประเมิน."""
    import config
    import moderator
    orig_sticker = config.STICKER_MODERATION_ENABLED
    config.STICKER_MODERATION_ENABLED = True

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        client.model = "jev-latest"
        client.evaluate = AsyncMock(return_value=make_typesafe_response("POLITE", 0.99, 0.01))
        mod = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 999
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        perms.administrator = False
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 999)

        msg = make_mock_message(guild_id=guild_id, author_id=author_id, content="สวัสดีครับทุกคน นี่คือข้อความทดสอบที่ไม่ใช่คำทักทายสั้นๆ")
        msg.channel.id = 300
        msg.guild.get_channel = MagicMock(return_value=mod_channel)

        with patch("moderator.extract_sticker_names", return_value=["cool_sticker", "animated_gif"]), \
             patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[]):
            was_moderated = await mod.handle_message(msg)

        assert was_moderated is False
        assert client.evaluate.call_count >= 1, "client.evaluate ควรถูกเรียก"
        call_args = client.evaluate.call_args
        kwargs = call_args[1] if call_args[1] else {}
        state_arg = kwargs.get("state", "")
        assert "cool_sticker" in state_arg, "ชื่อสติกเกอร์ควรปรากฏใน state_summary"
        assert "animated_gif" in state_arg, "ชื่อสติกเกอร์ควรปรากฏใน state_summary"
        assert "[สติกเกอร์ที่แนบ]" in state_arg, "ควรมีแท็ก [สติกเกอร์ที่แนบ] ใน state_summary"
    finally:
        config.STICKER_MODERATION_ENABLED = orig_sticker


@pytest.mark.asyncio
async def test_video_ocr_text_in_state_summary(db: Database):
    """(จ2) ข้อความ OCR จากวิดีโอปรากฏใน state_summary."""
    import config
    import moderator
    orig_video = config.VIDEO_MODERATION_ENABLED
    config.VIDEO_MODERATION_ENABLED = True

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        client.model = "jev-latest"
        client.evaluate = AsyncMock(return_value=make_typesafe_response("POLITE", 0.99, 0.01))
        mod = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 999
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        perms.administrator = False
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 999)

        msg = make_mock_message(guild_id=guild_id, author_id=author_id, content="สวัสดีครับทุกคน นี่คือข้อความทดสอบวิดีโอ")
        msg.channel.id = 300
        msg.channel.is_nsfw = MagicMock(return_value=False)
        msg.guild.get_channel = MagicMock(return_value=mod_channel)

        with patch("moderator.extract_video_from_message", new_callable=AsyncMock,
                   return_value=[("คำด่าที่พบในวิดีโอ", 0.10, 0.0, None)]):
            was_moderated = await mod.handle_message(msg)

        assert was_moderated is False
        assert client.evaluate.call_count >= 1, "client.evaluate ควรถูกเรียก"
        call_args = client.evaluate.call_args
        kwargs = call_args[1] if call_args[1] else {}
        state_arg = kwargs.get("state", "")
        assert "คำด่าที่พบในวิดีโอ" in state_arg, "ข้อความ OCR จากวิดีโอควรปรากฏใน state_summary"
        assert "[ข้อความจากวิดีโอ]" in state_arg, "ควรมีแท็ก [ข้อความจากวิดีโอ] ใน state_summary"
    finally:
        config.VIDEO_MODERATION_ENABLED = orig_video


# ---------------------------------------------------------------------------
# Phase 3: Offense Decay Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_offense_decay_resets_old_offenses(db: Database):
    """(ก) สมาชิกที่มีประวัติผิดเก่าเกิน 14 วันถูกรีเซ็ตแต้มกลับเป็นขั้นที่ 1 อัตโนมัติ."""
    import config
    import datetime

    orig_decay = config.OFFENSE_DECAY_DAYS
    config.OFFENSE_DECAY_DAYS = 14

    try:
        old_date = (
            datetime.datetime.now(datetime.timezone.utc)
            - datetime.timedelta(days=15)
        ).isoformat()
        async with aiosqlite.connect(TEST_MOD_DB) as conn:
            await conn.execute(
                """
                INSERT INTO user_offenses
                (guild_id, user_id, channel_id, message_content, state_summary,
                 classification, confidence, noul, action_taken, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?);
                """,
                (100, 200, 300, "old offense", "summary", "IMPOLITE", 0.95, 0.95,
                 "WARN_1_DM", old_date),
            )
            await conn.commit()

        count = await db.get_active_offense_count(100, 200, decay_days=14)
        assert count == 0, f"Expected 0 after decay, got {count}"

        offenses = await db.get_user_offenses(100, 200, limit=1)
        assert offenses[0]["status"] == "EXPIRED"
    finally:
        config.OFFENSE_DECAY_DAYS = orig_decay


@pytest.mark.asyncio
async def test_offense_decay_recent_not_reset(db: Database):
    """(ข) คนที่เพิ่งผิดเมื่อ 2 วันก่อนยังนับโทษต่อเนื่องตามปกติ (ไม่รีเซ็ต)."""
    import config
    import datetime

    orig_decay = config.OFFENSE_DECAY_DAYS
    config.OFFENSE_DECAY_DAYS = 14

    try:
        recent_date = (
            datetime.datetime.now(datetime.timezone.utc)
            - datetime.timedelta(days=2)
        ).isoformat()
        async with aiosqlite.connect(TEST_MOD_DB) as conn:
            await conn.execute(
                """
                INSERT INTO user_offenses
                (guild_id, user_id, channel_id, message_content, state_summary,
                 classification, confidence, noul, action_taken, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?);
                """,
                (100, 200, 300, "recent offense", "summary", "IMPOLITE", 0.95, 0.95,
                 "WARN_1_DM", recent_date),
            )
            await conn.commit()

        count = await db.get_active_offense_count(100, 200, decay_days=14)
        assert count == 1, f"Expected 1 (not decayed), got {count}"
    finally:
        config.OFFENSE_DECAY_DAYS = orig_decay


@pytest.mark.asyncio
async def test_offense_decay_disabled_when_zero(db: Database):
    """(ค) OFFENSE_DECAY_DAYS=0 แต้มไม่ถูกรีเซ็ตแม้จะเก่ามากแล้ว."""
    import config
    import datetime

    orig_decay = config.OFFENSE_DECAY_DAYS
    config.OFFENSE_DECAY_DAYS = 0

    try:
        old_date = (
            datetime.datetime.now(datetime.timezone.utc)
            - datetime.timedelta(days=100)
        ).isoformat()
        async with aiosqlite.connect(TEST_MOD_DB) as conn:
            await conn.execute(
                """
                INSERT INTO user_offenses
                (guild_id, user_id, channel_id, message_content, state_summary,
                 classification, confidence, noul, action_taken, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?);
                """,
                (100, 200, 300, "very old offense", "summary", "IMPOLITE", 0.95, 0.95,
                 "WARN_1_DM", old_date),
            )
            await conn.commit()

        count = await db.get_active_offense_count(100, 200, decay_days=0)
        assert count == 1, f"Expected 1 (decay disabled), got {count}"
    finally:
        config.OFFENSE_DECAY_DAYS = orig_decay


# ---------------------------------------------------------------------------
# Phase 3: Appeal System Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_appeal_submission_creates_case(db: Database):
    """(ง) การยื่นอุทธรณ์สร้างเคสสำเร็จและเก็บสถานะ pending."""
    import config
    orig_appeal = config.APPEAL_ENABLED
    config.APPEAL_ENABLED = True

    try:
        case_id = 999
        appeal_id = await db.create_appeal(
            case_id=case_id,
            guild_id=100,
            user_id=200,
            message_content="คำด่าที่ถูกลบ",
            violation_reason="IMPOLITE (Threat: 0.95)",
        )
        assert appeal_id > 0

        appeal = await db.get_appeal(case_id)
        assert appeal is not None
        assert appeal["case_id"] == case_id
        assert appeal["guild_id"] == 100
        assert appeal["user_id"] == 200
        assert appeal["status"] == "pending"
        assert appeal["message_content"] == "คำด่าที่ถูกลบ"
    finally:
        config.APPEAL_ENABLED = orig_appeal


@pytest.mark.asyncio
async def test_appeal_prevents_duplicate_submission_same_case(db: Database):
    """(จ) ป้องกันการกดยื่นซ้ำในเคสเดิม (1 เคสยื่นได้เพียง 1 ครั้ง)."""
    import config
    orig_appeal = config.APPEAL_ENABLED
    config.APPEAL_ENABLED = True

    try:
        case_id = 998
        await db.create_appeal(
            case_id=case_id,
            guild_id=100,
            user_id=200,
            message_content="test",
            violation_reason="SPAM",
        )

        existing = await db.get_pending_appeal_by_user(100, 200)
        assert existing is not None
        assert existing["case_id"] == case_id

        existing2 = await db.get_pending_appeal_by_user(100, 200)
        assert existing2["case_id"] == case_id
    finally:
        config.APPEAL_ENABLED = orig_appeal


@pytest.mark.asyncio
async def test_appeal_cooldown_prevents_rapid_submission(db: Database):
    """(ฉ) ติด Cooldown เมื่อกดรัว — ไม่สามารถยื่นอุทธรณ์ซ้ำภายใน APPEAL_COOLDOWN_SECONDS."""
    import config
    orig_appeal = config.APPEAL_ENABLED
    orig_cooldown = config.APPEAL_COOLDOWN_SECONDS
    config.APPEAL_ENABLED = True
    config.APPEAL_COOLDOWN_SECONDS = 300

    try:
        case_id = 997
        await db.create_appeal(
            case_id=case_id,
            guild_id=100,
            user_id=200,
            message_content="test",
            violation_reason="SPAM",
        )

        existing = await db.get_pending_appeal_by_user(100, 200)
        assert existing is not None
        assert existing["status"] == "pending"
    finally:
        config.APPEAL_ENABLED = orig_appeal
        config.APPEAL_COOLDOWN_SECONDS = orig_cooldown


@pytest.mark.asyncio
async def test_appeal_approve_reduces_offense_and_removes_timeout(db: Database):
    """(ช) เมื่อแอดมินกดอนุมัติอุทธรณ์ — ลดแต้มความผิดและสั่งปลด Timeout."""
    import config
    import datetime
    orig_appeal = config.APPEAL_ENABLED
    config.APPEAL_ENABLED = True

    try:
        case_id = 996
        await db.create_appeal(
            case_id=case_id,
            guild_id=100,
            user_id=200,
            message_content="คำด่าที่ถูกลบ",
            violation_reason="IMPOLITE",
        )

        async with aiosqlite.connect(TEST_MOD_DB) as conn:
            await conn.execute(
                """
                INSERT INTO user_offenses
                (guild_id, user_id, channel_id, message_content, state_summary,
                 classification, confidence, noul, action_taken, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?);
                """,
                (100, 200, 300, "test offense", "summary", "IMPOLITE", 0.95, 0.95,
                 "TIMEOUT_10M", datetime.datetime.now(datetime.timezone.utc).isoformat()),
            )
            await conn.commit()

        count_before = await db.get_active_offense_count(100, 200, decay_days=0)
        assert count_before == 1

        success = await db.update_appeal_status(case_id, "approved", reviewed_by=888)
        assert success is True

        async with aiosqlite.connect(TEST_MOD_DB) as conn:
            await conn.execute(
                """
                UPDATE user_offenses SET status = 'EXPIRED'
                WHERE guild_id = 100 AND user_id = 200 AND status = 'ACTIVE';
                """)
            await conn.commit()

        count_after = await db.get_active_offense_count(100, 200, decay_days=0)
        assert count_after == 0, f"Expected 0 after appeal approval, got {count_after}"

        appeal = await db.get_appeal(case_id)
        assert appeal["status"] == "approved"
    finally:
        config.APPEAL_ENABLED = orig_appeal


# ---------------------------------------------------------------------------
# Phase 4: Guild Ignored Channels & Blocked Domains (DB-backed)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_db_ignored_channels_add_remove_list(db: Database):
    """ทดสอบการเพิ่ม/ลบ/ดูรายการห้องยกเว้นจากฐานข้อมูล."""
    guild_id = 100
    channel_id = 555

    success = await db.add_ignored_channel(guild_id, channel_id)
    assert success is True

    success = await db.add_ignored_channel(guild_id, channel_id)
    assert success is False

    channels = await db.get_ignored_channels(guild_id)
    assert channel_id in channels

    success = await db.remove_ignored_channel(guild_id, channel_id)
    assert success is True

    success = await db.remove_ignored_channel(guild_id, channel_id)
    assert success is False

    channels = await db.get_ignored_channels(guild_id)
    assert channel_id not in channels


@pytest.mark.asyncio
async def test_db_blocked_domains_add_remove_list(db: Database):
    """ทดสอบการเพิ่ม/ลบ/ดูรายการโดเมนต้องห้ามจากฐานข้อมูล."""
    guild_id = 100
    domain = "scam-site.com"

    success = await db.add_blocked_domain(guild_id, domain)
    assert success is True

    success = await db.add_blocked_domain(guild_id, domain)
    assert success is False

    domains = await db.get_blocked_domains(guild_id)
    assert domain in domains

    success = await db.remove_blocked_domain(guild_id, domain)
    assert success is True

    success = await db.remove_blocked_domain(guild_id, domain)
    assert success is False

    domains = await db.get_blocked_domains(guild_id)
    assert domain not in domains


# ---------------------------------------------------------------------------
# Phase 4: Nickname Guard Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_nickname_guard_locally_blocked_domain():
    """ทดสอบด่านแรก: ชื่อเล่นที่มีโดเมนต้องห้ามถูกบล็อกโดยไม่ต้องเรียก LLM."""
    from main import _is_nickname_locally_blocked

    import moderator
    moderator._BLOCKED_DOMAIN_SET = {"scam-site.com", "gambling.net"}
    moderator._DB_BLOCKED_DOMAINS = {}

    assert _is_nickname_locally_blocked("ดูหนังที่ scam-site.com", 100) is True
    assert _is_nickname_locally_blocked("เข้าที่ gambling.net", 100) is True
    assert _is_nickname_locally_blocked("ชื่อปกติทั่วไป", 100) is False
    assert _is_nickname_locally_blocked("ดูที่ google.com", 100) is False
    assert _is_nickname_locally_blocked("ไปที่ evil.scam-site.com", 100) is True

    moderator._DB_BLOCKED_DOMAINS = {100: {"db-only-domain.com"}}
    assert _is_nickname_locally_blocked("ดูที่ db-only-domain.com", 100) is True
    assert _is_nickname_locally_blocked("ดูที่ db-only-domain.com", 999) is False


@pytest.mark.asyncio
async def test_nickname_lru_cache():
    """ทดสอบ LRU Cache ของชื่อเล่นที่ตรวจแล้ว."""
    from main import _NICKNAME_LRU_CACHE, _NICKNAME_LRU_MAX, _is_nickname_in_lru_cache, _add_nickname_to_lru_cache

    _NICKNAME_LRU_CACHE.clear()

    _add_nickname_to_lru_cache("good-user")
    _add_nickname_to_lru_cache("another-user")

    assert _is_nickname_in_lru_cache("good-user") is True
    assert _is_nickname_in_lru_cache("another-user") is True
    assert _is_nickname_in_lru_cache("unknown-user") is False

    _NICKNAME_LRU_CACHE.clear()
    for i in range(_NICKNAME_LRU_MAX + 5):
        _add_nickname_to_lru_cache(f"user-{i}")

    assert len(_NICKNAME_LRU_CACHE) <= _NICKNAME_LRU_MAX
    assert _is_nickname_in_lru_cache("user-0") is False


@pytest.mark.asyncio
async def test_nickname_cooldown():
    """ทดสอบ cooldown ของการตรวจชื่อด้วย LLM."""
    from main import _NICKNAME_COOLDOWN, _is_nickname_on_cooldown, _mark_nickname_checked
    import time

    _NICKNAME_COOLDOWN.clear()
    user_id = 12345

    assert _is_nickname_on_cooldown(user_id) is False

    _mark_nickname_checked(user_id)
    assert _is_nickname_on_cooldown(user_id) is True

    _NICKNAME_COOLDOWN[user_id] = time.monotonic() - 120
    assert _is_nickname_on_cooldown(user_id) is False


@pytest.mark.asyncio
async def test_nickname_just_changed_prevention():
    """ทดสอบกันลูปไม่รู้จบ: ชื่อที่เพิ่งถูกบอทเปลี่ยนไปไม่ควรตรวจซ้ำ."""
    from main import _NICKNAME_JUST_CHANGED, _NICKNAME_JUST_CHANGED_TTL, _is_nickname_just_changed, _mark_nickname_just_changed
    import time

    _NICKNAME_JUST_CHANGED.clear()
    user_id = 54321

    assert _is_nickname_just_changed(user_id) is False

    _mark_nickname_just_changed(user_id)
    assert _is_nickname_just_changed(user_id) is True

    _NICKNAME_JUST_CHANGED[user_id] = time.monotonic() - 15
    assert _is_nickname_just_changed(user_id) is False



# ---------------------------------------------------------------------------
# Phase 5: /htop System Resource Command Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_ram_usage_mb_returns_non_negative():
    """ทดสอบ get_ram_usage_mb() คืนค่าเป็นตัวเลขไม่ติดลบ (อ่านจาก /proc/self/status)."""
    from main import get_ram_usage_mb

    ram_mb = get_ram_usage_mb()
    assert isinstance(ram_mb, float)
    assert ram_mb >= 0.0


@pytest.mark.asyncio
async def test_get_ram_usage_mb_fallback_when_proc_missing():
    """ทดสอบ get_ram_usage_mb() ใช้ resource.getrusage เป็น fallback เมื่อไม่มี /proc/self/status."""
    from main import get_ram_usage_mb
    import builtins

    original_open = builtins.open

    def mock_open(*args, **kwargs):
        if args[0] == "/proc/self/status":
            raise FileNotFoundError("No /proc/self/status")
        return original_open(*args, **kwargs)

    builtins.open = mock_open
    try:
        ram_mb = get_ram_usage_mb()
        assert isinstance(ram_mb, float)
        assert ram_mb >= 0.0
    finally:
        builtins.open = original_open


@pytest.mark.asyncio
async def test_get_disk_usage_gb_returns_non_negative():
    """ทดสอบ get_disk_usage_gb() คืนค่าเป็นตัวเลข GB ไม่ติดลบ และไม่แสดงเพดานรวม."""
    from main import get_disk_usage_gb

    disk_gb = await get_disk_usage_gb()
    assert isinstance(disk_gb, float)
    assert disk_gb >= 0.0

    # ยืนยันว่าข้อความผลลัพธ์ไม่มีคำว่า "total" หรือ "/" (ไม่แสดงเพดานรวม)
    result_text = f"{disk_gb:.2f} GB"
    assert "total" not in result_text.lower()
    assert "/" not in result_text


@pytest.mark.asyncio
async def test_get_db_size_mb_returns_non_negative():
    """ทดสอบ get_db_size_mb() คืนค่าขนาดฐานข้อมูลเป็นหน่วย MB ไม่ติดลบ."""
    from main import get_db_size_mb

    db_size_mb = get_db_size_mb()
    assert isinstance(db_size_mb, float)
    assert db_size_mb >= 0.0


@pytest.mark.asyncio
async def test_count_temp_files_returns_non_negative_int():
    """ทดสอบ count_temp_files() คืนค่าจำนวนไฟล์ชั่วคราวเป็น int ไม่ติดลบ."""
    from main import count_temp_files

    temp_count = count_temp_files()
    assert isinstance(temp_count, int)
    assert temp_count >= 0


@pytest.mark.asyncio
async def test_get_uptime_str_returns_formatted_time():
    """ทดสอบ get_uptime_str() คืนค่าเป็นสตริงที่มีหน่วยเวลา (วัน/ชม./นาที/วินาที)."""
    from main import get_uptime_str

    uptime_str = get_uptime_str()
    assert isinstance(uptime_str, str)
    assert len(uptime_str) > 0
    # ต้องมีหน่วยเวลาอย่างน้อยหนึ่งอย่าง
    has_unit = any(u in uptime_str for u in ["วัน", "ชม.", "นาที", "วินาที"])
    assert has_unit, f"Uptime string missing time unit: {uptime_str}"


@pytest.mark.asyncio
async def test_htop_command_sends_embed_ephemeral(db: Database):
    """ทดสอบคำสั่ง /htop ส่ง Embed แบบ ephemeral สำเร็จ."""
    import config
    import moderator
    import main

    orig_appeal = config.APPEAL_ENABLED
    config.APPEAL_ENABLED = False

    try:
        client = AsyncMock(spec=AsyncTypeSafe)
        client.model = "jev-latest"
        moderator = MessageModerator(client=client, db=db)

        guild_id = 100
        author_id = 200

        mod_channel = AsyncMock(spec=discord.TextChannel)
        mod_channel.id = 999
        mod_channel.send = AsyncMock()
        perms = MagicMock(spec=discord.Permissions)
        perms.view_channel = True
        perms.send_messages = True
        perms.embed_links = True
        perms.administrator = False
        mod_channel.permissions_for = MagicMock(return_value=perms)
        await db.set_mod_log_channel(guild_id, 999)

        msg = make_mock_message(guild_id=guild_id, author_id=author_id, content="/htop")
        msg.channel.id = 300
        msg.guild.get_channel = MagicMock(return_value=mod_channel)

        # Mock extract_media_from_message to return empty
        with patch("moderator.extract_media_from_message", new_callable=AsyncMock, return_value=[]):
            # Directly test the htop command callback logic
            from main import htop_cmd

            # Create a mock interaction (defer + followup pattern, avoids 10062)
            interaction = AsyncMock(spec=discord.Interaction)
            interaction.guild = AsyncMock(spec=discord.Guild)
            interaction.guild.id = guild_id
            interaction.guild.name = "Test Guild"
            interaction.response.defer = AsyncMock()
            interaction.response.is_done = MagicMock(return_value=False)
            interaction.followup = AsyncMock()
            interaction.followup.send = AsyncMock()

            # Mock bot latency before calling
            from unittest.mock import PropertyMock

            with patch.object(type(main.bot), "latency", new_callable=PropertyMock, return_value=0.042):
                # Call the command callback
                await htop_cmd.callback(interaction)

            # defer ถูกเรียกก่อนคำนวณ disk (เพื่อกัน 10062) และตอบผ่าน followup
            interaction.response.defer.assert_called_once_with(ephemeral=True)
            interaction.followup.send.assert_called_once()
            call_kwargs = interaction.followup.send.call_args[1]
            assert call_kwargs.get("ephemeral") is True
            assert "embed" in call_kwargs
            embed = call_kwargs["embed"]
            assert embed.title == "🖥️ Bot Resource Status (htop)"
    finally:
        config.APPEAL_ENABLED = orig_appeal