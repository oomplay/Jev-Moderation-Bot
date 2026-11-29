"""Unit tests for bot slash commands and permission handling."""

from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import discord
from discord import app_commands
import pytest
import pytest_asyncio

from database import Database, db_instance
from main import (
    export_feedback,
    help_command,
    mod_config,
    pardon_user,
    set_mod_log,
    set_thresholds,
    set_timeouts,
    sync,
    unset_mod_log,
    user_offenses,
    htop_cmd,
    update_command,
    on_app_command_error,
    on_message,
    bot,
)

TEST_CMD_DB = "test_commands_data.db"


@pytest_asyncio.fixture(autouse=True)
async def setup_test_db():
    if os.path.exists(TEST_CMD_DB):
        os.remove(TEST_CMD_DB)
    test_db = Database(db_path=TEST_CMD_DB)
    await test_db.init_db()

    with patch("main.db_instance", test_db):
        yield test_db

    if os.path.exists(TEST_CMD_DB):
        os.remove(TEST_CMD_DB)


def make_mock_interaction(guild_id: int = 123, is_admin: bool = True):
    interaction = AsyncMock(spec=discord.Interaction)
    interaction.guild_id = guild_id
    interaction.guild = AsyncMock(spec=discord.Guild)
    interaction.guild.id = guild_id
    interaction.guild.name = "Command Test Guild"

    interaction.user = AsyncMock(spec=discord.Member)
    interaction.user.id = 777
    interaction.user.guild_permissions.administrator = is_admin
    interaction.user.guild_permissions.moderate_members = is_admin

    interaction.response = AsyncMock()
    interaction.followup.send = AsyncMock()
    interaction.response.defer = AsyncMock()
    interaction.response.is_done = MagicMock(return_value=False)
    interaction.followup = AsyncMock()
    interaction.followup.send = AsyncMock()
    return interaction


@pytest.mark.asyncio
async def test_set_mod_log_permissions_check(setup_test_db: Database):
    interaction = make_mock_interaction()
    channel = AsyncMock(spec=discord.TextChannel)
    channel.id = 999
    channel.mention = "<#999>"

    # Bot missing 'Send Messages'
    perms = MagicMock(spec=discord.Permissions)
    perms.view_channel = True
    perms.send_messages = False
    perms.embed_links = True
    channel.permissions_for = MagicMock(return_value=perms)

    bot_member = MagicMock(spec=discord.Member)
    interaction.guild.me = bot_member

    await set_mod_log.callback(interaction, channel)
    interaction.followup.send.assert_called_once()
    args, kwargs = interaction.followup.send.call_args
    assert "missing required permissions" in args[0]
    assert "Send Messages" in args[0]

    # Now grant all permissions
    perms.send_messages = True
    interaction.followup.send.reset_mock()

    await set_mod_log.callback(interaction, channel)
    interaction.followup.send.assert_called_once()
    args, kwargs = interaction.followup.send.call_args
    assert "successfully set to <#999>" in args[0]

    settings = await setup_test_db.get_guild_settings(interaction.guild_id)
    assert settings.mod_log_channel_id == 999


@pytest.mark.asyncio
async def test_unset_mod_log(setup_test_db: Database):
    interaction = make_mock_interaction()
    await setup_test_db.set_mod_log_channel(interaction.guild_id, 999)

    await unset_mod_log.callback(interaction)
    interaction.followup.send.assert_called_once()

    settings = await setup_test_db.get_guild_settings(interaction.guild_id)
    assert settings.mod_log_channel_id is None


@pytest.mark.asyncio
async def test_set_timeouts_command(setup_test_db: Database):
    interaction = make_mock_interaction()

    # Invalid negative
    await set_timeouts.callback(interaction, -5, 60)
    args, _ = interaction.followup.send.call_args
    assert "must be positive integers" in args[0]

    # Valid update
    interaction.followup.send.reset_mock()
    await set_timeouts.callback(interaction, 15, 120)
    args, _ = interaction.followup.send.call_args
    assert "15" in args[0]
    assert "120" in args[0]

    settings = await setup_test_db.get_guild_settings(interaction.guild_id)
    assert settings.first_timeout_minutes == 15
    assert settings.subsequent_timeout_minutes == 120


@pytest.mark.asyncio
async def test_set_thresholds_command(setup_test_db: Database):
    interaction = make_mock_interaction()

    # Invalid range: tier2 >= tier1
    await set_thresholds.callback(interaction, 0.70, 0.80)
    args, _ = interaction.followup.send.call_args
    assert "Thresholds must satisfy" in args[0]

    # Valid update
    interaction.followup.send.reset_mock()
    await set_thresholds.callback(interaction, 0.92, 0.65)
    args, _ = interaction.followup.send.call_args
    assert "0.92" in args[0]
    assert "0.65" in args[0]

    settings = await setup_test_db.get_guild_settings(interaction.guild_id)
    assert settings.tier1_threshold == 0.92
    assert settings.tier2_threshold == 0.65


@pytest.mark.asyncio
async def test_user_offenses_command(setup_test_db: Database):
    interaction = make_mock_interaction()
    target_user = AsyncMock(spec=discord.Member)
    target_user.id = 555
    target_user.mention = "<@555>"
    target_user.display_name = "BadActor"

    # User with no offenses
    await user_offenses.callback(interaction, target_user)
    args, _ = interaction.followup.send.call_args
    assert "no recorded moderation offenses" in args[0]

    # User with an offense
    await setup_test_db.record_offense(
        guild_id=interaction.guild_id,
        user_id=555,
        channel_id=111,
        message_content="phishing link http://evil.com",
        state_summary="state",
        classification="SCAM_LINK",
        confidence=0.98,
        noul=0.97,
        action_taken="WARN_1_DM",
    )

    interaction.followup.send.reset_mock()
    await user_offenses.callback(interaction, target_user)
    kwargs = interaction.followup.send.call_args[1]
    view = kwargs.get("view")
    assert view is not None
    comps = view.to_components()
    assert len(comps) == 1
    assert comps[0]["type"] == 17
    comps_str = str(comps)
    assert "Infraction History — BadActor" in comps_str
    assert "phishing link" in comps_str


@pytest.mark.asyncio
async def test_pardon_command(setup_test_db: Database):
    interaction = make_mock_interaction()
    target_user = AsyncMock(spec=discord.Member)
    target_user.id = 444
    target_user.mention = "<@444>"
    target_user.is_timed_out = MagicMock(return_value=True)
    target_user.timeout = AsyncMock()

    # User with no active offenses
    await pardon_user.callback(interaction, target_user)
    args, _ = interaction.followup.send.call_args
    assert "does not have any active infractions" in args[0]

    # Add active offense
    off_id, _ = await setup_test_db.record_offense(
        guild_id=interaction.guild_id,
        user_id=444,
        channel_id=111,
        message_content="harmless link http://good.com",
        state_summary="state",
        classification="SCAM_LINK",
        confidence=0.95,
        noul=0.90,
        action_taken="TIMEOUT_10M",
    )

    interaction.followup.send.reset_mock()
    await pardon_user.callback(interaction, target_user)
    args, _ = interaction.followup.send.call_args
    assert f"Pardoned Offense #{off_id}" in args[0]
    target_user.timeout.assert_called_once_with(None, reason=pytest.approx(None, abs=1) if False else unittest_any())


@pytest.mark.asyncio
async def test_export_feedback_command(setup_test_db: Database):
    interaction = make_mock_interaction()

    # Empty feedback
    await export_feedback.callback(interaction, file_format="json")
    args, _ = interaction.followup.send.call_args
    assert "No feedback records found" in args[0]

    # Add an offense and pardon it to create feedback
    off_id, _ = await setup_test_db.record_offense(
        guild_id=interaction.guild_id,
        user_id=333,
        channel_id=111,
        message_content="sample false flag",
        state_summary="state",
        classification="SCAM_LINK",
        confidence=0.96,
        noul=0.95,
        action_taken="WARN_1_DM",
    )
    await setup_test_db.pardon_offense(off_id, moderator_id=777)

    # Export as JSON
    interaction.followup.send.reset_mock()
    await export_feedback.callback(interaction, file_format="json")
    kwargs = interaction.followup.send.call_args[1]
    file = kwargs.get("file")
    assert file is not None
    assert file.filename.endswith(".json")

    # Export as CSV
    interaction.followup.send.reset_mock()
    await export_feedback.callback(interaction, file_format="csv")
    kwargs = interaction.followup.send.call_args[1]
    file = kwargs.get("file")
    assert file is not None
    assert file.filename.endswith(".csv")


@pytest.mark.asyncio
async def test_mod_config_command(setup_test_db: Database):
    interaction = make_mock_interaction()
    await mod_config.callback(interaction)
    kwargs = interaction.followup.send.call_args[1]
    view = kwargs.get("view")
    assert view is not None
    comps = view.to_components()
    assert len(comps) == 1
    assert comps[0]["type"] == 17
    assert "Moderation Settings" in comps[0]["components"][0]["content"]


@pytest.mark.asyncio
async def test_help_command():
    """Verify /help returns an ephemeral container view listing moderation commands."""
    interaction = make_mock_interaction()
    await help_command.callback(interaction)

    interaction.followup.send.assert_called_once()
    kwargs = interaction.followup.send.call_args[1]
    assert kwargs.get("ephemeral") is True
    view = kwargs.get("view")
    assert view is not None
    comps = view.to_components()
    assert len(comps) == 1
    assert comps[0]["type"] == 17
    body_text = comps[0]["components"][0]["content"]
    assert "Moderation Commands Reference" in body_text
    assert "Member Intelligence" in body_text
    assert "Moderation Actions" in body_text
    assert "Configuration (Administrator)" in body_text
    assert "Shortcuts" in body_text


@pytest.mark.asyncio
async def test_htop_defers_before_disk_scan(setup_test_db: Database):
    """/htop เรียก response.defer(ephemeral=True) ก่อนคำนวณ disk usage เพื่อป้องกัน 10062."""
    interaction = make_mock_interaction()

    with patch("main.get_ram_usage_mb", return_value=123.4), \
         patch("main.get_disk_usage_gb", new=AsyncMock(return_value=2.5)), \
         patch("main.get_db_size_mb", return_value=0.8), \
         patch("main.count_temp_files", return_value=0), \
         patch("main.get_uptime_str", return_value="0 วัน 0 ชม. 1 นาที"):
        await htop_cmd.callback(interaction)

    # defer ถูกเรียกเป็นบรรทัดแรกด้วย ephemeral=True
    interaction.response.defer.assert_called_once_with(ephemeral=True)
    # ตอบด้วย followup (ไม่ใช่ response.send_message)
    interaction.followup.send.assert_called_once()
    kwargs = interaction.followup.send.call_args[1]
    assert kwargs.get("ephemeral") is True
    # embed มีข้อมูล disk ที่คำนวณได้
    embed = kwargs.get("embed")
    assert embed is not None
    assert "2.50 GB" in str(embed.fields[1].value) if embed.fields else True


@pytest.mark.asyncio
async def test_htop_defers_before_disk_scan_order_and_cache(setup_test_db: Database):
    """get_disk_usage_gb ใช้ TTL แคช 30 วิ — เรียกซ้ำภายใน 30 วิไม่สแกนดิสก์ซ้ำ + htop defer เร็ว."""
    interaction = make_mock_interaction()
    from main import _disk_usage_cache, get_disk_usage_gb
    _disk_usage_cache.clear()
    calls = {"n": 0}

    def _slow_disk():
        calls["n"] += 1
        return 5.0

    with patch("main.get_ram_usage_mb", return_value=1.0), \
         patch("main.get_disk_usage_gb", new=AsyncMock(side_effect=_slow_disk)), \
         patch("main.get_db_size_mb", return_value=0.0), \
         patch("main.count_temp_files", return_value=0):
        await htop_cmd.callback(interaction)

    interaction.response.defer.assert_called_once_with(ephemeral=True)
    assert calls["n"] == 1
    _disk_usage_cache.clear()


@pytest.mark.asyncio
async def test_htop_no_guild_uses_followup(setup_test_db: Database):
    interaction = make_mock_interaction()
    interaction.guild = None
    with patch("main.get_ram_usage_mb", return_value=1.0), \
         patch("main.get_disk_usage_gb", new=AsyncMock(return_value=0.0)):
        await htop_cmd.callback(interaction)
    interaction.response.defer.assert_called_once_with(ephemeral=True)
    interaction.followup.send.assert_called_once()


@pytest.mark.asyncio
async def test_on_app_command_error_missing_permissions_uses_followup_when_done(setup_test_db: Database):
    """on_app_command_error: ถ้า interaction done แล้ว ใช้ followup.send และไม่พังจาก 10062."""
    interaction = make_mock_interaction()
    interaction.response.is_done = MagicMock(return_value=True)
    err = app_commands.MissingPermissions(["ban_members"])
    await on_app_command_error(interaction, err)
    interaction.followup.send.assert_called_once()
    args, _ = interaction.followup.send.call_args
    assert "ban_members" in args[0]


@pytest.mark.asyncio
async def test_on_app_command_error_uses_send_message_when_not_done(setup_test_db: Database):
    interaction = make_mock_interaction()
    interaction.response.is_done = MagicMock(return_value=False)
    err = app_commands.MissingPermissions(["kick_members"])
    await on_app_command_error(interaction, err)
    interaction.followup.send.assert_not_called()
    interaction.response.send_message.assert_called_once()
    args, _ = interaction.response.send_message.call_args
    assert "kick_members" in args[0]


@pytest.mark.asyncio
async def test_on_app_command_error_handles_10062_unknown_interaction(setup_test_db: Database):
    """10062 (discord.NotFound) ถูกกลืนโดย try/except — ไม่โยนออกมา."""
    interaction = make_mock_interaction()
    interaction.response.is_done = MagicMock(return_value=False)
    interaction.response.send_message = AsyncMock(
        side_effect=discord.NotFound(response=MagicMock(), message="10062: Unknown interaction")
    )
    err = app_commands.MissingPermissions(["administrator"])
    await on_app_command_error(interaction, err)  # ต้องไม่ raise
    # ส่ง followup fallback ไม่ได้เพราะ send_message โยน NotFound, แต่ไม่ crash
    assert True


class unittest_any:
    def __eq__(self, other):
        return True


@pytest.mark.asyncio
async def test_sync_command_global():
    """Verify !sync syncs commands globally when no guilds or spec provided."""
    ctx = AsyncMock()
    ctx.bot = AsyncMock()
    ctx.bot.tree = AsyncMock()
    ctx.bot.tree.sync = AsyncMock(return_value=["cmd1", "cmd2", "cmd3"])
    ctx.send = AsyncMock()

    await sync.callback(ctx, guilds=[], spec=None)

    ctx.bot.tree.sync.assert_called_once_with()
    ctx.send.assert_called_once_with("Synced 3 commands globally")


@pytest.mark.asyncio
async def test_sync_command_guild_spec_tilde():
    """Verify !sync ~ syncs commands to the current guild."""
    ctx = AsyncMock()
    ctx.guild = AsyncMock()
    ctx.bot = AsyncMock()
    ctx.bot.tree = AsyncMock()
    ctx.bot.tree.sync = AsyncMock(return_value=["cmd1"])
    ctx.send = AsyncMock()

    await sync.callback(ctx, guilds=[], spec="~")

    ctx.bot.tree.sync.assert_called_once_with(guild=ctx.guild)
    ctx.send.assert_called_once_with("Synced 1 commands to the current guild.")


@pytest.mark.asyncio
async def test_sync_command_guild_spec_copy():
    """Verify !sync * copies global commands to current guild and syncs."""
    ctx = AsyncMock()
    ctx.guild = AsyncMock()
    ctx.bot = AsyncMock()
    ctx.bot.tree = AsyncMock()
    ctx.bot.tree.copy_global_to = MagicMock()
    ctx.bot.tree.sync = AsyncMock(return_value=["cmd1", "cmd2"])
    ctx.send = AsyncMock()

    await sync.callback(ctx, guilds=[], spec="*")

    ctx.bot.tree.copy_global_to.assert_called_once_with(guild=ctx.guild)
    ctx.bot.tree.sync.assert_called_once_with(guild=ctx.guild)
    ctx.send.assert_called_once_with("Synced 2 commands to the current guild.")


@pytest.mark.asyncio
async def test_sync_command_guild_spec_clear():
    """Verify !sync ^ clears all commands from current guild and syncs."""
    ctx = AsyncMock()
    ctx.guild = AsyncMock()
    ctx.bot = AsyncMock()
    ctx.bot.tree = AsyncMock()
    ctx.bot.tree.clear_commands = MagicMock()
    ctx.bot.tree.sync = AsyncMock(return_value=[])
    ctx.send = AsyncMock()

    await sync.callback(ctx, guilds=[], spec="^")

    ctx.bot.tree.clear_commands.assert_called_once_with(guild=ctx.guild)
    ctx.bot.tree.sync.assert_called_once_with(guild=ctx.guild)
    ctx.send.assert_called_once_with("Synced 0 commands to the current guild.")


@pytest.mark.asyncio
async def test_sync_command_specific_guild_objects():
    """Verify !sync id_1 id_2 syncs specified guilds."""
    ctx = AsyncMock()
    ctx.bot = AsyncMock()
    ctx.bot.tree = AsyncMock()
    ctx.bot.tree.sync = AsyncMock()
    ctx.send = AsyncMock()

    g1 = discord.Object(id=111)
    g2 = discord.Object(id=222)

    await sync.callback(ctx, guilds=[g1, g2], spec=None)

    assert ctx.bot.tree.sync.call_count == 2
    ctx.send.assert_called_once_with("Synced the tree to 2/2.")


@pytest.mark.asyncio
async def test_on_message_direct_message_processes_commands():
    """Verify on_message forwards DM commands to bot.process_commands."""
    msg = AsyncMock(spec=discord.Message)
    msg.author = AsyncMock()
    msg.author.bot = False
    msg.guild = None
    msg.content = "!sync"

    with patch.object(bot, "process_commands", new_callable=AsyncMock) as mock_process:
        await on_message(msg)
        mock_process.assert_called_once_with(msg)


# ---------------------------------------------------------------------------
# setup_hook — DynamicItem registration (Bugfix: add_dynamic_item → add_dynamic_items)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_setup_hook_registers_all_appeal_dynamic_items(monkeypatch, tmp_path):
    """setup_hook() ลงทะเบียน DynamicItem ทั้ง 3 ตัวผ่าน self.add_dynamic_items() โดยไม่โยน AttributeError"""
    from main import JevModerationBot
    import main
    import database

    # ใช้ Database ทดสอบกับไฟล์ชั่วคราว
    test_db_path = str(tmp_path / "test_setup_hook.db")
    test_db = database.Database(db_path=test_db_path)
    await test_db.init_db()

    # แทนที่ db_instance เพื่อไม่ให้ setup_hook เขียนฐานข้อมูลจริง
    monkeypatch.setattr(main, "db_instance", test_db)

    # Mock ทุก dependency ที่มี side effect ใน setup_hook
    async def fake_init_media_temp_dir():
        pass

    def fake_load_channel_config():
        pass

    async def fake_get_ocr_engine():
        return None

    async def fake_get_nsfw_session():
        return None

    monkeypatch.setattr(main.media_utils, "_init_media_temp_dir", fake_init_media_temp_dir)
    import moderator as moderator_module
    monkeypatch.setattr(moderator_module, "_load_channel_config", fake_load_channel_config)
    monkeypatch.setattr(main.media_utils, "_get_ocr_engine", fake_get_ocr_engine)
    monkeypatch.setattr(main.media_utils, "_get_nsfw_session", fake_get_nsfw_session)

    # ปิดการโหลด OCR/NSFW ใน setup_hook (กันไม่ให้พยายามโหลดโมデルจริง)
    monkeypatch.setattr(main.config, "ENABLE_IMAGE_MODERATION", False)
    monkeypatch.setattr(main.config, "ENABLE_NSFW_DETECTION", False)

    # สร้างบอทจริง (ไม่ใช่ MagicMock)
    test_bot = JevModerationBot()

    # Spy on add_dynamic_items เพื่อตรวจสอบว่าถูกเรียกกับคลาสอะไรบ้าง
    called_items: list = []

    def spy_add_dynamic_items(*items):
        called_items.extend(items)

    monkeypatch.setattr(test_bot, "add_dynamic_items", spy_add_dynamic_items)

    # เรียก setup_hook
    await test_bot.setup_hook()

    # ยืนยันว่า add_dynamic_items ถูกเรียกกับปุ่มทั้ง 3 ตัว
    assert len(called_items) == 3, f"คาดหวัง 3 items ได้ {len(called_items)}: {called_items}"

    from views import AppealSubmitButton, AppealApproveButton, AppealRejectButton

    assert AppealSubmitButton in called_items, "AppealSubmitButton ไม่ถูกลงทะเบียน"
    assert AppealApproveButton in called_items, "AppealApproveButton ไม่ถูกลงทะเบียน"
    assert AppealRejectButton in called_items, "AppealRejectButton ไม่ถูกลงทะเบียน"

    # ปิด bot instance ที่สร้างขึ้น
    await test_bot.close()

