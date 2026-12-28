"""Tests for the Nickname Guard fixes found from the real-server #mod-log screenshots.

Covers:
1. `member.edit(nick=...)` raising `discord.Forbidden` (403: role hierarchy / missing perms)
   must NOT produce a lying "ชื่อเล่นถูกรีเซ็ต" mod-log, must NOT record anti-loop state,
   and must alert admins with the real failure reason instead.
2. Nickname Guard alert texts must never contain the literal characters `\\n`
   (the double-backslash escaping bug) — only real newlines.
3. `after.nick is None` but `after.display_name` (from global_name) is rule-breaking
   → the bot must call `after.edit(nick="สมาชิก")` to override it.
"""

import inspect
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

import container as container_mod
import main


class _FakeGuild:
    def __init__(self, guild_id: int = 100, name: str = "Test Guild") -> None:
        self.id = guild_id
        self.name = name


class _FakeMember:
    """Minimal Member stand-in: display_name follows the real fallback order nick → global_name → name."""

    def __init__(
        self,
        user_id: int = 111,
        name: str = "RealName",
        nick=None,
        global_name=None,
        guild: "_FakeGuild | None" = None,
    ) -> None:
        self.id = user_id
        self.name = name
        self.nick = nick
        self.global_name = global_name
        self.guild = guild if guild is not None else _FakeGuild()
        self.bot = False
        self.guild_permissions = SimpleNamespace(administrator=False)
        self.mention = f"<@{user_id}>"
        self.edit = AsyncMock()
        self.send = AsyncMock()

    @property
    def display_name(self) -> str:
        if self.nick:
            return self.nick
        if self.global_name:
            return self.global_name
        return self.name


@pytest.fixture(autouse=True)
def _clear_nickname_guard_state():
    """Isolate Nickname Guard module state between tests (and force-guard enabled)."""
    main._NICKNAME_JUST_CHANGED.clear()
    main._NICKNAME_COOLDOWN.clear()
    main._NICKNAME_LRU_CACHE.clear()
    main._NICKNAME_FAIL_ALERT_COOLDOWN.clear()
    with patch.object(main, "NICKNAME_GUARD_ENABLED", True):
        yield
    main._NICKNAME_JUST_CHANGED.clear()
    main._NICKNAME_COOLDOWN.clear()
    main._NICKNAME_LRU_CACHE.clear()
    main._NICKNAME_FAIL_ALERT_COOLDOWN.clear()


# ---------------------------------------------------------------------------
# 1) discord.Forbidden (403) → ห้ามโกหกว่าเปลี่ยนสำเร็จ ต้องแจ้งความจริงกับแอดมินแทน
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reset_nickname_returns_failure_reason_on_forbidden():
    """member.edit(nick=...) โยน Forbidden → _reset_nickname ต้องคืน (False, สาเหตุ) และไม่บันทึก anti-loop."""
    member = _FakeMember(user_id=9007, global_name="bad-name")
    member.edit = AsyncMock(side_effect=discord.Forbidden(MagicMock(), "403 Forbidden"))

    reset_ok, failure_reason = await main._reset_nickname(member, "test reason")

    assert reset_ok is False
    assert main.NICKNAME_RESET_FAILED_PERMISSION_REASON in failure_reason
    assert "Manage Nicknames" in failure_reason
    # anti-loop state ต้องไม่ถูกบันทึก — ไม่เช่นนั้นบอทจะไม่ตรวจซ้ำชื่อผู้ใช้คนนี้อีกเลย
    assert main._is_nickname_just_changed(member.id) is False


@pytest.mark.asyncio
async def test_forbidden_reset_never_sends_success_mod_log():
    """403 Forbidden → ห้ามส่ง "ชื่อเล่นถูกรีเซ็ต" / ห้ามส่ง DM โกหก ต้องส่ง mod-log แจ้งความจริงแทน."""
    member = _FakeMember(user_id=9001, global_name="scam-site.com")
    member.edit = AsyncMock(side_effect=discord.Forbidden(MagicMock(), "403 Forbidden"))

    with (
        patch.object(main, "_is_nickname_locally_blocked", new=MagicMock(return_value=True)),
        patch.object(main, "_send_nickname_dm", new=AsyncMock()) as dm_mock,
        patch.object(main, "_post_nickname_mod_log", new=AsyncMock()) as success_log,
        patch.object(main, "_post_nickname_mod_log_failure", new=AsyncMock()) as failure_log,
    ):
        await main._process_nickname_guard(member, member.display_name, is_join=True)

    # ห้ามส่งข้อความ "ชื่อเล่นถูกรีเซ็ต" (mod-log ปกติ) และห้ามส่ง DM อ้างว่าเปลี่ยนแล้ว
    success_log.assert_not_awaited()
    dm_mock.assert_not_awaited()
    # ต้องส่ง mod-log แจ้งความจริง พร้อมสาเหตุเรื่องสิทธิ์ Manage Nicknames / ลำดับยศ
    failure_log.assert_awaited_once()
    failure_reason = failure_log.await_args.args[3]
    assert "Manage Nicknames" in failure_reason
    assert "ยศบอท" in failure_reason
    # anti-loop state ต้องไม่ถูกบันทึก
    assert main._is_nickname_just_changed(member.id) is False


@pytest.mark.asyncio
async def test_http_exception_reset_sends_failure_mod_log():
    """discord.HTTPException ก็ต้องเข้าเส้นทางแจ้งความจริงเช่นกัน (ไม่โกหกว่าสำเร็จ)."""
    member = _FakeMember(user_id=9005, global_name="bad-name")
    member.edit = AsyncMock(side_effect=discord.HTTPException(MagicMock(), "503 Service Unavailable"))

    with (
        patch.object(main, "_is_nickname_locally_blocked", new=MagicMock(return_value=True)),
        patch.object(main, "_send_nickname_dm", new=AsyncMock()) as dm_mock,
        patch.object(main, "_post_nickname_mod_log", new=AsyncMock()) as success_log,
        patch.object(main, "_post_nickname_mod_log_failure", new=AsyncMock()) as failure_log,
    ):
        await main._process_nickname_guard(member, member.display_name, is_join=False)

    success_log.assert_not_awaited()
    dm_mock.assert_not_awaited()
    failure_log.assert_awaited_once()
    failure_reason = failure_log.await_args.args[3]
    assert "Discord API" in failure_reason
    assert main._is_nickname_just_changed(member.id) is False


@pytest.mark.asyncio
async def test_failure_mod_log_is_rate_limited_to_one_per_five_minutes():
    """ล้มเหลวติดกันหลายครั้ง → ส่ง mod-log แจ้งเตือนแค่ครั้งเดียวในหน้าต่าง 5 นาทีต่อ user."""
    guild = _FakeGuild()
    member = _FakeMember(user_id=9006, global_name="bad", guild=guild)
    fake_channel = MagicMock()
    fake_channel.send = AsyncMock()

    with (
        patch.object(main, "_get_mod_log_sendable_channel", new=AsyncMock(return_value=fake_channel)),
        patch.object(container_mod, "create_container", wraps=container_mod.create_container) as spy,
    ):
        await main._post_nickname_mod_log_failure(guild, member, "bad", "สาเหตุ")
        await main._post_nickname_mod_log_failure(guild, member, "bad", "สาเหตุ")
        await main._post_nickname_mod_log_failure(guild, member, "bad", "สาเหตุ")

        assert spy.call_count == 1
        fake_channel.send.assert_awaited_once()

        # หมดหน้าต่าง 5 นาที → แจ้งเตือนได้อีกครั้ง
        main._NICKNAME_FAIL_ALERT_COOLDOWN[member.id] = time.monotonic() - 301
        await main._post_nickname_mod_log_failure(guild, member, "bad", "สาเหตุ")

    assert spy.call_count == 2


@pytest.mark.asyncio
async def test_successful_reset_sends_dm_and_success_mod_log():
    """รีเซ็ตสำเร็จจริง → บันทึก anti-loop + ส่ง DM + mod-log ปกติ และไม่แจ้งเตือนล้มเหลว."""
    guild = _FakeGuild()
    member = _FakeMember(user_id=9009, global_name="bad", guild=guild)

    with (
        patch.object(main, "_send_nickname_dm", new=AsyncMock()) as dm_mock,
        patch.object(main, "_post_nickname_mod_log", new=AsyncMock()) as success_log,
        patch.object(main, "_post_nickname_mod_log_failure", new=AsyncMock()) as failure_log,
    ):
        await main._enforce_nickname_reset(guild, member, "bad", "test reason")

    dm_mock.assert_awaited_once()
    success_log.assert_awaited_once()
    failure_log.assert_not_awaited()
    # รีเซ็ตสำเร็จ → บันทึก anti-loop state กันลูปไม่รู้จบ
    assert main._is_nickname_just_changed(member.id) is True


# ---------------------------------------------------------------------------
# 2) ข้อความแจ้งเตือนห้ามมีตัวอักษร \n ดิบปะปน (บั๊ก \\n ซ้อนกัน)
# ---------------------------------------------------------------------------


def test_nickname_alerts_never_contain_literal_backslash_n():
    """ทุกข้อความแจ้งเตือนของ Nickname Guard ต้องใช้ newline จริง ห้ามมี '\\n' ดิบ."""
    member = _FakeMember(user_id=9002, global_name="bad~name")

    dm_text = main._build_nickname_reset_dm_text(member, "bad~name")
    reset_body = main._build_nickname_reset_mod_log_body(member, "bad~name")
    failure_body = main._build_nickname_failure_mod_log_body(
        member, "bad~name", main.NICKNAME_RESET_FAILED_PERMISSION_REASON
    )

    for sent_text in (dm_text, reset_body, failure_body):
        # ตัวอักษร \n ดิบ (backslash + n) ห้ามโผล่ใน Discord อีกต่อไป
        assert "\\n" not in sent_text
        # และต้องมี newline จริงเพื่อขึ้นบรรทัดใหม่
        assert "\n" in sent_text


def test_llm_nickname_prompt_has_no_double_backslash_n_in_source():
    """Regression guard: source ของ _check_nickname_with_llm ห้ามมี '\\\\n' ซ้อนกันอีก."""
    source = inspect.getsource(main._check_nickname_with_llm)
    assert "\\\\n" not in source


def test_flood_guard_alerts_have_no_double_backslash_n_in_source():
    """Regression guard: source ของ Anti-Flood Guard ใน moderator.py ห้ามมี '\\\\n' ซ้อนกันอีก."""
    import moderator

    source = inspect.getsource(moderator.MessageModerator)
    assert "\\\\n" not in source


# ---------------------------------------------------------------------------
# 3) after.nick is None แต่ after.display_name (global_name) ผิดกฎ → ต้องสั่ง edit(nick="สมาชิก")
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_nick_none_with_bad_global_name_resets_server_nickname():
    """nick=None แต่ global_name ผิดกฎ (display_name เปลี่ยน) → บอทต้อง edit(nick="สมาชิก") ทับสำเร็จ."""
    before = _FakeMember(user_id=9003, nick=None, global_name="GoodName")
    after = _FakeMember(user_id=9003, nick=None, global_name="scam-site.com")

    with (
        patch.object(main, "_is_nickname_locally_blocked", new=MagicMock(return_value=True)),
        patch.object(main, "_send_nickname_dm", new=AsyncMock()) as dm_mock,
        patch.object(main, "_post_nickname_mod_log", new=AsyncMock()) as success_log,
    ):
        await main.on_member_update(before, after)

    # บอทต้องสั่ง after.edit(nick="สมาชิก") ทับจริง
    after.edit.assert_awaited_once()
    edit_kwargs = after.edit.await_args.kwargs
    assert edit_kwargs.get("nick") == "สมาชิก"
    assert edit_kwargs.get("nick") == main.NICKNAME_FALLBACK
    # รีเซ็ตสำเร็จ → DM + mod-log ปกติ + บันทึก anti-loop
    dm_mock.assert_awaited_once()
    success_log.assert_awaited_once()
    assert main._is_nickname_just_changed(after.id) is True


@pytest.mark.asyncio
async def test_user_update_bad_global_name_triggers_nickname_guard():
    """ผู้ใช้แก้ global_name เป็นคำผิดกฎ (โดย nick=None) → on_user_update ต้องพาเข้า Nickname Guard."""
    guild = _FakeGuild()
    member = _FakeMember(user_id=9004, nick=None, global_name="gambling.link", guild=guild)
    guild.get_member = MagicMock(return_value=member)

    before_user = _FakeMember(user_id=9004, nick=None, global_name="OldName")
    after_user = _FakeMember(user_id=9004, nick=None, global_name="gambling.link")
    after_user.mutual_guilds = [guild]

    with (
        patch.object(main, "_is_nickname_locally_blocked", new=MagicMock(return_value=True)),
        patch.object(main, "_send_nickname_dm", new=AsyncMock()),
        patch.object(main, "_post_nickname_mod_log", new=AsyncMock()),
    ):
        await main.on_user_update(before_user, after_user)

    member.edit.assert_awaited_once()
    assert member.edit.await_args.kwargs.get("nick") == main.NICKNAME_FALLBACK
    assert main._is_nickname_just_changed(member.id) is True


@pytest.mark.asyncio
async def test_user_update_avatar_only_change_skips_guard():
    """แก้แค่ avatar (ชื่อไม่เปลี่ยน) → ห้ามสั่งเปลี่ยนชื่อ."""
    guild = _FakeGuild()
    member = _FakeMember(user_id=9008, nick=None, global_name="FriendlyName", guild=guild)
    guild.get_member = MagicMock(return_value=member)

    before_user = _FakeMember(user_id=9008, nick=None, global_name="FriendlyName")
    after_user = _FakeMember(user_id=9008, nick=None, global_name="FriendlyName")
    after_user.mutual_guilds = [guild]

    await main.on_user_update(before_user, after_user)

    member.edit.assert_not_awaited()
