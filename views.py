"""Persistent Discord UI components for the Appeal System.

ใช้ discord.uiDynamicItem (template-based custom_id) เพื่อให้ใช้ RAM = 0 KB
และปุ่มยังกดทำงานได้แม้บอทถูกรีสตาร์ทบน Pterodactyl.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import discord
import aiosqlite

from database import db_instance
import config

logger = logging.getLogger("views")


async def aiosqlite_connect() -> aiosqlite.Connection:
    return await aiosqlite.connect(db_instance.db_path)


# ---------------------------------------------------------------------------
# Appeal Submit Button — ปุ่มยื่นอุทธรณ์ใน DM (สำหรับสมาชิกที่ถูกลงโทษ)
# ---------------------------------------------------------------------------
class AppealSubmitButton(
    discord.ui.DynamicItem[discord.ui.Button], template=r"appeal:submit:(\d+)"
):
    """ปุ่มยื่นอุทธรณ์ใน DM — แนบไปกับข้อความแจ้งเตือนการลงโทษ.

    custom_id รูปแบบ: appeal:submit:<case_id>
    ใช้ DynamicItem เพื่อ RAM = 0 KB และทำงานข้ามการรีสตาร์ท.
    """

    def __init__(self, case_id: int) -> None:
        self.case_id = case_id
        super().__init__(
            discord.ui.Button(
                label="📝 ยื่นอุทธรณ์ (ขอแอดมินตรวจสอบ)",
                style=discord.ButtonStyle.secondary,
                custom_id=f"appeal:submit:{case_id}",
            )
        )

    @classmethod
    async def from_custom_id(
        cls,
        interaction: discord.Interaction,
        item: discord.ui.Button,
        match: re.Match[str],
    ) -> "AppealSubmitButton":
        case_id = int(match.group(1))
        return cls(case_id)

    async def callback(self, interaction: discord.Interaction) -> None:
        """เมื่อสมาชิกกดปุ่มยื่นอุทธรณ์ใน DM — แสดง Modal ให้กรอกเหตุผล."""
        appeal = await db_instance.get_appeal(self.case_id)
        if not appeal:
            await interaction.response.send_message(
                "❌ ไม่พบเคสอุทธรณ์นี้หรือเคสถูกลบแล้ว", ephemeral=True
            )
            return
        if appeal["status"] != "pending":
            await interaction.response.send_message(
                f"❌ เคสนี้มีสถานะเป็น {appeal['status']} แล้ว ไม่สามารถยื่นอุทธรณ์ซ้ำได้",
                ephemeral=True,
            )
            return

        # แสดง Modal ให้กรอกเหตุผลอุทธรณ์
        modal = AppealReasonModal(self.case_id)
        await interaction.response.send_modal(modal)


# ---------------------------------------------------------------------------
# Appeal Reason Modal — モダลสำหรับกรอกเหตุผลอุทธรณ์
# ---------------------------------------------------------------------------
class AppealReasonModal(discord.ui.Modal, title="ยื่นอุทธรณ์โทษ"):
    """モダลให้สมาชิกพิมพ์เหตุผลอุทธรณ์ (ไม่เกิน 300 ตัวอักษร)."""

    def __init__(self, case_id: int) -> None:
        self.case_id = case_id
        super().__init__()

        self.reason = discord.ui.TextInput(
            label="เหตุผลที่คุณควรได้รับการอุทธรณ์",
            placeholder="อธิบายสั้นๆ ว่าทำไมคุณคิดว่าการลงโทษนี้ไม่ถูกต้อง...",
            style=discord.TextStyle.paragraph,
            max_length=300,
            required=True,
        )
        self.add_item(self.reason)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        """บันทึกเหตุผลอุทธรณ์และส่ง Embed ไปยังห้อง mod-log."""
        appeal = await db_instance.get_appeal(self.case_id)
        if not appeal or appeal["status"] != "pending":
            await interaction.response.send_message(
                "❌ เคสอุทธรณ์นี้ไม่สามารถดำเนินการได้แล้ว", ephemeral=True
            )
            return

        # บันทึก appeal_reason (สถานะยังคงเป็น pending รอการพิจารณา)
        await db_instance.update_appeal_status(
            self.case_id, "pending", appeal_reason=self.reason.value
        )

        await interaction.response.send_message(
            "✅ ส่งคำร้องอุทธรณ์เรียบร้อยแล้ว แอดมินจะพิจารณาและแจ้งผลให้คุณทราบทาง DM",
            ephemeral=True,
        )

        # ส่ง Embed คำร้องอุทธรณ์ไปยังห้อง mod-log
        guild = interaction.guild
        if not guild:
            return

        appeal = await db_instance.get_appeal(self.case_id)
        if not appeal:
            return

        settings = await db_instance.get_guild_settings(appeal["guild_id"])
        mod_channel_id = settings.mod_log_channel_id
        if not mod_channel_id:
            return

        mod_channel = guild.get_channel(mod_channel_id)
        if not mod_channel or not isinstance(mod_channel, discord.TextChannel):
            return

        bot_member = guild.me
        perms = mod_channel.permissions_for(bot_member)
        if not (perms.view_channel and perms.send_messages):
            return

        # สร้าง Embed คำร้องอุทธรณ์
        embed = discord.Embed(
            title="📋 คำร้องอุทธรณ์โทษ",
            color=discord.Color.blue(),
            timestamp=discord.utils.utcnow(),
        )
        embed.add_field(name="Case ID", value=f"`{self.case_id}`", inline=True)
        embed.add_field(
            name="ผู้ยื่นอุทธรณ์",
            value=f"<@{appeal['user_id']}> (`{appeal['user_id']})",
            inline=True,
        )
        embed.add_field(name="สถานะ", value="⏳ รอการพิจารณา", inline=True)
        embed.add_field(
            name="เหตุผลการลงโทษ",
            value=appeal["violation_reason"][:500],
            inline=False,
        )
        embed.add_field(
            name="เหตุผลอุทธรณ์",
            value=self.reason.value[:500],
            inline=False,
        )
        # Sanitize appeal text: strip control chars, limit length, escape @mentions
        import re
        raw_content = appeal["message_content"] or ""
        # Remove control characters (except newline/tab)
        clean_content = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', raw_content)
        # Escape @everyone, @here, and fake links
        clean_content = clean_content.replace("@everyone", "@\u200beveryone").replace("@here", "@\u200bhere")
        clean_content = clean_content.replace("http://", "hxxp://").replace("https://", "hxxps://")
        # Limit to 500 chars
        clean_content = clean_content[:500] if clean_content else "(ไม่มีเนื้อหา)"

        embed.add_field(
            name="เนื้อหาข้อความที่ถูกลบ",
            value=clean_content,
            inline=False,
        )
        embed.set_footer(text=f"เซิร์ฟเวอร์: {guild.name} • Appeal System")

        # สร้างปุ่ม Persistent สำหรับแอดมิน (อนุมัติ / ปฏิเสธ)
        approve_button = AppealApproveButton(self.case_id)
        reject_button = AppealRejectButton(self.case_id)

        from container import create_container, create_container_view

        container = create_container(
            body=(
                f"**ผู้ยื่นอุทธรณ์**: <@{appeal['user_id']}>\n"
                f"**Case ID**: `{self.case_id}`\n"
                f"**สถานะ**: ⏳ รอการพิจารณา\n\n"
                f"**เหตุผลการลงโทษ**: {appeal['violation_reason'][:300]}\n\n"
                f"**เหตุผลอุทธรณ์**: {self.reason.value[:300]}"
            ),
            accent_color=discord.Color.blue(),
            footer_text=f"Case #{self.case_id} • Appeal System • รอแอดมินพิจารณา",
        )
        view = create_container_view(container)
        # LayoutView จะไม่ห่อปุ่มให้อัตโนมัติ — ต้องใส่ปุ่มทั้งสองไว้ใน ActionRow เดียว
        # เพื่อไม่ให้ Button (type=2) โผล่ชั้นบนสุดของ Payload (Discord 50035)
        view.add_item(
            discord.ui.ActionRow(approve_button.item, reject_button.item)
        )

        try:
            await mod_channel.send(embed=embed, view=view)
        except Exception as exc:
            logger.warning("Could not send appeal embed to mod-log: %s", exc)


# ---------------------------------------------------------------------------
# Appeal Approve Button — ปุ่มอนุมัติอุทธรณ์ (สำหรับแอดมินใน mod-log)
# ---------------------------------------------------------------------------
class AppealApproveButton(
    discord.ui.DynamicItem[discord.ui.Button], template=r"appeal:approve:(\d+)"
):
    """ปุ่มอนุมัติอุทธรณ์ในห้อง mod-log — สำหรับแอดมินเท่านั้น.

    custom_id รูปแบบ: appeal:approve:<case_id>
    """

    def __init__(self, case_id: int) -> None:
        self.case_id = case_id
        super().__init__(
            discord.ui.Button(
                label="✅ อนุมัติ",
                style=discord.ButtonStyle.success,
                custom_id=f"appeal:approve:{case_id}",
            )
        )

    @classmethod
    async def from_custom_id(
        cls,
        interaction: discord.Interaction,
        item: discord.ui.Button,
        match: re.Match[str],
    ) -> "AppealApproveButton":
        case_id = int(match.group(1))
        return cls(case_id)

    async def callback(self, interaction: discord.Interaction) -> None:
        """เมื่อแอดมินกดอนุมัติอุทธรณ์ — ลดแต้มความผิด, ปลด timeout, อัปเดต Embed."""
        if not interaction.user.guild_permissions.administrator:
            await interaction.response.send_message(
                "❌ เฉพาะผู้ดูแลระบบเท่านั้นที่สามารถอนุมัติอุทธรณ์ได้",
                ephemeral=True,
            )
            return

        appeal = await db_instance.get_appeal(self.case_id)
        if not appeal:
            await interaction.response.send_message(
                "❌ ไม่พบเคสอุทธรณ์นี้", ephemeral=True
            )
            return
        if appeal["status"] != "pending":
            await interaction.response.send_message(
                f"❌ เคสนี้มีสถานะเป็น {appeal['status']} แล้ว", ephemeral=True
            )
            return

        guild = interaction.guild
        if not guild:
            return

        await db_instance.update_appeal_status(
            self.case_id, "approved", reviewed_by=interaction.user.id
        )

        offenses = await db_instance.get_user_offenses(
            appeal["guild_id"], appeal["user_id"], limit=1
        )
        if offenses and offenses[0]["status"] == "ACTIVE":
            async with aiosqlite_connect() as db:
                await db.execute(
                    """
                    UPDATE user_offenses SET status = 'EXPIRED'
                    WHERE id = ? AND status = 'ACTIVE';
                    """,
                    (offenses[0]["id"],),
                )
                await db.commit()

        member = guild.get_member(appeal["user_id"])
        if member and isinstance(member, discord.Member) and member.is_timed_out():
            try:
                await member.timeout(
                    None,
                    reason=f"Appeal approved by {interaction.user} (Case #{self.case_id})",
                )
            except discord.Forbidden:
                logger.warning(
                    "Could not remove timeout for user %s (Case #%s)",
                    appeal["user_id"],
                    self.case_id,
                )
            except Exception as exc:
                logger.warning(
                    "Error removing timeout for user %s: %s",
                    appeal["user_id"],
                    exc,
                )

        if appeal["message_content"]:
            await db_instance.pardon_offense_by_case(
                self.case_id,
                interaction.user.id,
                notes=f"Appeal approved by {interaction.user} (Case #{self.case_id})",
            )

        await interaction.response.send_message(
            f"✅ อนุมัติคำร้องอุทธรณ์ Case #{self.case_id} เรียบร้อยแล้ว", ephemeral=True
        )

        try:
            await member.send(
                f"✅ **คำร้องอุทธรณ์ของคุณได้รับการอนุมัติแล้ว** (Case #{self.case_id})\n"
                f"แต้มความผิดถูกลดลงและถูกพักแชทถูกปลดแล้ว (ถ้ามี)"
            )
        except Exception as exc:
            logger.warning("Error sending appeal approval DM: %s", exc)

        try:
            if interaction.message and interaction.message.embeds:
                old_embed = interaction.message.embeds[0]
                new_embed = old_embed.copy()
                new_embed.color = discord.Color.green()
                new_embed.title = "✅ คำร้องอุทธรณ์โทษ — อนุมัติแล้ว"
                new_embed.add_field(
                    name="ผู้อนุมัติ",
                    value=f"{interaction.user.mention} (`{interaction.user.id}`)",
                    inline=True,
                )
                new_embed.add_field(
                    name="ผลการพิจารณา",
                    value="อนุมัติ — ลดแต้มความผิดและปลด timeout แล้ว",
                    inline=False,
                )
                await interaction.message.edit(embed=new_embed, view=None)
        except Exception as exc:
            logger.warning("Could not update appeal embed in mod-log: %s", exc)


# ---------------------------------------------------------------------------
# Appeal Reject Button — ปุ่มปฏิเสธอุทธรณ์ (สำหรับแอดมินใน mod-log)
# ---------------------------------------------------------------------------
class AppealRejectButton(
    discord.ui.DynamicItem[discord.ui.Button], template=r"appeal:reject:(\d+)"
):
    """ปุ่มปฏิเสธอุทธรณ์ในห้อง mod-log — สำหรับแอดมินเท่านั้น.

    custom_id รูปแบบ: appeal:reject:<case_id>
    """

    def __init__(self, case_id: int) -> None:
        self.case_id = case_id
        super().__init__(
            discord.ui.Button(
                label="❌ ปฏิเสธ",
                style=discord.ButtonStyle.danger,
                custom_id=f"appeal:reject:{case_id}",
            )
        )

    @classmethod
    async def from_custom_id(
        cls,
        interaction: discord.Interaction,
        item: discord.ui.Button,
        match: re.Match[str],
    ) -> "AppealRejectButton":
        case_id = int(match.group(1))
        return cls(case_id)

    async def callback(self, interaction: discord.Interaction) -> None:
        if not interaction.user.guild_permissions.administrator:
            await interaction.response.send_message(
                "❌ เฉพาะผู้ดูแลระบบเท่านั้นที่สามารถปฏิเสธอุทธรณ์ได้",
                ephemeral=True,
            )
            return

        appeal = await db_instance.get_appeal(self.case_id)
        if not appeal:
            await interaction.response.send_message(
                "❌ ไม่พบเคสอุทธรณ์นี้", ephemeral=True
            )
            return
        if appeal["status"] != "pending":
            await interaction.response.send_message(
                f"❌ เคสนี้มีสถานะเป็น {appeal['status']} แล้ว", ephemeral=True
            )
            return

        guild = interaction.guild

        await db_instance.update_appeal_status(
            self.case_id, "rejected", reviewed_by=interaction.user.id
        )

        await interaction.response.send_message(
            f"❌ ปฏิเสธคำร้องอุทธรณ์ Case #{self.case_id} เรียบร้อยแล้ว", ephemeral=True
        )

        member = guild.get_member(appeal["user_id"]) if guild else None
        if member:
            try:
                await member.send(
                    f"❌ **คำร้องอุทธรณ์ของคุณไม่ผ่านการพิจารณา** (Case #{self.case_id})\n"
                    f"โทษเดิมยังคงมีผลตามเดิม"
                )
            except Exception as exc:
                logger.warning("Error sending appeal rejection DM: %s", exc)

        try:
            if interaction.message and interaction.message.embeds:
                old_embed = interaction.message.embeds[0]
                new_embed = old_embed.copy()
                new_embed.color = discord.Color.red()
                new_embed.title = "❌ คำร้องอุทธรณ์โทษ — ปฏิเสธแล้ว"
                new_embed.add_field(
                    name="ผู้ปฏิเสธ",
                    value=f"{interaction.user.mention} (`{interaction.user.id}`)",
                    inline=True,
                )
                new_embed.add_field(
                    name="ผลการพิจารณา",
                    value="ปฏิเสธ — โทษเดิมยังคงมีผล",
                    inline=False,
                )
                await interaction.message.edit(embed=new_embed, view=None)
        except Exception as exc:
            logger.warning("Could not update appeal embed in mod-log: %s", exc)
