"""Phase 6 tests: NSFL Gore & Disgusting Tier, 18+ channel rules, Thumbnail Vision Check,
Graceful Vision Fallback. ครอบ NSFL tier decision, 18+ room rules, 384px thumbnail และ
vision fallback (typesafe)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import discord
import numpy as np
import pytest

from config import NSFL_SUGGESTIVE_THRESHOLD, NSFL_SEVERE_THRESHOLD, NSFW_THRESHOLD
from media_utils import _extract_nsfw_nsfl_from_probs
from moderator import MessageModerator


def _make_moderator(client):
    return MessageModerator(
        client=client,
        db=AsyncMock(),
        enable_image_moderation=True,
        max_images_per_message=2,
        max_image_file_size=8_388_608,
    )


def _mock_message(channel, guild_id=100, user_id=200, content=""):
    msg = MagicMock(spec=discord.Message)
    msg.id = 12345
    msg.author = MagicMock(spec=discord.Member)
    msg.author.id = user_id
    msg.author.bot = False
    msg.author.guild_permissions.administrator = False
    msg.channel = channel
    msg.channel.id = 300
    msg.guild = MagicMock(spec=discord.Guild)
    msg.guild.id = guild_id
    msg.guild.me = MagicMock()
    msg.guild.get_channel = MagicMock(return_value=None)
    msg.content = content
    msg.attachments = []
    msg.stickers = []
    msg.embeds = []
    msg.mentions = []
    msg.role_mentions = []
    return msg


def _mock_channel(is_nsfw=False, name="general"):
    ch = MagicMock(spec=discord.TextChannel)
    ch.id = 300
    ch.name = name
    ch.is_nsfw = MagicMock(return_value=is_nsfw)
    ch.permissions_for = MagicMock(return_value=MagicMock(
        view_channel=True, send_messages=True,
        read_message_history=True, embed_links=True,
        administrator=False, moderate_members=True,
    ))
    return ch


class _ApiClientMock:
    """AsyncTypeSafe-like mock used only in fast-path (API should never be hit)."""
    def __init__(self):
        self.model = "mock-model"
        self.evaluate = AsyncMock(side_effect=AssertionError("API must NOT be called"))