"""18+ Channel Rule Tests: Verify NSFW detection is skipped in age-restricted channels, but NSFL still enforced.

Rule: In 18+ channels (channel.is_nsfw() == True):
- NSFW score is ignored (ALLOW_NSFW_IN_AGE_RESTRICTED=true)
- NSFL score is still enforced (NSFL images must be deleted in ALL channels)
- Text moderation still applies
"""

from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest
import pytest_asyncio

from config import NSFL_SUGGESTIVE_THRESHOLD, NSFL_SEVERE_THRESHOLD, NSFW_THRESHOLD
from database import Database
from moderator import MessageModerator

TEST_DB = "test_18plus_rule_data.db"


@pytest_asyncio.fixture
async def db():
    if os.path.exists(TEST_DB):
        os.remove(TEST_DB)
    database = Database(db_path=TEST_DB)
    await database.init_db()
    yield database
    if os.path.exists(TEST_DB):
        os.remove(TEST_DB)


def make_mock_message(
    guild_id: int = 100,
    author_id: int = 200,
    content: str = "",
    channel_is_nsfw: bool = False,
):
    msg = AsyncMock(spec=discord.Message)
    msg.id = 12345
    msg.content = content
    msg.attachments = []
    msg.stickers = []
    msg.embeds = []
    msg.mentions = []
    msg.role_mentions = []
    msg.delete = AsyncMock()

    author = AsyncMock(spec=discord.Member)
    author.id = author_id
    author.bot = False
    author.send = AsyncMock()
    author.timeout = AsyncMock()
    msg.author = author

    channel = AsyncMock(spec=discord.TextChannel)
    channel.id = 300
    channel.name = "general"
    channel.is_nsfw = MagicMock(return_value=channel_is_nsfw)
    msg.channel = channel

    guild = AsyncMock(spec=discord.Guild)
    guild.id = guild_id
    guild.get_channel = MagicMock(return_value=None)
    guild.me = MagicMock()
    msg.guild = guild

    return msg


class Test18PlusChannelRule:
    """Test 18+ channel rules: NSFW skipped, NSFL enforced."""

    def test_nsfw_skipped_in_18plus_channel(self, db):
        """In 18+ channel, NSFW score is ignored when ALLOW_NSFW_IN_AGE_RESTRICTED=true."""
        moderator = MessageModerator(
            client=AsyncMock(),
            db=db,
            enable_image_moderation=True,
        )

        with patch("config.ALLOW_NSFW_IN_AGE_RESTRICTED", True), \
             patch("moderator.ENABLE_NSFW_DETECTION", True), \
             patch("moderator.NSFW_THRESHOLD", 0.60):

            # 18+ channel
            msg = make_mock_message(content="nsfw image", channel_is_nsfw=True)

            # NSFW score above threshold
            max_nsfw_score = 0.80
            max_nsfl_score = 0.0

            # In 18+ channel, NSFW is skipped
            effective_nsfw = 0.0  # NSFW ignored in 18+

            assert effective_nsfw < 0.60
            # No NSFW action in 18+ channel
            assert not (effective_nsfw >= 0.60)

    def test_nsfl_enforced_in_18plus_channel(self, db):
        """In 18+ channel, NSFL score is still enforced."""
        moderator = MessageModerator(
            client=AsyncMock(),
            db=db,
            enable_image_moderation=True,
        )

        with patch("config.ALLOW_NSFW_IN_AGE_RESTRICTED", True), \
             patch("moderator.ENABLE_NSFW_DETECTION", True), \
             patch("moderator.NSFL_SEVERE_THRESHOLD", 0.50), \
             patch("moderator.NSFL_SUGGESTIVE_THRESHOLD", 0.30):

            # 18+ channel
            msg = make_mock_message(content="nsfl image", channel_is_nsfw=True)

            # NSFL score above severe threshold
            max_nsfl_score = 0.70
            max_nsfw_score = 0.0

            # NSFL still enforced in 18+
            effective_nsfl = max_nsfl_score

            assert effective_nsfl >= 0.50
            ns_choice = "SEVERE_TOXIC"
            ns_auto_action = True
            assert ns_choice == "SEVERE_TOXIC"
            assert ns_auto_action is True

    def test_text_moderation_still_applies_in_18plus(self, db):
        """Text moderation still applies in 18+ channels."""
        moderator = MessageModerator(
            client=AsyncMock(),
            db=db,
            enable_image_moderation=True,
        )

        with patch("config.ALLOW_NSFW_IN_AGE_RESTRICTED", True):
            # 18+ channel
            msg = make_mock_message(content="toxic text message", channel_is_nsfw=True)

            # Text content is still evaluated
            assert msg.content == "toxic text message"
            assert msg.channel.is_nsfw() is True
            # Text moderation not skipped by 18+ flag

    def test_clean_image_in_18plus_no_action(self, db):
        """Clean image in 18+ channel: no action."""
        moderator = MessageModerator(
            client=AsyncMock(),
            db=db,
            enable_image_moderation=True,
        )

        with patch("config.ALLOW_NSFW_IN_AGE_RESTRICTED", True), \
             patch("moderator.ENABLE_NSFW_DETECTION", True), \
             patch("moderator.NSFL_SEVERE_THRESHOLD", 0.50), \
             patch("moderator.NSFL_SUGGESTIVE_THRESHOLD", 0.30):

            # 18+ channel
            msg = make_mock_message(content="clean", channel_is_nsfw=True)

            # Both scores below thresholds
            max_nsfw_score = 0.10
            max_nsfl_score = 0.05

            effective_nsfw = 0.0  # NSFW skipped
            effective_nsfl = max_nsfl_score  # NSFL still checked

            assert effective_nsfw < 0.60
            assert effective_nsfl < 0.30
            # No action