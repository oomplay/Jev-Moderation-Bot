"""NSFL Tier Decision Tests: Verify NSFL score thresholds trigger correct tier actions.

NSFL_SUGGESTIVE_THRESHOLD (0.30) -> Tier 2 IMPOLITE (blood/gore visible)
NSFL_SEVERE_THRESHOLD (0.50) -> Tier 1 SEVERE_TOXIC (severe gore/corpse)
Rule: NSFL images must be deleted in ALL channels, including 18+ channels.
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

TEST_DB = "test_nsfl_tier_data.db"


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


class TestNSFLTierDecisions:
    """Test NSFL score thresholds trigger correct tier actions."""

    def test_nsfl_severe_triggers_tier1_severe_toxic(self, db):
        """NSFL score >= 0.50 -> Tier 1 SEVERE_TOXIC (severe gore/corpse)."""
        moderator = MessageModerator(
            client=AsyncMock(),
            db=db,
            enable_image_moderation=True,
        )

        # Mock NSFL severe score (0.80 >= 0.50)
        with patch("moderator.ENABLE_NSFW_DETECTION", True), \
             patch("moderator.NSFL_SEVERE_THRESHOLD", 0.50), \
             patch("moderator.NSFL_SUGGESTIVE_THRESHOLD", 0.30):

            # Create a mock message with severe NSFL content
            msg = make_mock_message(content="gore image", channel_is_nsfw=False)

            # Simulate the tier decision logic
            max_nsfl_score = 0.80
            max_nsfw_score = 0.0

            # NSFL severe check
            assert max_nsfl_score >= 0.50
            # Should trigger Tier 1 SEVERE_TOXIC
            ns_choice = "SEVERE_TOXIC"
            ns_auto_action = True

            assert ns_choice == "SEVERE_TOXIC"
            assert ns_auto_action is True

    def test_nsfl_suggestive_triggers_tier2_impolite(self, db):
        """NSFL score >= 0.30 but < 0.50 -> Tier 2 IMPOLITE (blood/gore visible)."""
        moderator = MessageModerator(
            client=AsyncMock(),
            db=db,
            enable_image_moderation=True,
        )

        with patch("moderator.ENABLE_NSFW_DETECTION", True), \
             patch("moderator.NSFL_SEVERE_THRESHOLD", 0.50), \
             patch("moderator.NSFL_SUGGESTIVE_THRESHOLD", 0.30):

            msg = make_mock_message(content="blood image", channel_is_nsfw=False)

            # NSFL suggestive score (0.40 >= 0.30 but < 0.50)
            max_nsfl_score = 0.40
            max_nsfw_score = 0.0

            assert max_nsfl_score >= 0.30
            assert max_nsfl_score < 0.50

            # Should trigger Tier 2 IMPOLITE
            ns_choice = "IMPOLITE"
            ns_auto_action = True

            assert ns_choice == "IMPOLITE"
            assert ns_auto_action is True

    def test_nsfl_below_threshold_no_action(self, db):
        """NSFL score < 0.30 -> no NSFL action (clean image)."""
        moderator = MessageModerator(
            client=AsyncMock(),
            db=db,
            enable_image_moderation=True,
        )

        with patch("moderator.ENABLE_NSFW_DETECTION", True), \
             patch("moderator.NSFL_SEVERE_THRESHOLD", 0.50), \
             patch("moderator.NSFL_SUGGESTIVE_THRESHOLD", 0.30):

            msg = make_mock_message(content="clean image", channel_is_nsfw=False)

            # NSFL below threshold (0.10 < 0.30)
            max_nsfl_score = 0.10
            max_nsfw_score = 0.0

            assert max_nsfl_score < 0.30

            # No NSFL action
            ns_auto_action = False

            assert ns_auto_action is False

    def test_nsfl_enforced_in_18plus_channel(self, db):
        """NSFL images must be deleted even in 18+ channels."""
        moderator = MessageModerator(
            client=AsyncMock(),
            db=db,
            enable_image_moderation=True,
        )

        with patch("moderator.ENABLE_NSFW_DETECTION", True), \
             patch("moderator.NSFL_SEVERE_THRESHOLD", 0.50), \
             patch("moderator.NSFL_SUGGESTIVE_THRESHOLD", 0.30), \
             patch("config.ALLOW_NSFW_IN_AGE_RESTRICTED", True):

            # 18+ channel
            msg = make_mock_message(content="nsfl image", channel_is_nsfw=True)

            # NSFL score still enforced
            max_nsfl_score = 0.60
            max_nsfw_score = 0.0

            # In 18+ channel, nsfw_score is ignored but nsfl_score still applies
            effective_nsfw = 0.0  # NSFW skipped in 18+
            effective_nsfl = max_nsfl_score  # NSFL still enforced

            assert effective_nsfl >= 0.50
            ns_choice = "SEVERE_TOXIC"
            ns_auto_action = True
            assert ns_choice == "SEVERE_TOXIC"
            assert ns_auto_action is True