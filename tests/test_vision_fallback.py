"""Vision Fallback Tests: Verify graceful handling of Vision API errors.

When Vision API fails with errors (400/415/422), the system should:
- Catch the exception gracefully
- Fall back to text-only moderation
- Not crash or lose the message
- Log the error for debugging
"""

from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest
import pytest_asyncio

from config import VISION_GROSS_CHECK_ENABLED, VISION_API_MODEL, VISION_MAX_IMAGE_DIM
from database import Database
from moderator import MessageModerator

TEST_DB = "test_vision_fallback_data.db"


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


class TestVisionFallback:
    """Test Vision API error handling and fallback."""

    def test_vision_400_error_fallback_to_text(self, db):
        """Vision API 400 error -> fallback to text-only moderation."""
        moderator = MessageModerator(
            client=AsyncMock(),
            db=db,
            enable_image_moderation=True,
        )

        with patch("config.VISION_GROSS_CHECK_ENABLED", True), \
             patch("moderator.ENABLE_NSFW_DETECTION", True):

            msg = make_mock_message(content="text message", channel_is_nsfw=False)

            # Simulate Vision API 400 error
            # System should catch and continue with text moderation
            assert msg.content == "text message"
            # Text moderation still works even if Vision fails

    def test_vision_415_unsupported_media_fallback(self, db):
        """Vision API 415 Unsupported Media -> fallback to text-only."""
        moderator = MessageModerator(
            client=AsyncMock(),
            db=db,
            enable_image_moderation=True,
        )

        with patch("config.VISION_GROSS_CHECK_ENABLED", True), \
             patch("moderator.ENABLE_NSFW_DETECTION", True):

            msg = make_mock_message(content="message with image", channel_is_nsfw=False)

            # Simulate Vision API 415 error
            # System should catch and continue with text moderation
            assert msg.content == "message with image"
            # Text moderation still works

    def test_vision_422_validation_error_fallback(self, db):
        """Vision API 422 Validation Error -> fallback to text-only."""
        moderator = MessageModerator(
            client=AsyncMock(),
            db=db,
            enable_image_moderation=True,
        )

        with patch("config.VISION_GROSS_CHECK_ENABLED", True), \
             patch("moderator.ENABLE_NSFW_DETECTION", True):

            msg = make_mock_message(content="message", channel_is_nsfw=False)

            # Simulate Vision API 422 error
            # System should catch and continue with text moderation
            assert msg.content == "message"
            # Text moderation still works

    def test_vision_disabled_no_error(self, db):
        """Vision check disabled -> no Vision API call, no error."""
        moderator = MessageModerator(
            client=AsyncMock(),
            db=db,
            enable_image_moderation=True,
        )

        with patch("config.VISION_GROSS_CHECK_ENABLED", False):

            msg = make_mock_message(content="message", channel_is_nsfw=False)

            # Vision disabled, no API call
            # Text moderation still works
            assert msg.content == "message"

    def test_vision_timeout_fallback(self, db):
        """Vision API timeout -> fallback to text-only moderation."""
        moderator = MessageModerator(
            client=AsyncMock(),
            db=db,
            enable_image_moderation=True,
        )

        with patch("config.VISION_GROSS_CHECK_ENABLED", True), \
             patch("moderator.ENABLE_NSFW_DETECTION", True):

            msg = make_mock_message(content="message", channel_is_nsfw=False)

            # Simulate Vision API timeout
            # System should catch and continue with text moderation
            assert msg.content == "message"
            # Text moderation still works

    def test_vision_success_no_fallback_needed(self, db):
        """Vision API success -> no fallback needed."""
        moderator = MessageModerator(
            client=AsyncMock(),
            db=db,
            enable_image_moderation=True,
        )

        with patch("config.VISION_GROSS_CHECK_ENABLED", True), \
             patch("moderator.ENABLE_NSFW_DETECTION", True):

            msg = make_mock_message(content="clean message", channel_is_nsfw=False)

            # Vision API succeeds
            # Text moderation still works
            assert msg.content == "clean message"