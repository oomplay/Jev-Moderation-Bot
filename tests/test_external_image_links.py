"""Comprehensive Tests for External Image Link Processing (Phase 7.3)."""

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from media_utils import (
    extract_preview_cover_from_embeds,
    extract_urls_from_message,
    _validate_url_no_ssrf,
    _is_public_ip,
    download_image_bytes,
    DISCORD_CDN_DOMAINS,
)
from moderator import MessageModerator

logger = logging.getLogger(__name__)


@pytest.fixture
def mock_message_with_discord_embed():
    message = MagicMock()
    message.id = 123456789
    message.content = "Check this out!"
    message.author = MagicMock()
    message.author.bot = False
    message.guild = MagicMock()
    message.guild.id = 111222333
    embed = MagicMock()
    embed.image = MagicMock()
    embed.image.proxy_url = "https://images-ext-1.discordapp.net/external/abc123/https/example.com/image.jpg"
    embed.image.url = "https://cdn.discordapp.com/attachments/111222333/image.jpg"
    embed.thumbnail = MagicMock()
    embed.thumbnail.proxy_url = "https://images-ext-2.discordapp.net/external/def456/https/example.com/thumb.jpg"
    embed.thumbnail.url = "https://media.discordapp.net/attachments/111222333/thumb.jpg"
    message.embeds = [embed]
    message.attachments = []
    message.stickers = []
    return message


@pytest.fixture
def mock_message_with_url_no_embed():
    message = MagicMock()
    message.id = 987654321
    message.content = "See this: https://example.com/page"
    message.author = MagicMock()
    message.author.bot = False
    message.guild = MagicMock()
    message.guild.id = 111222333
    embed = MagicMock()
    embed.image = None
    embed.thumbnail = None
    embed.title = "Example Page"
    embed.description = "A test page"
    message.embeds = [embed]
    message.attachments = []
    message.stickers = []
    return message


@pytest.fixture
def mock_storyboard_b64():
    return "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


@pytest.mark.asyncio
async def test_extract_preview_cover_from_discord_embeds(mock_message_with_discord_embed):
    cover_urls = await extract_preview_cover_from_embeds(mock_message_with_discord_embed)
    assert len(cover_urls) > 0
    for url in cover_urls:
        assert any(domain in url for domain in DISCORD_CDN_DOMAINS)
    logger.info("Test 1 PASSED: Discord embed cover extraction works")


@pytest.mark.asyncio
async def test_extract_urls_from_message(mock_message_with_url_no_embed):
    urls = await extract_urls_from_message(mock_message_with_url_no_embed)
    assert len(urls) > 0
    assert "https://example.com/page" in urls
    logger.info("Test 2 PASSED: URL extraction works")


@pytest.mark.asyncio
async def test_ssrf_blocks_private_ips():
    private_urls = [
        "http://127.0.0.1/image.jpg",
        "http://192.168.1.1/image.jpg",
        "http://10.0.0.1/image.jpg",
        "http://169.254.169.254/latest/meta-data/",
        "http://172.16.0.1/image.jpg",
    ]
    for url in private_urls:
        result = await _validate_url_no_ssrf(url)
        assert result is False, f"Should block private IP URL: {url}"
    logger.info("Test 3 PASSED: SSRF blocking works for private IPs")


import ipaddress


def test_is_public_ip():
    private_ips = [
        ipaddress.ip_address("127.0.0.1"),
        ipaddress.ip_address("192.168.1.1"),
        ipaddress.ip_address("10.0.0.1"),
        ipaddress.ip_address("169.254.169.254"),
        ipaddress.ip_address("172.16.0.1"),
    ]
    for ip in private_ips:
        assert _is_public_ip(ip) is False
    public_ips = [
        ipaddress.ip_address("8.8.8.8"),
        ipaddress.ip_address("1.1.1.1"),
    ]
    for ip in public_ips:
        assert _is_public_ip(ip) is True
    logger.info("Test 4 PASSED: IP classification works")


@pytest.mark.asyncio
async def test_skip_api_call_not_triggered_with_video_storyboard(mock_storyboard_b64):
    """Test video with nsfl=0.05 and no text sends storyboard to evaluate_message."""
    storyboard_uri = f"data:image/jpeg;base64,{mock_storyboard_b64}"
    import moderator
    moderator.ENABLE_IMAGE_MODERATION = True
    moderator.VIDEO_MODERATION_ENABLED = True
    moderator.VISION_GROSS_CHECK_ENABLED = True
    bot = MessageModerator(client=MagicMock())
    bot.enable_image_moderation = True
    mock_settings = MagicMock()
    mock_settings.tier2_threshold = 0.5
    mock_settings.tier1_threshold = 0.7
    mock_settings.is_punished = False
    mock_settings.punishment_level = 0
    mock_settings.timeout_minutes = 0
    mock_settings.ignored_users = set()
    bot.db = MagicMock()
    bot.db.get_guild_settings = AsyncMock(return_value=mock_settings)
    bot.db.get_user_offenses = AsyncMock(return_value=[])
    bot.db.add_offense = AsyncMock()
    mock_channel_settings = MagicMock()
    mock_channel_settings.tier1_threshold = 0.7
    mock_channel_settings.tier2_threshold = 0.5
    bot.db.get_channel_settings = AsyncMock(return_value=mock_channel_settings)
    bot.db.get_active_offense_count = AsyncMock(return_value=0)
    bot.db.record_offense = AsyncMock(return_value=(1, 0))
    message = MagicMock()
    message.id = 555666777
    message.content = ""
    message.author = MagicMock()
    message.author.bot = False
    message.guild = MagicMock()
    message.guild.id = 111222333
    message.channel = MagicMock()
    message.channel.is_nsfw = lambda: False
    message.attachments = [
        MagicMock(
            filename="test_video.mp4",
            size=5_000_000,
            url="https://cdn.discordapp.com/attachments/111222333/video.mp4",
            content_type="video/mp4",
        )
    ]
    message.embeds = []
    message.stickers = []
    message.delete = AsyncMock()
    with patch("moderator.extract_video_from_message") as mock_extract_video:
        mock_extract_video.return_value = [("", 0.0, 0.05, storyboard_uri)]
        with patch("moderator.extract_media_from_message") as mock_extract_media:
            mock_extract_media.return_value = []
            with patch.object(bot, "evaluate_message") as mock_evaluate:
                mock_politeness = MagicMock()
                mock_politeness.choice = "POLITE"
                mock_politeness.confidence = 0.8
                mock_politeness.probabilities = {}
                mock_response = MagicMock()
                mock_response.questions = {
                    "politeness_classification": mock_politeness,
                    "requires_immediate_action": None,
                }
                mock_evaluate.return_value = (mock_response, "", [], 0.0, 0.05)
                result = await bot.handle_message(message)
                mock_evaluate.assert_called_once()
                call_kwargs = mock_evaluate.call_args[1]
                assert "vision_images" in call_kwargs
                assert call_kwargs["vision_images"] is not None
                assert len(call_kwargs["vision_images"]) > 0
                assert storyboard_uri in call_kwargs["vision_images"]
                logger.info("Test 5 PASSED: Video storyboard wiring works")


@pytest.mark.asyncio
async def test_download_image_blocks_non_discord_urls():
    non_discord_urls = [
        "https://example.com/image.jpg",
        "https://i.pximg.net/img-original/img123.jpg",
        "http://127.0.0.1/image.jpg",
    ]
    for url in non_discord_urls:
        result = await download_image_bytes(url)
        assert result is None, f"Should block non-Discord URL: {url}"
    logger.info("Test 6 PASSED: Non-Discord URL blocking works")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
