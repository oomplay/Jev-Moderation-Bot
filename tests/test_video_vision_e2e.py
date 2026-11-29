"""End-to-End Integration Tests for Video Vision Check (Phase 7.2 Hardening)."""

import asyncio
import base64
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import config
from media_utils import extract_video_from_message
from moderator import MessageModerator

logger = logging.getLogger(__name__)


@pytest.fixture
def mock_discord_message_with_video():
    message = MagicMock()
    message.id = 123456789
    message.content = ""
    message.author = MagicMock()
    message.author.bot = False
    message.author.id = 999888777
    message.guild = MagicMock()
    message.guild.id = 111222333
    message.channel = MagicMock()
    message.channel.id = 444555666
    message.channel.is_nsfw = lambda: False
    message.channel.parent_id = None
    message.attachments = [
        MagicMock(
            filename="Amon_The_Apocalypse_of_Devilman.mp4",
            size=5_000_000,
            url="https://cdn.discordapp.com/attachments/444555666/video.mp4",
            content_type="video/mp4",
        )
    ]
    message.embeds = []
    message.stickers = []
    return message


@pytest.fixture
def mock_guild_settings():
    settings = MagicMock()
    settings.is_punished = False
    settings.punishment_level = 0
    settings.timeout_minutes = 0
    settings.ignored_users = set()
    settings.ignored_channels = set()
    settings.tier1_threshold = 0.7
    settings.tier2_threshold = 0.4
    return settings


@pytest.fixture
def mock_storyboard_b64():
    fake_jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a\x1f\x1e\x1d\x1a\x1c\x1c $.\' \",#\x1c\x1c(7),01444\x1f\'9=82<.3+2\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00\xff\xc4\x00\x1f\x00\x00\x01\x05\x01\x01\x01\x01\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b\xff\xda\x00\x08\x01\x01\x00\x00?\x00\xfb\xd5\x00\x00\xff\xd9"
    return base64.b64encode(fake_jpeg).decode("ascii")


@pytest.mark.asyncio
async def test_extract_video_from_message_returns_storyboard(
    mock_discord_message_with_video, mock_storyboard_b64
):
    with patch("media_utils.download_video_to_disk") as mock_download:
        with patch("tempfile.NamedTemporaryFile") as mock_temp:
            mock_temp.return_value.__enter__.return_value.name = "/tmp/fake.mp4"
            mock_download.return_value = ("/tmp/fake.mp4", "fake_hash_123")

            with patch("media_utils.asyncio.to_thread") as mock_to_thread:
                storyboard_uri = f"data:image/jpeg;base64,{mock_storyboard_b64}"
                mock_to_thread.return_value = ("", 0.46, 0.05, storyboard_uri)

                results = await extract_video_from_message(
                    mock_discord_message_with_video,
                    timeout=5.0,
                    max_size_mb=12,
                    user_id=999888777,
                )

                assert len(results) == 1
                ocr_text, nsfw, nsfl, returned_storyboard_uri = results[0]
                assert nsfw == 0.46
                assert nsfl == 0.05
                assert returned_storyboard_uri == storyboard_uri


@pytest.mark.asyncio
async def test_handle_message_video_calls_llm_and_deletes(
    mock_discord_message_with_video, mock_guild_settings, mock_storyboard_b64
):
    storyboard_uri = f"data:image/jpeg;base64,{mock_storyboard_b64}"

    # Mock the locally imported names in moderator module
    import moderator
    moderator.ENABLE_IMAGE_MODERATION = True
    moderator.VIDEO_MODERATION_ENABLED = True

    bot = MessageModerator(client=MagicMock())
    bot.enable_image_moderation = True
    bot.max_images_per_message = 2
    bot.max_image_file_size = 8_388_608
    bot.db = MagicMock()
    bot.db.get_guild_settings = AsyncMock(return_value=mock_guild_settings)
    bot.db.get_user_offenses = AsyncMock(return_value=[])
    bot.db.add_offense = AsyncMock()
    bot.db.get_channel_settings = AsyncMock(return_value=MagicMock())
    bot.db.get_active_offense_count = AsyncMock(return_value=0)
    bot.db.record_offense = AsyncMock(return_value=(1, 0))

    with patch("moderator.extract_video_from_message") as mock_extract_video:
        mock_extract_video.return_value = [("", 0.46, 0.05, storyboard_uri)]
        
        with patch("moderator.extract_media_from_message") as mock_extract_media:
            mock_extract_media.return_value = []

            with patch.object(bot, "evaluate_message") as mock_evaluate:
                mock_politeness = MagicMock()
                mock_politeness.choice = "SEVERE_TOXIC"
                mock_politeness.confidence = 0.95
                mock_politeness.probabilities = {}
                
                mock_response = MagicMock()
                mock_response.questions = {
                    "politeness_classification": mock_politeness,
                    "requires_immediate_action": None,
                }
                mock_evaluate.return_value = (mock_response, "state_summary", [], 0.46, 0.05)

                mock_discord_message_with_video.delete = AsyncMock()

                result = await bot.handle_message(mock_discord_message_with_video)

                assert result is True
                mock_evaluate.assert_called_once()

                call_kwargs = mock_evaluate.call_args[1]
                assert "vision_images" in call_kwargs
                vision_images = call_kwargs["vision_images"]
                assert vision_images is not None
                assert len(vision_images) == 1
                assert vision_images[0] == storyboard_uri

                mock_discord_message_with_video.delete.assert_called_once()


@pytest.mark.asyncio
async def test_skip_api_call_not_triggered_with_vision_images(
    mock_discord_message_with_video, mock_guild_settings, mock_storyboard_b64
):
    storyboard_uri = f"data:image/jpeg;base64,{mock_storyboard_b64}"

    import moderator
    moderator.ENABLE_IMAGE_MODERATION = True
    moderator.VIDEO_MODERATION_ENABLED = True

    bot = MessageModerator(client=MagicMock())
    moderator.VISION_GROSS_CHECK_ENABLED = True
    bot.enable_image_moderation = True
    bot.db = MagicMock()
    bot.db.get_guild_settings = AsyncMock(return_value=mock_guild_settings)
    bot.db.get_user_offenses = AsyncMock(return_value=[])
    bot.db.add_offense = AsyncMock()
    bot.db.get_channel_settings = AsyncMock(return_value=MagicMock())
    bot.db.get_active_offense_count = AsyncMock(return_value=0)
    bot.db.record_offense = AsyncMock(return_value=(1, 0))

    with patch("moderator.extract_video_from_message") as mock_extract_video:
        mock_extract_video.return_value = [("", 0.46, 0.05, storyboard_uri)]
        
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
                mock_evaluate.return_value = (mock_response, "", [], 0.46, 0.05)

                mock_discord_message_with_video.delete = AsyncMock()

                result = await bot.handle_message(mock_discord_message_with_video)

                mock_evaluate.assert_called_once()

                call_kwargs = mock_evaluate.call_args[1]
                assert "vision_images" in call_kwargs
                assert call_kwargs["vision_images"] is not None


@pytest.mark.asyncio
async def test_logger_shows_vision_check_before_api_call(
    mock_discord_message_with_video, mock_guild_settings, mock_storyboard_b64, caplog
):
    storyboard_uri = f"data:image/jpeg;base64,{mock_storyboard_b64}"

    import moderator
    moderator.ENABLE_IMAGE_MODERATION = True
    moderator.VIDEO_MODERATION_ENABLED = True

    bot = MessageModerator(client=MagicMock())
    moderator.VISION_GROSS_CHECK_ENABLED = True
    bot.enable_image_moderation = True
    bot.db = MagicMock()
    bot.db.get_guild_settings = AsyncMock(return_value=mock_guild_settings)
    bot.db.get_user_offenses = AsyncMock(return_value=[])
    bot.db.add_offense = AsyncMock()
    bot.db.get_channel_settings = AsyncMock(return_value=MagicMock())
    bot.db.get_active_offense_count = AsyncMock(return_value=0)
    bot.db.record_offense = AsyncMock(return_value=(1, 0))

    with patch("moderator.extract_video_from_message") as mock_extract_video:
        mock_extract_video.return_value = [("", 0.46, 0.05, storyboard_uri)]
        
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
                mock_evaluate.return_value = (mock_response, "", [], 0.46, 0.05)

                with caplog.at_level(logging.INFO):
                    await bot.handle_message(mock_discord_message_with_video)

                assert any(
                    "Sending Vision check to LLM" in record.message
                    for record in caplog.records
                )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
