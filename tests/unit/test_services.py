"""Unit tests for services."""

import os
from unittest.mock import MagicMock, patch

# Set environment variables before importing
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("GCS_PROJECT_ID", "test-project")
os.environ.setdefault("GCS_BUCKET_NAME", "test-bucket")
os.environ.setdefault("NODE_ENV", "test")
os.environ["DEBUG"] = "false"


class TestTTSService:
    """Tests for TTSService.

    Note: Comprehensive provider tests are in test_tts_providers.py.
    These tests verify basic TTSService functionality.
    """

    def test_init_default(self, tmp_path):
        """Test TTS service initialization with defaults."""
        with patch("video_ai.services.tts_service.get_settings") as mock_settings, \
             patch("video_ai.services.tts.factory.get_settings") as mock_factory_settings, \
             patch("video_ai.services.tts.openai_provider.get_settings") as mock_openai_settings:

            for mock in [mock_settings, mock_factory_settings, mock_openai_settings]:
                mock.return_value.tts_provider = "openai"
                mock.return_value.tts_voice_id = "alloy"
                mock.return_value.tts_model = "tts-1"
                mock.return_value.openai_api_key = "test-key"

            from video_ai.services.tts_service import TTSService

            service = TTSService(output_dir=str(tmp_path))
            assert service.voice_id == "alloy"
            assert service.model == "tts-1"
            assert service.provider_name == "openai"

    def test_init_custom_voice(self, tmp_path):
        """Test TTS service with custom voice."""
        with patch("video_ai.services.tts_service.get_settings") as mock_settings, \
             patch("video_ai.services.tts.factory.get_settings") as mock_factory_settings, \
             patch("video_ai.services.tts.openai_provider.get_settings") as mock_openai_settings:

            for mock in [mock_settings, mock_factory_settings, mock_openai_settings]:
                mock.return_value.tts_provider = "openai"
                mock.return_value.tts_voice_id = "alloy"
                mock.return_value.tts_model = "tts-1"
                mock.return_value.openai_api_key = "test-key"

            from video_ai.services.tts_service import TTSService

            service = TTSService(voice_id="nova", output_dir=str(tmp_path))
            assert service.voice_id == "nova"


class TestCinematographyService:
    """Tests for CinematographyService."""

    def test_init_default(self):
        """Test cinematography service with defaults."""
        with patch("video_ai.services.cinematography.get_settings") as mock_settings:
            mock_settings.return_value.zoom_factor = 1.5

            from video_ai.services.cinematography import CinematographyService

            service = CinematographyService()
            assert service.zoom_factor == 1.5
            assert service.highlight_color == (255, 215, 0)

    def test_init_custom(self):
        """Test cinematography service with custom values."""
        with patch("video_ai.services.cinematography.get_settings") as mock_settings:
            mock_settings.return_value.zoom_factor = 1.5

            from video_ai.services.cinematography import CinematographyService

            service = CinematographyService(
                zoom_factor=2.0,
                highlight_color=(255, 0, 0),
            )
            assert service.zoom_factor == 2.0
            assert service.highlight_color == (255, 0, 0)


class TestVideoRenderer:
    """Tests for VideoRenderer."""

    def test_init(self):
        """Test video renderer initialization."""
        with patch("video_ai.services.video_renderer.get_settings") as mock_settings:
            mock_settings.return_value.video_fps = 30
            mock_settings.return_value.video_width = 1920
            mock_settings.return_value.video_height = 1080
            mock_settings.return_value.video_codec = "libx264"
            mock_settings.return_value.audio_codec = "aac"

            from video_ai.services.video_renderer import VideoRenderer

            renderer = VideoRenderer()
            assert renderer.fps == 30


class TestGCSStorageService:
    """Tests for GCSStorageService."""

    def test_init(self):
        """Test GCS storage service initialization."""
        with patch("video_ai.services.gcs_storage.get_settings") as mock_settings, \
             patch("video_ai.services.gcs_storage.storage.Client") as mock_client:
            mock_settings.return_value.gcs_project_id = "test-project"
            mock_settings.return_value.gcs_bucket_name = "test-bucket"
            mock_settings.return_value.gcs_signed_url_expiry = 3600

            mock_bucket = MagicMock()
            mock_client.return_value.bucket.return_value = mock_bucket

            from video_ai.services.gcs_storage import GCSStorageService

            service = GCSStorageService()
            assert service.bucket_name == "test-bucket"


class TestBrowserService:
    """Tests for BrowserService."""

    def test_get_browser_service_exists(self):
        """Test that get_browser_service function exists."""
        from video_ai.services.browser_service import get_browser_service, shutdown_browser_service

        assert callable(get_browser_service)
        assert callable(shutdown_browser_service)


class TestFrameCaptureService:
    """Tests for FrameCaptureService."""

    def test_init(self):
        """Test frame capture service initialization."""
        with patch("video_ai.services.frame_capture.get_settings") as mock_settings:
            mock_settings.return_value.video_fps = 30

            from video_ai.services.frame_capture import FrameCaptureService

            service = FrameCaptureService()
            assert service.fps == 30
            assert service.frame_interval_ms == 33  # 1000 // 30
