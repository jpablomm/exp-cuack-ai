"""Unit tests for TTS providers."""

import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Set environment variables before importing
os.environ.setdefault("VIDEO_OPENAI_API_KEY", "test-key")
os.environ.setdefault("VIDEO_ELEVENLABS_API_KEY", "test-eleven-key")
os.environ.setdefault("VIDEO_GCS_PROJECT_ID", "test-project")
os.environ.setdefault("VIDEO_GCS_BUCKET_NAME", "test-bucket")
os.environ.setdefault("VIDEO_NODE_ENV", "test")
os.environ["VIDEO_DEBUG"] = "false"


class TestTTSProviderFactory:
    """Tests for TTS provider factory."""

    def test_create_openai_provider(self, tmp_path: Path):
        """Test creating OpenAI provider."""
        with patch("video_ai.services.tts.factory.get_settings") as mock_settings:
            mock_settings.return_value.tts_provider = "openai"
            mock_settings.return_value.tts_voice_id = "alloy"
            mock_settings.return_value.tts_model = "tts-1"
            mock_settings.return_value.openai_api_key = "test-key"

            from video_ai.services.tts import OpenAITTSProvider, create_tts_provider

            provider = create_tts_provider(output_dir=tmp_path)
            assert isinstance(provider, OpenAITTSProvider)
            assert provider.voice_id == "alloy"
            assert provider.model == "tts-1"
            assert provider.provider_name == "openai"

    def test_create_elevenlabs_provider(self, tmp_path: Path):
        """Test creating ElevenLabs provider."""
        with patch("video_ai.services.tts.factory.get_settings") as mock_factory_settings, \
             patch("video_ai.services.tts.elevenlabs_provider.get_settings") as mock_eleven_settings:

            # Configure both mocks
            for mock in [mock_factory_settings, mock_eleven_settings]:
                mock.return_value.tts_provider = "elevenlabs"
                mock.return_value.tts_voice_id = "test-voice-uuid"
                mock.return_value.tts_model = "eleven_multilingual_v2"
                mock.return_value.elevenlabs_api_key = "test-key"
                mock.return_value.elevenlabs_output_format = "mp3_44100_128"
                mock.return_value.elevenlabs_stability = 0.5
                mock.return_value.elevenlabs_similarity_boost = 0.75
                mock.return_value.elevenlabs_style = 0.0

            from video_ai.services.tts import ElevenLabsTTSProvider, create_tts_provider

            provider = create_tts_provider(output_dir=tmp_path)
            assert isinstance(provider, ElevenLabsTTSProvider)
            assert provider.voice_id == "test-voice-uuid"
            assert provider.model == "eleven_multilingual_v2"
            assert provider.provider_name == "elevenlabs"

    def test_create_provider_with_overrides(self, tmp_path: Path):
        """Test creating provider with parameter overrides."""
        with patch("video_ai.services.tts.factory.get_settings") as mock_settings:
            mock_settings.return_value.tts_provider = "openai"
            mock_settings.return_value.tts_voice_id = "alloy"
            mock_settings.return_value.tts_model = "tts-1"
            mock_settings.return_value.openai_api_key = "test-key"

            from video_ai.services.tts import create_tts_provider

            provider = create_tts_provider(
                voice_id="nova",
                model="tts-1-hd",
                output_dir=tmp_path,
            )
            assert provider.voice_id == "nova"
            assert provider.model == "tts-1-hd"

    def test_invalid_provider_raises(self, tmp_path: Path):
        """Test that invalid provider raises ValueError."""
        with patch("video_ai.services.tts.factory.get_settings") as mock_settings:
            mock_settings.return_value.tts_provider = "invalid-provider"

            from video_ai.services.tts import create_tts_provider

            with pytest.raises(ValueError, match="Unsupported TTS provider"):
                create_tts_provider(output_dir=tmp_path)


class TestOpenAITTSProvider:
    """Tests for OpenAI TTS provider."""

    def test_init_defaults(self, tmp_path: Path):
        """Test OpenAI provider initialization with defaults."""
        with patch("video_ai.services.tts.openai_provider.get_settings") as mock_settings:
            mock_settings.return_value.tts_voice_id = "alloy"
            mock_settings.return_value.tts_model = "tts-1"
            mock_settings.return_value.openai_api_key = "test-key"

            from video_ai.services.tts import OpenAITTSProvider

            provider = OpenAITTSProvider(output_dir=tmp_path)
            assert provider.voice_id == "alloy"
            assert provider.model == "tts-1"
            assert provider.provider_name == "openai"

    def test_init_custom_values(self, tmp_path: Path):
        """Test OpenAI provider initialization with custom values."""
        with patch("video_ai.services.tts.openai_provider.get_settings") as mock_settings:
            mock_settings.return_value.tts_voice_id = "alloy"
            mock_settings.return_value.tts_model = "tts-1"
            mock_settings.return_value.openai_api_key = "test-key"

            from video_ai.services.tts import OpenAITTSProvider

            provider = OpenAITTSProvider(
                voice_id="nova",
                model="tts-1-hd",
                output_dir=tmp_path,
            )
            assert provider.voice_id == "nova"
            assert provider.model == "tts-1-hd"

    @pytest.mark.asyncio
    async def test_synthesize_text(self, tmp_path: Path):
        """Test OpenAI text synthesis."""
        with patch("video_ai.services.tts.openai_provider.get_settings") as mock_settings:
            mock_settings.return_value.tts_voice_id = "alloy"
            mock_settings.return_value.tts_model = "tts-1"
            mock_settings.return_value.openai_api_key = "test-key"

            from video_ai.services.tts import OpenAITTSProvider

            provider = OpenAITTSProvider(output_dir=tmp_path)

            # Mock the OpenAI client
            mock_response = MagicMock()
            mock_response.content = b"fake audio data from openai"
            provider._client = MagicMock()
            provider._client.audio.speech.create = AsyncMock(return_value=mock_response)

            output_path = tmp_path / "test_audio.mp3"
            result = await provider.synthesize_text("Hello world", output_path)

            assert result == output_path
            assert output_path.exists()
            assert output_path.read_bytes() == b"fake audio data from openai"

            # Verify API was called correctly
            provider._client.audio.speech.create.assert_called_once_with(
                model="tts-1",
                voice="alloy",
                input="Hello world",
                response_format="mp3",
            )

    @pytest.mark.asyncio
    async def test_synthesize_text_with_voice_override(self, tmp_path: Path):
        """Test synthesis with voice override."""
        with patch("video_ai.services.tts.openai_provider.get_settings") as mock_settings:
            mock_settings.return_value.tts_voice_id = "alloy"
            mock_settings.return_value.tts_model = "tts-1"
            mock_settings.return_value.openai_api_key = "test-key"

            from video_ai.services.tts import OpenAITTSProvider

            provider = OpenAITTSProvider(output_dir=tmp_path)

            mock_response = MagicMock()
            mock_response.content = b"audio"
            provider._client = MagicMock()
            provider._client.audio.speech.create = AsyncMock(return_value=mock_response)

            output_path = tmp_path / "test.mp3"
            await provider.synthesize_text("Test", output_path, voice_id="nova")

            # Verify override was used
            call_args = provider._client.audio.speech.create.call_args
            assert call_args.kwargs["voice"] == "nova"


class TestElevenLabsTTSProvider:
    """Tests for ElevenLabs TTS provider."""

    def test_init_defaults(self, tmp_path: Path):
        """Test ElevenLabs provider initialization with defaults."""
        with patch("video_ai.services.tts.elevenlabs_provider.get_settings") as mock_settings:
            mock_settings.return_value.tts_voice_id = "test-voice-uuid"
            mock_settings.return_value.tts_model = "eleven_multilingual_v2"
            mock_settings.return_value.elevenlabs_api_key = "test-key"
            mock_settings.return_value.elevenlabs_output_format = "mp3_44100_128"
            mock_settings.return_value.elevenlabs_stability = 0.5
            mock_settings.return_value.elevenlabs_similarity_boost = 0.75
            mock_settings.return_value.elevenlabs_style = 0.0

            from video_ai.services.tts import ElevenLabsTTSProvider

            provider = ElevenLabsTTSProvider(output_dir=tmp_path)
            assert provider.voice_id == "test-voice-uuid"
            assert provider.model == "eleven_multilingual_v2"
            assert provider.provider_name == "elevenlabs"
            assert provider.stability == 0.5
            assert provider.similarity_boost == 0.75
            assert provider.style == 0.0

    def test_init_converts_openai_model(self, tmp_path: Path):
        """Test that OpenAI model names are converted to ElevenLabs."""
        with patch("video_ai.services.tts.elevenlabs_provider.get_settings") as mock_settings:
            mock_settings.return_value.tts_voice_id = "test-voice"
            mock_settings.return_value.tts_model = "tts-1"  # OpenAI model name
            mock_settings.return_value.elevenlabs_api_key = "test-key"
            mock_settings.return_value.elevenlabs_output_format = "mp3_44100_128"
            mock_settings.return_value.elevenlabs_stability = 0.5
            mock_settings.return_value.elevenlabs_similarity_boost = 0.75
            mock_settings.return_value.elevenlabs_style = 0.0

            from video_ai.services.tts import ElevenLabsTTSProvider

            provider = ElevenLabsTTSProvider(output_dir=tmp_path)
            # Should convert to ElevenLabs model
            assert provider.model == "eleven_multilingual_v2"

    def test_missing_api_key_raises(self, tmp_path: Path):
        """Test that missing API key raises error when accessing client."""
        with patch("video_ai.services.tts.elevenlabs_provider.get_settings") as mock_settings:
            mock_settings.return_value.tts_voice_id = "test-voice"
            mock_settings.return_value.tts_model = "eleven_multilingual_v2"
            mock_settings.return_value.elevenlabs_api_key = None  # No API key
            mock_settings.return_value.elevenlabs_output_format = "mp3_44100_128"
            mock_settings.return_value.elevenlabs_stability = 0.5
            mock_settings.return_value.elevenlabs_similarity_boost = 0.75
            mock_settings.return_value.elevenlabs_style = 0.0

            from video_ai.services.tts import ElevenLabsTTSProvider

            provider = ElevenLabsTTSProvider(output_dir=tmp_path)

            with pytest.raises(ValueError, match="ElevenLabs API key required"):
                _ = provider.client

    @pytest.mark.asyncio
    async def test_synthesize_text(self, tmp_path: Path):
        """Test ElevenLabs text synthesis."""
        with patch("video_ai.services.tts.elevenlabs_provider.get_settings") as mock_settings:
            mock_settings.return_value.tts_voice_id = "test-voice-uuid"
            mock_settings.return_value.tts_model = "eleven_multilingual_v2"
            mock_settings.return_value.elevenlabs_api_key = "test-key"
            mock_settings.return_value.elevenlabs_output_format = "mp3_44100_128"
            mock_settings.return_value.elevenlabs_stability = 0.5
            mock_settings.return_value.elevenlabs_similarity_boost = 0.75
            mock_settings.return_value.elevenlabs_style = 0.0

            from video_ai.services.tts import ElevenLabsTTSProvider

            provider = ElevenLabsTTSProvider(output_dir=tmp_path)

            # Mock the ElevenLabs client with async iterator
            async def mock_audio_stream():
                yield b"chunk1_from_"
                yield b"elevenlabs"

            provider._client = MagicMock()
            provider._client.text_to_speech.convert = AsyncMock(
                return_value=mock_audio_stream()
            )

            output_path = tmp_path / "test_eleven.mp3"
            result = await provider.synthesize_text("Hello from ElevenLabs", output_path)

            assert result == output_path
            assert output_path.exists()
            assert output_path.read_bytes() == b"chunk1_from_elevenlabs"

    @pytest.mark.asyncio
    async def test_synthesize_text_passes_voice_settings(self, tmp_path: Path):
        """Test that voice settings are passed to ElevenLabs API."""
        with patch("video_ai.services.tts.elevenlabs_provider.get_settings") as mock_settings:
            mock_settings.return_value.tts_voice_id = "test-voice"
            mock_settings.return_value.tts_model = "eleven_multilingual_v2"
            mock_settings.return_value.elevenlabs_api_key = "test-key"
            mock_settings.return_value.elevenlabs_output_format = "mp3_44100_192"
            mock_settings.return_value.elevenlabs_stability = 0.8
            mock_settings.return_value.elevenlabs_similarity_boost = 0.9
            mock_settings.return_value.elevenlabs_style = 0.3

            from video_ai.services.tts import ElevenLabsTTSProvider

            provider = ElevenLabsTTSProvider(output_dir=tmp_path)

            async def mock_stream():
                yield b"audio"

            provider._client = MagicMock()
            provider._client.text_to_speech.convert = AsyncMock(return_value=mock_stream())

            output_path = tmp_path / "test.mp3"
            await provider.synthesize_text("Test", output_path)

            # Verify API was called with correct settings
            call_args = provider._client.text_to_speech.convert.call_args
            assert call_args.kwargs["voice_id"] == "test-voice"
            assert call_args.kwargs["model_id"] == "eleven_multilingual_v2"
            assert call_args.kwargs["output_format"] == "mp3_44100_192"
            assert call_args.kwargs["voice_settings"] == {
                "stability": 0.8,
                "similarity_boost": 0.9,
                "style": 0.3,
            }


class TestTTSServiceWithProviders:
    """Tests for TTSService using the provider abstraction."""

    def test_init_default_openai(self, tmp_path: Path):
        """Test TTSService defaults to OpenAI provider."""
        with patch("video_ai.services.tts_service.get_settings") as mock_settings, \
             patch("video_ai.services.tts.factory.get_settings") as mock_factory_settings, \
             patch("video_ai.services.tts.openai_provider.get_settings") as mock_openai_settings:

            # Configure all settings mocks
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

    def test_init_elevenlabs_provider(self, tmp_path: Path):
        """Test TTSService with ElevenLabs provider."""
        with patch("video_ai.services.tts_service.get_settings") as mock_settings, \
             patch("video_ai.services.tts.factory.get_settings") as mock_factory_settings, \
             patch("video_ai.services.tts.elevenlabs_provider.get_settings") as mock_eleven_settings:

            # Configure all settings mocks
            for mock in [mock_settings, mock_factory_settings, mock_eleven_settings]:
                mock.return_value.tts_provider = "elevenlabs"
                mock.return_value.tts_voice_id = "eleven-voice-id"
                mock.return_value.tts_model = "eleven_multilingual_v2"
                mock.return_value.elevenlabs_api_key = "test-key"
                mock.return_value.elevenlabs_output_format = "mp3_44100_128"
                mock.return_value.elevenlabs_stability = 0.5
                mock.return_value.elevenlabs_similarity_boost = 0.75
                mock.return_value.elevenlabs_style = 0.0

            from video_ai.services.tts_service import TTSService

            service = TTSService(output_dir=str(tmp_path), provider="elevenlabs")
            assert service.provider_name == "elevenlabs"

    @pytest.mark.asyncio
    async def test_synthesize_text_delegates_to_provider(self, tmp_path: Path):
        """Test that synthesize_text delegates to the provider."""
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

            # Mock the provider's synthesize_text method
            mock_path = tmp_path / "output.mp3"
            service._provider.synthesize_text = AsyncMock(return_value=mock_path)

            result = await service.synthesize_text("Hello", mock_path)

            assert result == mock_path
            service._provider.synthesize_text.assert_called_once()
