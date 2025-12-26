"""Factory for creating TTS providers."""

import logging
from pathlib import Path

from video_ai.config import get_settings
from video_ai.services.tts.base import TTSProvider
from video_ai.services.tts.elevenlabs_provider import ElevenLabsTTSProvider
from video_ai.services.tts.openai_provider import OpenAITTSProvider

logger = logging.getLogger(__name__)


def create_tts_provider(
    provider: str | None = None,
    voice_id: str | None = None,
    model: str | None = None,
    output_dir: Path | None = None,
) -> TTSProvider:
    """Create a TTS provider instance.

    Args:
        provider: Provider name ("openai" or "elevenlabs"), defaults to settings
        voice_id: Voice ID, defaults to settings
        model: Model ID, defaults to settings
        output_dir: Output directory for audio files

    Returns:
        TTSProvider instance

    Raises:
        ValueError: If provider is not supported
    """
    settings = get_settings()
    provider_name = provider or settings.tts_provider

    logger.debug(f"Creating TTS provider: {provider_name}")

    if provider_name == "openai":
        return OpenAITTSProvider(
            voice_id=voice_id,
            model=model,
            output_dir=output_dir,
        )
    elif provider_name == "elevenlabs":
        return ElevenLabsTTSProvider(
            voice_id=voice_id,
            model=model,
            output_dir=output_dir,
        )
    else:
        raise ValueError(
            f"Unsupported TTS provider: {provider_name}. "
            f"Supported providers: openai, elevenlabs"
        )
