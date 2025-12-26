"""TTS service provider package."""

from video_ai.services.tts.base import TTSProvider
from video_ai.services.tts.elevenlabs_provider import ElevenLabsTTSProvider
from video_ai.services.tts.factory import create_tts_provider
from video_ai.services.tts.openai_provider import OpenAITTSProvider

__all__ = [
    "TTSProvider",
    "create_tts_provider",
    "OpenAITTSProvider",
    "ElevenLabsTTSProvider",
]
