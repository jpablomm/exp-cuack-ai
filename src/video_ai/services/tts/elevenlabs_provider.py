"""ElevenLabs TTS provider implementation."""

import logging
import tempfile
from pathlib import Path

from elevenlabs.client import AsyncElevenLabs

from video_ai.config import get_settings
from video_ai.services.tts.base import TTSProvider

logger = logging.getLogger(__name__)


class ElevenLabsTTSProvider(TTSProvider):
    """TTS provider using ElevenLabs API.

    Features:
    - High-quality, natural-sounding voices
    - Voice cloning support
    - Multiple models: eleven_multilingual_v2, eleven_turbo_v2, etc.
    - Fine-grained voice control (stability, similarity, style)

    Note: ElevenLabs is approximately 12x more expensive than OpenAI TTS.
    """

    def __init__(
        self,
        voice_id: str | None = None,
        model: str | None = None,
        output_dir: Path | None = None,
    ):
        """Initialize ElevenLabs TTS provider.

        Args:
            voice_id: ElevenLabs voice UUID (from ElevenLabs console)
            model: Model ID (eleven_multilingual_v2, eleven_turbo_v2, etc.)
            output_dir: Directory for audio files
        """
        settings = get_settings()

        voice = voice_id or settings.tts_voice_id
        # Default to eleven_multilingual_v2 for ElevenLabs if using OpenAI model name
        mdl = model or settings.tts_model
        if mdl in ("tts-1", "tts-1-hd"):
            mdl = "eleven_multilingual_v2"

        out_dir = output_dir or Path(tempfile.gettempdir())

        super().__init__(voice, mdl, out_dir)

        self._client: AsyncElevenLabs | None = None
        self._api_key = settings.elevenlabs_api_key

        # ElevenLabs-specific settings
        self.output_format = settings.elevenlabs_output_format
        self.stability = settings.elevenlabs_stability
        self.similarity_boost = settings.elevenlabs_similarity_boost
        self.style = settings.elevenlabs_style

    @property
    def client(self) -> AsyncElevenLabs:
        """Get or create ElevenLabs client."""
        if self._client is None:
            if not self._api_key:
                raise ValueError(
                    "ElevenLabs API key required. Set VIDEO_ELEVENLABS_API_KEY environment variable."
                )
            self._client = AsyncElevenLabs(api_key=self._api_key)
        return self._client

    @property
    def provider_name(self) -> str:
        """Return the provider name."""
        return "elevenlabs"

    async def synthesize_text(
        self,
        text: str,
        output_path: Path,
        voice_id: str | None = None,
    ) -> Path:
        """Synthesize text using ElevenLabs API.

        Args:
            text: Text to synthesize
            output_path: Path for output audio file
            voice_id: Override voice ID

        Returns:
            Path to generated audio file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        voice = voice_id or self.voice_id

        logger.debug(
            f"[ElevenLabs TTS] Synthesizing {len(text)} chars with voice '{voice}' "
            f"model '{self.model}'"
        )

        # ElevenLabs returns an async iterator of audio chunks
        audio_stream = await self.client.text_to_speech.convert(
            text=text,
            voice_id=voice,
            model_id=self.model,
            output_format=self.output_format,  # type: ignore[arg-type]
            voice_settings={
                "stability": self.stability,
                "similarity_boost": self.similarity_boost,
                "style": self.style,
            },  # type: ignore[arg-type]
        )

        # Collect all chunks and write to file
        with open(output_path, "wb") as f:
            async for chunk in audio_stream:
                if isinstance(chunk, bytes):
                    f.write(chunk)

        logger.debug(f"[ElevenLabs TTS] Audio saved to: {output_path}")

        return output_path
