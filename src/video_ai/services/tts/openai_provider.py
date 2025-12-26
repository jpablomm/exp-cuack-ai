"""OpenAI TTS provider implementation."""

import logging
import tempfile
from pathlib import Path

from openai import AsyncOpenAI

from video_ai.config import get_settings
from video_ai.services.tts.base import TTSProvider

logger = logging.getLogger(__name__)


class OpenAITTSProvider(TTSProvider):
    """TTS provider using OpenAI's TTS API.

    Supports voices: alloy, echo, fable, onyx, nova, shimmer
    Supports models: tts-1 (faster), tts-1-hd (higher quality)
    """

    def __init__(
        self,
        voice_id: str | None = None,
        model: str | None = None,
        output_dir: Path | None = None,
    ):
        """Initialize OpenAI TTS provider.

        Args:
            voice_id: Voice ID (alloy, echo, fable, onyx, nova, shimmer)
            model: TTS model (tts-1 or tts-1-hd)
            output_dir: Directory for audio files
        """
        settings = get_settings()

        voice = voice_id or settings.tts_voice_id
        mdl = model or settings.tts_model
        out_dir = output_dir or Path(tempfile.gettempdir())

        super().__init__(voice, mdl, out_dir)
        self._client: AsyncOpenAI | None = None
        self._api_key = settings.openai_api_key

    @property
    def client(self) -> AsyncOpenAI:
        """Get or create OpenAI client."""
        if self._client is None:
            self._client = AsyncOpenAI(api_key=self._api_key)
        return self._client

    @property
    def provider_name(self) -> str:
        """Return the provider name."""
        return "openai"

    async def synthesize_text(
        self,
        text: str,
        output_path: Path,
        voice_id: str | None = None,
    ) -> Path:
        """Synthesize text using OpenAI TTS API.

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

        logger.debug(f"[OpenAI TTS] Synthesizing {len(text)} chars with voice '{voice}'")

        response = await self.client.audio.speech.create(
            model=self.model,
            voice=voice,  # type: ignore[arg-type]
            input=text,
            response_format="mp3",
        )

        # Write response to file (OpenAI SDK returns bytes directly)
        with open(output_path, "wb") as f:
            f.write(response.content)

        logger.debug(f"[OpenAI TTS] Audio saved to: {output_path}")

        return output_path
