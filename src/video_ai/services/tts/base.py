"""Abstract base class for TTS providers."""

from abc import ABC, abstractmethod
from pathlib import Path


class TTSProvider(ABC):
    """Abstract base class for TTS providers.

    All TTS providers must implement this interface to be usable
    with the TTSService.
    """

    def __init__(
        self,
        voice_id: str,
        model: str,
        output_dir: Path,
    ):
        """Initialize TTS provider.

        Args:
            voice_id: Provider-specific voice identifier
            model: Provider-specific model identifier
            output_dir: Directory for audio output files
        """
        self.voice_id = voice_id
        self.model = model
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    async def synthesize_text(
        self,
        text: str,
        output_path: Path,
        voice_id: str | None = None,
    ) -> Path:
        """Synthesize text to speech.

        Args:
            text: Text to synthesize
            output_path: Path for output audio file
            voice_id: Override voice ID for this request

        Returns:
            Path to generated audio file
        """
        pass

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return the provider name for logging."""
        pass
