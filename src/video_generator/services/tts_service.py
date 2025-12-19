"""Text-to-Speech service using OpenAI TTS API."""

import asyncio
import logging
import tempfile
from pathlib import Path

from openai import AsyncOpenAI

from video_generator.config import get_settings
from video_generator.models.narration import NarrationScript, NarrationSegment

logger = logging.getLogger(__name__)
settings = get_settings()


class TTSService:
    """Service for text-to-speech synthesis using OpenAI."""

    def __init__(
        self,
        voice_id: str | None = None,
        model: str | None = None,
        output_dir: str | None = None,
    ):
        """Initialize TTS service.

        Args:
            voice_id: Voice ID (alloy, echo, fable, onyx, nova, shimmer)
            model: TTS model (tts-1 or tts-1-hd)
            output_dir: Directory for audio files
        """
        self.voice_id = voice_id or settings.tts_voice_id
        self.model = model or settings.tts_model
        self.output_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp())
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._client: AsyncOpenAI | None = None

    @property
    def client(self) -> AsyncOpenAI:
        """Get or create OpenAI client."""
        if self._client is None:
            self._client = AsyncOpenAI(api_key=settings.openai_api_key)
        return self._client

    async def synthesize_text(
        self,
        text: str,
        output_path: str | Path,
        voice_id: str | None = None,
    ) -> Path:
        """Synthesize text to speech.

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

        logger.debug(f"Synthesizing text ({len(text)} chars) with voice '{voice}'")

        response = await self.client.audio.speech.create(
            model=self.model,
            voice=voice,
            input=text,
            response_format="mp3",
        )

        # Write response to file (OpenAI SDK now returns bytes directly)
        with open(output_path, "wb") as f:
            f.write(response.content)

        logger.debug(f"Audio saved to: {output_path}")

        return output_path

    async def synthesize_segment(
        self,
        segment: NarrationSegment,
        job_id: str,
    ) -> Path:
        """Synthesize a single narration segment.

        Args:
            segment: Narration segment to synthesize
            job_id: Job ID for organizing files

        Returns:
            Path to audio file
        """
        audio_dir = self.output_dir / job_id / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)

        output_path = audio_dir / f"segment_{segment.shot_sequence:03d}.mp3"

        await self.synthesize_text(segment.text, output_path)

        segment.audio_path = str(output_path)

        return output_path

    async def synthesize_script(
        self,
        script: NarrationScript,
        job_id: str,
        parallel: bool = True,
    ) -> str:
        """Synthesize all segments and combine into single audio file.

        Args:
            script: Narration script with segments
            job_id: Job ID
            parallel: Whether to synthesize segments in parallel

        Returns:
            Path to combined audio file
        """
        logger.info(f"Synthesizing {len(script.segments)} segments for job {job_id}")

        audio_dir = self.output_dir / job_id / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)

        if parallel:
            # Synthesize all segments in parallel
            tasks = [
                self.synthesize_segment(segment, job_id)
                for segment in script.segments
            ]
            await asyncio.gather(*tasks)
        else:
            # Sequential synthesis
            for segment in script.segments:
                await self.synthesize_segment(segment, job_id)

        # Combine all segments into one audio file
        combined_path = await self._combine_audio_files(
            [Path(s.audio_path) for s in script.segments if s.audio_path],
            audio_dir / "combined.mp3",
        )

        script.mark_synthesized(str(combined_path))

        logger.info(f"Combined audio saved to: {combined_path}")

        return str(combined_path)

    async def _combine_audio_files(
        self,
        audio_files: list[Path],
        output_path: Path,
    ) -> Path:
        """Combine multiple audio files into one using FFmpeg.

        Args:
            audio_files: List of audio file paths
            output_path: Output file path

        Returns:
            Path to combined audio file
        """
        if not audio_files:
            raise ValueError("No audio files to combine")

        if len(audio_files) == 1:
            # Just copy the single file
            import shutil
            shutil.copy(audio_files[0], output_path)
            return output_path

        # Create concat file for FFmpeg
        concat_file = output_path.parent / "concat.txt"
        with open(concat_file, "w") as f:
            for audio_file in audio_files:
                f.write(f"file '{audio_file.absolute()}'\n")

        # Run FFmpeg to concatenate
        import subprocess

        cmd = [
            "ffmpeg",
            "-y",  # Overwrite output
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_file),
            "-c", "copy",
            str(output_path),
        ]

        logger.debug(f"Running FFmpeg: {' '.join(cmd)}")

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            logger.error(f"FFmpeg error: {result.stderr}")
            raise RuntimeError(f"FFmpeg failed: {result.stderr}")

        # Cleanup concat file
        concat_file.unlink()

        return output_path

    async def get_audio_duration(self, audio_path: str | Path) -> float:
        """Get duration of an audio file in seconds.

        Args:
            audio_path: Path to audio file

        Returns:
            Duration in seconds
        """
        import subprocess

        cmd = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            logger.warning(f"Could not get audio duration: {result.stderr}")
            return 0.0

        return float(result.stdout.strip())
