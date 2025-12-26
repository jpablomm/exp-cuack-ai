"""Text-to-Speech service using pluggable providers.

Supports multiple TTS providers:
- OpenAI (default): tts-1, tts-1-hd models with alloy/echo/fable/onyx/nova/shimmer voices
- ElevenLabs: eleven_multilingual_v2 and other models with custom/cloned voices

Provider selection is controlled by the VIDEO_TTS_PROVIDER environment variable.
"""

import asyncio
import logging
import tempfile
from pathlib import Path

from video_ai.config import get_settings
from video_ai.models.narration import NarrationScript, NarrationSegment
from video_ai.services.tts.base import TTSProvider
from video_ai.services.tts.factory import create_tts_provider

logger = logging.getLogger(__name__)
settings = get_settings()


class TTSService:
    """Service for text-to-speech synthesis using pluggable providers.

    This service provides a unified interface for TTS synthesis regardless
    of the underlying provider (OpenAI, ElevenLabs, etc.).
    """

    def __init__(
        self,
        voice_id: str | None = None,
        model: str | None = None,
        output_dir: str | None = None,
        provider: str | None = None,
    ):
        """Initialize TTS service.

        Args:
            voice_id: Voice ID (provider-specific)
            model: TTS model (provider-specific)
            output_dir: Directory for audio files
            provider: TTS provider ("openai" or "elevenlabs"), defaults to settings
        """
        # Use system temp dir directly (not mkdtemp) so audio endpoint can find files
        self.output_dir = Path(output_dir) if output_dir else Path(tempfile.gettempdir())
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Create the provider
        self._provider: TTSProvider = create_tts_provider(
            provider=provider,
            voice_id=voice_id,
            model=model,
            output_dir=self.output_dir,
        )

        # Expose provider attributes for backward compatibility
        self.voice_id = self._provider.voice_id
        self.model = self._provider.model

    @property
    def provider_name(self) -> str:
        """Get the name of the current TTS provider."""
        return self._provider.provider_name

    async def synthesize_text(
        self,
        text: str,
        output_path: str | Path,
        voice_id: str | None = None,
    ) -> Path:
        """Synthesize text to speech.

        Delegates to the configured provider.

        Args:
            text: Text to synthesize
            output_path: Path for output audio file
            voice_id: Override voice ID

        Returns:
            Path to generated audio file
        """
        return await self._provider.synthesize_text(
            text=text,
            output_path=Path(output_path),
            voice_id=voice_id,
        )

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
        shot_durations: list[int] | None = None,
    ) -> str:
        """Synthesize all segments and combine into single audio file.

        SYNC FIX: Each audio segment is padded with silence to match its
        corresponding shot duration. This ensures audio and video stay in sync.

        Args:
            script: Narration script with segments
            job_id: Job ID
            parallel: Whether to synthesize segments in parallel
            shot_durations: List of shot durations in ms (for audio-video sync)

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

        # SYNC FIX: Pad each segment to match shot duration
        padded_paths = []
        for i, segment in enumerate(script.segments):
            if segment.audio_path:
                audio_path = Path(segment.audio_path)

                # Get target duration from shot_durations if available
                target_duration_ms = None
                if shot_durations and i < len(shot_durations):
                    target_duration_ms = shot_durations[i]

                if target_duration_ms:
                    # Pad audio to match shot duration
                    padded_path = await self._pad_audio_to_duration(
                        audio_path,
                        target_duration_ms / 1000.0,  # Convert to seconds
                        audio_dir / f"segment_{segment.shot_sequence:03d}_padded.mp3",
                    )
                    padded_paths.append(padded_path)
                else:
                    padded_paths.append(audio_path)

        # Combine all padded segments into one audio file
        combined_path = await self._combine_audio_files(
            padded_paths,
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

    async def _pad_audio_to_duration(
        self,
        audio_path: Path,
        target_duration: float,
        output_path: Path,
    ) -> Path:
        """Pad audio with silence to match target duration.

        SYNC FIX: This ensures each audio segment matches its corresponding
        shot duration, keeping audio and video in sync across the entire video.

        Args:
            audio_path: Input audio file
            target_duration: Target duration in seconds
            output_path: Output file path

        Returns:
            Path to padded audio file
        """
        import subprocess

        # Get actual audio duration
        actual_duration = await self.get_audio_duration(audio_path)

        if actual_duration <= 0:
            logger.warning(f"Could not get duration for {audio_path}, using as-is")
            return audio_path

        # Calculate padding needed
        padding_needed = target_duration - actual_duration

        if padding_needed <= 0.05:  # Less than 50ms difference, no padding needed
            if padding_needed < -0.5:  # Audio is more than 0.5s longer than shot
                logger.warning(
                    f"⚠️ Audio ({actual_duration:.2f}s) is longer than shot "
                    f"({target_duration:.2f}s) by {-padding_needed:.2f}s"
                )
            return audio_path

        logger.debug(
            f"Padding audio from {actual_duration:.2f}s to {target_duration:.2f}s "
            f"(+{padding_needed:.2f}s silence)"
        )

        # Use FFmpeg to add silence at the end
        # apad filter adds silence, and atrim limits total duration
        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(audio_path),
            "-af", f"apad=whole_dur={target_duration}",
            "-c:a", "libmp3lame",
            "-b:a", "192k",
            str(output_path),
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            logger.warning(f"FFmpeg padding failed: {result.stderr}, using original")
            return audio_path

        return output_path
