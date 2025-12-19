"""Video renderer service using FFmpeg."""

import asyncio
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from video_generator.config import get_settings
from video_generator.models.shot import Shot

logger = logging.getLogger(__name__)
settings = get_settings()


class VideoRenderer:
    """Service for rendering videos from frames using FFmpeg."""

    def __init__(
        self,
        fps: int | None = None,
        resolution: str | None = None,
        output_dir: str | None = None,
    ):
        """Initialize video renderer.

        Args:
            fps: Frames per second
            resolution: Video resolution (720p or 1080p)
            output_dir: Directory for output files
        """
        self.fps = fps or settings.video_fps
        self.resolution = resolution or settings.video_resolution
        self.output_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp())
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Resolution dimensions
        self.width = 1920 if self.resolution == "1080p" else 1280
        self.height = 1080 if self.resolution == "1080p" else 720

    async def render(
        self,
        job_id: str,
        shots: list[Shot],
        audio_path: str | None = None,
        output_filename: str | None = None,
    ) -> str:
        """Render video from captured shots.

        Args:
            job_id: Job ID
            shots: List of shots with captured frames
            audio_path: Path to audio file for voiceover
            output_filename: Custom output filename

        Returns:
            Path to rendered video file
        """
        logger.info(f"Rendering video for job {job_id}")

        # Create output directory
        job_output_dir = self.output_dir / job_id
        job_output_dir.mkdir(parents=True, exist_ok=True)

        output_filename = output_filename or f"{job_id}.mp4"
        output_path = job_output_dir / output_filename

        # Collect all frame paths in order
        frame_paths = []
        for shot in shots:
            for frame in shot.frames:
                frame_paths.append(Path(frame.image_path))

        if not frame_paths:
            raise ValueError("No frames to render")

        logger.info(f"Rendering {len(frame_paths)} frames at {self.fps} FPS")

        # Create frame list file for FFmpeg
        frames_file = job_output_dir / "frames.txt"
        await self._create_frame_list(frame_paths, frames_file)

        # Build FFmpeg command
        cmd = self._build_ffmpeg_command(
            frames_file=frames_file,
            audio_path=audio_path,
            output_path=output_path,
        )

        # Run FFmpeg
        await self._run_ffmpeg(cmd)

        # Cleanup frame list
        frames_file.unlink()

        logger.info(f"Video rendered: {output_path}")

        return str(output_path)

    async def _create_frame_list(
        self,
        frame_paths: list[Path],
        output_file: Path,
    ) -> None:
        """Create frame list file for FFmpeg concat demuxer.

        Args:
            frame_paths: List of frame paths
            output_file: Output file path
        """
        # Calculate duration per frame
        frame_duration = 1.0 / self.fps

        with open(output_file, "w") as f:
            for frame_path in frame_paths:
                # FFmpeg concat format
                f.write(f"file '{frame_path.absolute()}'\n")
                f.write(f"duration {frame_duration}\n")

            # Add last frame again (FFmpeg concat quirk)
            if frame_paths:
                f.write(f"file '{frame_paths[-1].absolute()}'\n")

    def _build_ffmpeg_command(
        self,
        frames_file: Path,
        audio_path: str | None,
        output_path: Path,
    ) -> list[str]:
        """Build FFmpeg command for video rendering.

        Args:
            frames_file: Path to frame list file
            audio_path: Optional audio path
            output_path: Output video path

        Returns:
            FFmpeg command as list
        """
        cmd = [
            "ffmpeg",
            "-y",  # Overwrite output
            "-f", "concat",
            "-safe", "0",
            "-i", str(frames_file),
        ]

        # Add audio if provided
        if audio_path:
            cmd.extend(["-i", audio_path])

        # Video encoding settings
        cmd.extend([
            "-c:v", settings.video_codec,
            "-pix_fmt", "yuv420p",
            "-preset", "medium",
            "-crf", "23",
            "-r", str(self.fps),
            "-s", f"{self.width}x{self.height}",
        ])

        # Audio encoding settings
        if audio_path:
            cmd.extend([
                "-c:a", settings.audio_codec,
                "-b:a", "192k",
                "-shortest",  # End when shortest stream ends
            ])

        cmd.append(str(output_path))

        return cmd

    async def _run_ffmpeg(self, cmd: list[str]) -> None:
        """Run FFmpeg command.

        Args:
            cmd: FFmpeg command as list

        Raises:
            RuntimeError: If FFmpeg fails
        """
        logger.debug(f"Running FFmpeg: {' '.join(cmd)}")

        # Run in thread pool to not block
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: subprocess.run(
                cmd,
                capture_output=True,
                text=True,
            ),
        )

        if result.returncode != 0:
            logger.error(f"FFmpeg error: {result.stderr}")
            raise RuntimeError(f"FFmpeg failed: {result.stderr}")

        logger.debug("FFmpeg completed successfully")

    async def get_video_duration(self, video_path: str | Path) -> float:
        """Get duration of a video file.

        Args:
            video_path: Path to video file

        Returns:
            Duration in seconds
        """
        cmd = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ]

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: subprocess.run(cmd, capture_output=True, text=True),
        )

        if result.returncode != 0:
            logger.warning(f"Could not get video duration: {result.stderr}")
            return 0.0

        return float(result.stdout.strip())

    async def get_video_info(self, video_path: str | Path) -> dict[str, Any]:
        """Get video file information.

        Args:
            video_path: Path to video file

        Returns:
            Dict with duration, width, height, fps
        """
        cmd = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,duration",
            "-show_entries", "format=duration",
            "-of", "json",
            str(video_path),
        ]

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: subprocess.run(cmd, capture_output=True, text=True),
        )

        if result.returncode != 0:
            logger.warning(f"Could not get video info: {result.stderr}")
            return {}

        import json
        data = json.loads(result.stdout)

        stream = data.get("streams", [{}])[0]
        format_info = data.get("format", {})

        # Parse frame rate (e.g., "30/1" -> 30.0)
        fps_str = stream.get("r_frame_rate", "30/1")
        try:
            num, den = map(int, fps_str.split("/"))
            fps = num / den
        except Exception:
            fps = 30.0

        return {
            "width": stream.get("width", self.width),
            "height": stream.get("height", self.height),
            "fps": fps,
            "duration": float(format_info.get("duration", 0)),
        }

    async def add_watermark(
        self,
        video_path: str | Path,
        text: str,
        output_path: str | Path | None = None,
    ) -> str:
        """Add watermark text to video.

        Args:
            video_path: Input video path
            text: Watermark text
            output_path: Output path (defaults to adding _watermarked suffix)

        Returns:
            Path to watermarked video
        """
        video_path = Path(video_path)
        if output_path is None:
            output_path = video_path.with_name(
                video_path.stem + "_watermarked" + video_path.suffix
            )
        output_path = Path(output_path)

        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(video_path),
            "-vf", f"drawtext=text='{text}':fontsize=24:fontcolor=white:x=10:y=10",
            "-c:a", "copy",
            str(output_path),
        ]

        await self._run_ffmpeg(cmd)

        return str(output_path)
