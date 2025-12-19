"""Frame capture service for recording browser actions."""

import asyncio
import logging
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from playwright.async_api import Page

from video_generator.config import get_settings
from video_generator.models.shot import (
    Shot,
    ShotAction,
    ShotActionType,
    CapturedFrame,
)
from video_generator.services.browser_service import BrowserService, get_browser_service

logger = logging.getLogger(__name__)
settings = get_settings()


class FrameCaptureService:
    """Service for capturing frames during shot execution."""

    def __init__(
        self,
        browser_service: BrowserService | None = None,
        fps: int | None = None,
        output_dir: str | None = None,
    ):
        """Initialize frame capture service.

        Args:
            browser_service: Browser service instance
            fps: Frames per second for capture
            output_dir: Directory for temporary frame storage
        """
        self._browser_service = browser_service
        self.fps = fps or settings.video_fps
        self.frame_interval_ms = 1000 // self.fps
        self.output_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp())
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @property
    async def browser_service(self) -> BrowserService:
        """Get browser service instance."""
        if self._browser_service is None:
            self._browser_service = await get_browser_service()
        return self._browser_service

    async def capture_shot(
        self,
        page: Page,
        shot: Shot,
        job_id: str,
    ) -> list[CapturedFrame]:
        """Capture frames for a single shot.

        Executes actions while capturing frames at the specified FPS.

        Args:
            page: Playwright page
            shot: Shot definition with actions
            job_id: Job ID for organizing frames

        Returns:
            List of captured frames
        """
        frames: list[CapturedFrame] = []
        shot.capture_started_at = datetime.utcnow()

        # Create shot directory
        shot_dir = self.output_dir / job_id / f"shot_{shot.sequence:03d}"
        shot_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Capturing shot {shot.sequence}: {shot.description}")

        try:
            # Initial delay before capture
            if shot.start_delay_ms > 0:
                await asyncio.sleep(shot.start_delay_ms / 1000)

            # Calculate total frames needed
            total_frames = (shot.duration_ms * self.fps) // 1000

            # Start capture task
            capture_task = asyncio.create_task(
                self._capture_frames(
                    page=page,
                    shot=shot,
                    shot_dir=shot_dir,
                    total_frames=total_frames,
                    frames=frames,
                )
            )

            # Execute actions concurrently with capture
            action_task = asyncio.create_task(
                self._execute_actions(page, shot.actions)
            )

            # Wait for both to complete
            await asyncio.gather(capture_task, action_task)

            shot.mark_captured(frames)
            logger.info(f"Shot {shot.sequence} captured: {len(frames)} frames")

        except Exception as e:
            logger.error(f"Error capturing shot {shot.sequence}: {e}")
            shot.mark_failed(str(e))

        return frames

    async def _capture_frames(
        self,
        page: Page,
        shot: Shot,
        shot_dir: Path,
        total_frames: int,
        frames: list[CapturedFrame],
    ) -> None:
        """Capture frames at regular intervals.

        Args:
            page: Playwright page
            shot: Shot being captured
            shot_dir: Directory for frame files
            total_frames: Total number of frames to capture
            frames: List to append captured frames to
        """
        start_time = asyncio.get_event_loop().time()

        for frame_num in range(total_frames):
            # Calculate expected timestamp
            expected_time = frame_num * (self.frame_interval_ms / 1000)
            current_time = asyncio.get_event_loop().time() - start_time

            # Wait if we're ahead of schedule
            if current_time < expected_time:
                await asyncio.sleep(expected_time - current_time)

            # Capture frame
            frame_path = shot_dir / f"frame_{frame_num:05d}.png"

            try:
                await page.screenshot(path=str(frame_path), type="png")

                frame = CapturedFrame(
                    shot_sequence=shot.sequence,
                    frame_number=frame_num,
                    image_path=str(frame_path),
                    timestamp_ms=int((asyncio.get_event_loop().time() - start_time) * 1000),
                    viewport_width=settings.playwright_viewport_width,
                    viewport_height=settings.playwright_viewport_height,
                )
                frames.append(frame)

            except Exception as e:
                logger.warning(f"Failed to capture frame {frame_num}: {e}")

    async def _execute_actions(
        self,
        page: Page,
        actions: list[ShotAction],
    ) -> None:
        """Execute shot actions on the page.

        Args:
            page: Playwright page
            actions: List of actions to execute
        """
        for action in actions:
            try:
                await self._execute_action(page, action)
            except Exception as e:
                logger.warning(f"Action failed ({action.type}): {e}")

    async def _execute_action(
        self,
        page: Page,
        action: ShotAction,
    ) -> None:
        """Execute a single action.

        Args:
            page: Playwright page
            action: Action to execute
        """
        logger.debug(f"Executing action: {action.type} on {action.selector}")

        if action.type == ShotActionType.CLICK:
            if action.selector:
                await page.click(action.selector)
                await asyncio.sleep(action.duration_ms / 1000)

        elif action.type == ShotActionType.TYPE:
            if action.selector and action.value:
                await page.fill(action.selector, "")  # Clear first
                # Type with delay for visual effect
                for char in action.value:
                    await page.type(action.selector, char, delay=50)
                await asyncio.sleep(action.duration_ms / 1000)

        elif action.type == ShotActionType.SCROLL:
            scroll_amount = int(action.value) if action.value else 300
            await page.evaluate(f"window.scrollBy(0, {scroll_amount})")
            await asyncio.sleep(action.duration_ms / 1000)

        elif action.type == ShotActionType.HOVER:
            if action.selector:
                await page.hover(action.selector)
                await asyncio.sleep(action.duration_ms / 1000)

        elif action.type == ShotActionType.WAIT:
            await asyncio.sleep(action.duration_ms / 1000)

        elif action.type == ShotActionType.NAVIGATE:
            if action.value:
                await page.goto(action.value, wait_until="domcontentloaded")
                await asyncio.sleep(action.duration_ms / 1000)

    async def capture_all_shots(
        self,
        shots: list[Shot],
        job_id: str,
        cookies: list[dict[str, Any]] | None = None,
    ) -> list[Shot]:
        """Capture frames for all shots in sequence.

        Args:
            shots: List of shots to capture
            job_id: Job ID
            cookies: Cookies for authentication

        Returns:
            Updated shots with captured frames
        """
        browser = await self.browser_service

        async with browser.new_page(cookies=cookies) as page:
            for shot in shots:
                # Navigate if URL changed
                if page.url != shot.url:
                    await browser.navigate(page, shot.url)
                    await browser.wait_for_stable(page)

                # Capture the shot
                await self.capture_shot(page, shot, job_id)

        return shots

    def get_frame_paths(self, job_id: str) -> list[Path]:
        """Get all frame paths for a job in order.

        Args:
            job_id: Job ID

        Returns:
            Sorted list of frame paths
        """
        job_dir = self.output_dir / job_id
        if not job_dir.exists():
            return []

        frames = []
        for shot_dir in sorted(job_dir.iterdir()):
            if shot_dir.is_dir() and shot_dir.name.startswith("shot_"):
                frames.extend(sorted(shot_dir.glob("frame_*.png")))

        return frames

    def cleanup_job_frames(self, job_id: str) -> None:
        """Clean up temporary frames for a job.

        Args:
            job_id: Job ID
        """
        job_dir = self.output_dir / job_id
        if job_dir.exists():
            import shutil
            shutil.rmtree(job_dir)
            logger.debug(f"Cleaned up frames for job: {job_id}")
