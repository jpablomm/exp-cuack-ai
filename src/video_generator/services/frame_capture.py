"""Frame capture service for recording browser actions.

Captures frames while executing user interactions, tracking element positions
for cinematography effects (zoom, highlight, cursor animation).
"""

import asyncio
import logging
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from playwright.async_api import Page, Locator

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


# Type for tracking element positions for cinematography
ElementPositions = dict[str, dict[str, int]]  # selector -> {x, y, width, height}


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
    ) -> tuple[list[CapturedFrame], ElementPositions]:
        """Capture frames for a single shot.

        Executes actions while capturing frames at the specified FPS.
        Also tracks element positions for cinematography effects.

        Args:
            page: Playwright page
            shot: Shot definition with actions
            job_id: Job ID for organizing frames

        Returns:
            Tuple of (captured frames, element positions for cinematography)
        """
        frames: list[CapturedFrame] = []
        element_positions: ElementPositions = {}
        cursor_positions: list[tuple[int, int]] = []  # Track cursor for animation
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

            # Execute actions concurrently with capture - now tracks positions
            action_task = asyncio.create_task(
                self._execute_actions_with_tracking(
                    page, shot.actions, element_positions, cursor_positions
                )
            )

            # Wait for both to complete
            await asyncio.gather(capture_task, action_task)

            shot.mark_captured(frames)

            # Store cursor positions for later animation
            if cursor_positions:
                shot._cursor_positions = cursor_positions  # Store for cinematography

            logger.info(
                f"Shot {shot.sequence} captured: {len(frames)} frames, "
                f"{len(element_positions)} element positions tracked"
            )

        except Exception as e:
            logger.error(f"Error capturing shot {shot.sequence}: {e}")
            shot.mark_failed(str(e))

        return frames, element_positions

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

    async def _execute_actions_with_tracking(
        self,
        page: Page,
        actions: list[ShotAction],
        element_positions: ElementPositions,
        cursor_positions: list[tuple[int, int]],
    ) -> None:
        """Execute shot actions while tracking element positions for cinematography.

        Args:
            page: Playwright page
            actions: List of actions to execute
            element_positions: Dict to populate with element bounding boxes
            cursor_positions: List to populate with cursor positions
        """
        for action in actions:
            try:
                # Track element position before action for cinematography
                if action.selector:
                    position = await self._get_element_position(page, action.selector)
                    if position:
                        element_positions[action.selector] = position
                        # Track center point for cursor animation
                        center_x = position["x"] + position["width"] // 2
                        center_y = position["y"] + position["height"] // 2
                        cursor_positions.append((center_x, center_y))

                await self._execute_action(page, action)

            except Exception as e:
                logger.warning(f"Action failed ({action.type}): {e}")

    async def _get_element_position(
        self,
        page: Page,
        selector: str,
    ) -> dict[str, int] | None:
        """Get element bounding box for cinematography effects.

        Supports both CSS selectors and Playwright locator methods.

        Args:
            page: Playwright page
            selector: CSS selector or Playwright locator string

        Returns:
            Dict with x, y, width, height or None if not found
        """
        try:
            locator = self._resolve_selector(page, selector)
            box = await locator.bounding_box(timeout=3000)
            if box:
                return {
                    "x": int(box["x"]),
                    "y": int(box["y"]),
                    "width": int(box["width"]),
                    "height": int(box["height"]),
                }
        except Exception as e:
            logger.debug(f"Could not get position for {selector}: {e}")
        return None

    def _resolve_selector(self, page: Page, selector: str) -> Locator:
        """Convert selector string to Playwright Locator.

        Supports:
        - CSS selectors: "#id", ".class", "div.container"
        - Playwright locators: "get_by_role('button', name='Submit')"

        Args:
            page: Playwright page
            selector: Selector string

        Returns:
            Playwright Locator
        """
        # Check for Playwright locator method syntax
        locator_patterns = [
            (r"get_by_role\(['\"](\w+)['\"](?:,\s*name=['\"]([^'\"]+)['\"])?\)", self._get_by_role),
            (r"get_by_text\(['\"]([^'\"]+)['\"]\)", lambda p, m: p.get_by_text(m.group(1))),
            (r"get_by_label\(['\"]([^'\"]+)['\"]\)", lambda p, m: p.get_by_label(m.group(1))),
            (r"get_by_placeholder\(['\"]([^'\"]+)['\"]\)", lambda p, m: p.get_by_placeholder(m.group(1))),
            (r"get_by_title\(['\"]([^'\"]+)['\"]\)", lambda p, m: p.get_by_title(m.group(1))),
            (r"get_by_alt_text\(['\"]([^'\"]+)['\"]\)", lambda p, m: p.get_by_alt_text(m.group(1))),
            (r"get_by_test_id\(['\"]([^'\"]+)['\"]\)", lambda p, m: p.get_by_test_id(m.group(1))),
        ]

        for pattern, handler in locator_patterns:
            match = re.match(pattern, selector)
            if match:
                return handler(page, match)

        # Default to CSS selector
        return page.locator(selector)

    def _get_by_role(self, page: Page, match: re.Match) -> Locator:
        """Handle get_by_role with optional name parameter."""
        role = match.group(1)
        name = match.group(2) if match.lastindex >= 2 else None
        if name:
            return page.get_by_role(role, name=name)
        return page.get_by_role(role)

    async def _execute_actions(
        self,
        page: Page,
        actions: list[ShotAction],
    ) -> None:
        """Execute shot actions on the page (legacy method without tracking).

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

        Supports both CSS selectors and Playwright locators (get_by_role, etc).

        Args:
            page: Playwright page
            action: Action to execute
        """
        logger.debug(f"Executing action: {action.type} on {action.selector}")

        if action.type == ShotActionType.CLICK:
            if action.selector:
                locator = self._resolve_selector(page, action.selector)
                await locator.click(timeout=10000)
                await asyncio.sleep(action.duration_ms / 1000)

        elif action.type == ShotActionType.TYPE:
            if action.selector and action.value:
                locator = self._resolve_selector(page, action.selector)
                await locator.fill("")  # Clear first
                # Type with delay for visual effect
                await locator.press_sequentially(action.value, delay=50)
                await asyncio.sleep(action.duration_ms / 1000)

        elif action.type == ShotActionType.SCROLL:
            # Parse scroll direction and amount
            scroll_value = action.value or "300"
            if scroll_value.lower() == "down":
                scroll_amount = 400
            elif scroll_value.lower() == "up":
                scroll_amount = -400
            else:
                try:
                    scroll_amount = int(scroll_value)
                except ValueError:
                    scroll_amount = 300
            await page.evaluate(f"window.scrollBy(0, {scroll_amount})")
            await asyncio.sleep(action.duration_ms / 1000)

        elif action.type == ShotActionType.HOVER:
            if action.selector:
                locator = self._resolve_selector(page, action.selector)
                await locator.hover(timeout=10000)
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
