"""Shot Executor - Executes planned shots using SiteModel element lookup.

This executor takes a ShotPlanV2 and SiteModel, looks up element locators
from the registry, and executes actions using Playwright.

Key benefit: No LLM calls needed - just direct locator lookup from registry.

Architecture:
    ShotPlanV2 + SiteModel → ShotExecutor → Playwright
                    ↓
    element_id → element_registry[element_id].locator → page.get_by_role(...)
"""

from __future__ import annotations

import asyncio
import logging
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from playwright.async_api import Page, Locator

from video_generator.config import get_settings
from video_generator.models.site_model import (
    ActionType,
    PlannedAction,
    PlannedShot,
    ShotPlan,
    SiteModel,
)
from video_generator.models.shot import (
    Shot,
    ShotAction,
    ShotActionType,
    CapturedFrame,
    CinematographyEffect,
)
from video_generator.services.browser_service import BrowserService, get_browser_service

logger = logging.getLogger(__name__)
settings = get_settings()


# Type for tracking element positions for cinematography
ElementPositions = dict[str, dict[str, int]]  # element_id -> {x, y, width, height}


class ShotExecutor:
    """Executes planned shots using SiteModel element lookup.

    No LLM calls needed - just direct locator lookup and Playwright execution.
    """

    def __init__(
        self,
        browser_service: BrowserService | None = None,
        fps: int | None = None,
        output_dir: str | None = None,
    ):
        """Initialize the shot executor.

        Args:
            browser_service: Browser service instance
            fps: Frames per second for capture
            output_dir: Directory for frame storage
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

    async def execute_all(
        self,
        shot_plan: ShotPlan,
        site_model: SiteModel,
        job_id: str,
        cookies: list[dict[str, Any]] | None = None,
    ) -> tuple[list[Shot], ElementPositions, list[tuple[int, int]]]:
        """Execute all shots in the plan.

        Args:
            shot_plan: Planned shots with element IDs
            site_model: Site model for element lookup
            job_id: Job ID for frame organization
            cookies: Authentication cookies

        Returns:
            Tuple of (executed shots, element positions, cursor positions)
        """
        logger.info(f"Executing {len(shot_plan.shots)} shots for job {job_id}")

        executed_shots: list[Shot] = []
        all_element_positions: ElementPositions = {}
        all_cursor_positions: list[tuple[int, int]] = []

        browser = await self.browser_service

        async with browser.new_page(cookies=cookies) as page:
            for planned_shot in shot_plan.shots:
                # Navigate if URL changed
                if page.url != planned_shot.page_url:
                    await browser.navigate(page, planned_shot.page_url)
                    await browser.wait_for_stable(page)

                # Execute and capture the shot
                shot, positions, cursors = await self._execute_shot(
                    page=page,
                    planned_shot=planned_shot,
                    site_model=site_model,
                    job_id=job_id,
                )

                executed_shots.append(shot)
                all_element_positions.update(positions)
                all_cursor_positions.extend(cursors)

        logger.info(
            f"Executed {len(executed_shots)} shots, "
            f"captured {sum(len(s.frames) for s in executed_shots)} frames"
        )

        return executed_shots, all_element_positions, all_cursor_positions

    async def _execute_shot(
        self,
        page: Page,
        planned_shot: PlannedShot,
        site_model: SiteModel,
        job_id: str,
    ) -> tuple[Shot, ElementPositions, list[tuple[int, int]]]:
        """Execute a single shot with frame capture.

        Args:
            page: Playwright page
            planned_shot: Planned shot with element IDs
            site_model: Site model for locator lookup
            job_id: Job ID

        Returns:
            Tuple of (executed shot, element positions, cursor positions)
        """
        frames: list[CapturedFrame] = []
        element_positions: ElementPositions = {}
        cursor_positions: list[tuple[int, int]] = []

        # Create shot directory
        shot_dir = self.output_dir / job_id / f"shot_{planned_shot.sequence:03d}"
        shot_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Executing shot {planned_shot.sequence}: {planned_shot.description}")

        # Calculate frames needed
        total_frames = (planned_shot.duration_ms * self.fps) // 1000

        # Convert planned actions to ShotActions
        shot_actions = []
        for action in planned_shot.actions:
            shot_action = self._convert_action(action, site_model)
            if shot_action:
                shot_actions.append(shot_action)

        # Build cinematography effects
        effects = None
        if planned_shot.focus_element_id or planned_shot.highlight_element_ids:
            focus_element = site_model.get_element(planned_shot.focus_element_id) if planned_shot.focus_element_id else None
            focus_locator = focus_element.locator if focus_element else None

            highlight_locators = []
            for eid in planned_shot.highlight_element_ids:
                el = site_model.get_element(eid)
                if el:
                    highlight_locators.append(el.locator)

            effects = CinematographyEffect(
                zoom=1.5 if focus_locator else None,
                zoom_target_selector=focus_locator,
                highlight_selectors=highlight_locators,
            )

        # Create the Shot model
        shot = Shot(
            sequence=planned_shot.sequence,
            description=planned_shot.description,
            url=planned_shot.page_url,
            actions=shot_actions,
            duration_ms=planned_shot.duration_ms,
            effects=effects,
        )
        shot.capture_started_at = datetime.utcnow()

        try:
            # Start frame capture task
            capture_task = asyncio.create_task(
                self._capture_frames(page, shot, shot_dir, total_frames, frames)
            )

            # Execute actions concurrently with capture
            action_task = asyncio.create_task(
                self._execute_actions_with_tracking(
                    page, planned_shot.actions, site_model,
                    element_positions, cursor_positions
                )
            )

            # Wait for both
            await asyncio.gather(capture_task, action_task)

            shot.mark_captured(frames)

            logger.debug(f"Shot {shot.sequence}: {len(frames)} frames, {len(element_positions)} positions")

        except Exception as e:
            logger.error(f"Error executing shot {shot.sequence}: {e}")
            shot.mark_failed(str(e))

        return shot, element_positions, cursor_positions

    def _convert_action(
        self,
        planned_action: PlannedAction,
        site_model: SiteModel,
    ) -> ShotAction | None:
        """Convert PlannedAction to ShotAction with resolved locator.

        This is where we look up the element ID in the registry!
        """
        # Map action types
        action_type_map = {
            ActionType.CLICK: ShotActionType.CLICK,
            ActionType.TYPE: ShotActionType.TYPE,
            ActionType.SCROLL: ShotActionType.SCROLL,
            ActionType.HOVER: ShotActionType.HOVER,
            ActionType.WAIT: ShotActionType.WAIT,
            ActionType.NAVIGATE: ShotActionType.NAVIGATE,
        }

        action_type = action_type_map.get(planned_action.type)
        if not action_type:
            return None

        # Look up element locator from registry
        selector = None
        if planned_action.element_id:
            element = site_model.get_element(planned_action.element_id)
            if element:
                selector = element.locator
            else:
                logger.warning(f"Element not found in registry: {planned_action.element_id}")

        return ShotAction(
            type=action_type,
            selector=selector,
            value=planned_action.value,
            duration_ms=planned_action.duration_ms,
        )

    async def _capture_frames(
        self,
        page: Page,
        shot: Shot,
        shot_dir: Path,
        total_frames: int,
        frames: list[CapturedFrame],
    ) -> None:
        """Capture frames at regular intervals."""
        start_time = asyncio.get_event_loop().time()

        for frame_num in range(total_frames):
            expected_time = frame_num * (self.frame_interval_ms / 1000)
            current_time = asyncio.get_event_loop().time() - start_time

            if current_time < expected_time:
                await asyncio.sleep(expected_time - current_time)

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
        actions: list[PlannedAction],
        site_model: SiteModel,
        element_positions: ElementPositions,
        cursor_positions: list[tuple[int, int]],
    ) -> None:
        """Execute actions while tracking element positions."""
        for action in actions:
            try:
                # Get element and track position
                if action.element_id:
                    element = site_model.get_element(action.element_id)
                    if element:
                        position = await self._get_element_position(page, element.locator)
                        if position:
                            element_positions[action.element_id] = position
                            # Track cursor position
                            center_x = position["x"] + position["width"] // 2
                            center_y = position["y"] + position["height"] // 2
                            cursor_positions.append((center_x, center_y))

                # Execute the action
                await self._execute_action(page, action, site_model)

            except Exception as e:
                logger.warning(f"Action failed ({action.type}): {e}")

    async def _execute_action(
        self,
        page: Page,
        action: PlannedAction,
        site_model: SiteModel,
    ) -> None:
        """Execute a single action.

        Looks up the locator from SiteModel and executes via Playwright.
        """
        # Get locator from element ID
        locator = None
        if action.element_id:
            element = site_model.get_element(action.element_id)
            if element:
                locator = self._resolve_locator(page, element.locator)
            else:
                logger.warning(f"Element not found: {action.element_id}")
                return

        # Execute based on action type
        if action.type == ActionType.CLICK:
            if locator:
                await locator.click(timeout=10000)
                await asyncio.sleep(action.duration_ms / 1000)

        elif action.type == ActionType.TYPE:
            if locator and action.value:
                await locator.fill("")  # Clear first
                await locator.press_sequentially(action.value, delay=50)
                await asyncio.sleep(action.duration_ms / 1000)

        elif action.type == ActionType.SCROLL:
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

        elif action.type == ActionType.HOVER:
            if locator:
                await locator.hover(timeout=10000)
                await asyncio.sleep(action.duration_ms / 1000)

        elif action.type == ActionType.WAIT:
            await asyncio.sleep(action.duration_ms / 1000)

        elif action.type == ActionType.NAVIGATE:
            if action.value:
                await page.goto(action.value, wait_until="domcontentloaded")
                await asyncio.sleep(action.duration_ms / 1000)

    def _resolve_locator(self, page: Page, locator_str: str) -> Locator:
        """Convert locator string to Playwright Locator.

        Handles: get_by_role('button', name='Submit')
        """
        # Parse get_by_role pattern
        role_match = re.match(
            r"get_by_role\(['\"](\w+)['\"](?:,\s*name=['\"]([^'\"]+)['\"])?\)",
            locator_str
        )
        if role_match:
            role = role_match.group(1)
            name = role_match.group(2) if role_match.lastindex >= 2 else None
            if name:
                return page.get_by_role(role, name=name)
            return page.get_by_role(role)

        # Parse other patterns
        patterns = [
            (r"get_by_text\(['\"]([^'\"]+)['\"]\)", lambda p, m: p.get_by_text(m.group(1))),
            (r"get_by_label\(['\"]([^'\"]+)['\"]\)", lambda p, m: p.get_by_label(m.group(1))),
            (r"get_by_placeholder\(['\"]([^'\"]+)['\"]\)", lambda p, m: p.get_by_placeholder(m.group(1))),
            (r"get_by_title\(['\"]([^'\"]+)['\"]\)", lambda p, m: p.get_by_title(m.group(1))),
            (r"get_by_alt_text\(['\"]([^'\"]+)['\"]\)", lambda p, m: p.get_by_alt_text(m.group(1))),
            (r"get_by_test_id\(['\"]([^'\"]+)['\"]\)", lambda p, m: p.get_by_test_id(m.group(1))),
        ]

        for pattern, handler in patterns:
            match = re.match(pattern, locator_str)
            if match:
                return handler(page, match)

        # Fallback to CSS selector
        return page.locator(locator_str)

    async def _get_element_position(
        self,
        page: Page,
        locator_str: str,
    ) -> dict[str, int] | None:
        """Get element bounding box for cinematography."""
        try:
            locator = self._resolve_locator(page, locator_str)
            box = await locator.bounding_box(timeout=3000)
            if box:
                return {
                    "x": int(box["x"]),
                    "y": int(box["y"]),
                    "width": int(box["width"]),
                    "height": int(box["height"]),
                }
        except Exception as e:
            logger.debug(f"Could not get position for {locator_str}: {e}")
        return None


# =============================================================================
# Factory Function
# =============================================================================


async def execute_shots(
    shot_plan: ShotPlan,
    site_model: SiteModel,
    job_id: str,
    cookies: list[dict[str, Any]] | None = None,
) -> tuple[list[Shot], ElementPositions, list[tuple[int, int]]]:
    """Execute all shots in a plan.

    Convenience function for shot execution.

    Args:
        shot_plan: Planned shots
        site_model: Site model for locator lookup
        job_id: Job ID
        cookies: Authentication cookies

    Returns:
        Tuple of (shots, element positions, cursor positions)
    """
    executor = ShotExecutor()
    return await executor.execute_all(shot_plan, site_model, job_id, cookies)
