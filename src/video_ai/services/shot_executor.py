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

from playwright.async_api import Locator, Page

from video_ai.config import get_settings
from video_ai.models.shot import (
    ActionResult,
    CapturedFrame,
    CinematographyEffect,
    Shot,
    ShotAction,
    ShotActionType,
)
from video_ai.models.site_model import (
    ActionType,
    PlannedAction,
    PlannedShot,
    ShotPlan,
    SiteElement,
    SiteModel,
)
from video_ai.services.browser_service import BrowserService, get_browser_service
from video_ai.services.cdp_service import CDPService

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

        # Debug: Log planned shot sequences
        planned_sequences = [s.sequence for s in shot_plan.shots]
        logger.info(f"📊 Planned shot sequences: {planned_sequences}")

        executed_shots: list[Shot] = []
        all_element_positions: ElementPositions = {}
        all_cursor_positions: list[tuple[int, int]] = []

        browser = await self.browser_service

        async with browser.new_page(cookies=cookies) as page:
            for planned_shot in shot_plan.shots:
                try:
                    # Only navigate at start of shot if the FIRST action is an explicit navigate
                    # This prevents resetting navigation state from previous shots
                    # (e.g., if shot 2 clicked on "Cursos" and navigated to /cursos,
                    # shot 3 should NOT navigate back to the homepage)
                    first_action = planned_shot.actions[0] if planned_shot.actions else None
                    if first_action and first_action.type == ActionType.NAVIGATE:
                        target_url = first_action.value
                        if target_url and not self._is_same_page(page.url, target_url):
                            await browser.navigate(page, target_url)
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
                    logger.debug(f"✅ Shot {planned_shot.sequence} executed successfully")
                except Exception as e:
                    logger.error(f"❌ Shot {planned_shot.sequence} execution failed: {e}")
                    # Still create a placeholder shot so sequencing stays aligned
                    from video_ai.models.shot import Shot
                    placeholder_shot = Shot(
                        sequence=planned_shot.sequence,
                        description=planned_shot.description,
                        url=planned_shot.page_url,
                        duration_ms=planned_shot.duration_ms,
                        error=str(e),
                    )
                    placeholder_shot.mark_failed(str(e))
                    executed_shots.append(placeholder_shot)

        # Debug: Log executed shot sequences
        executed_sequences = [s.sequence for s in executed_shots]
        logger.info(f"📊 Executed shot sequences: {executed_sequences}")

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

        P0 Fixes implemented:
        - Fix 1: Track action success/failure
        - Fix 2: Record cursor positions at action time
        - Fix 3: Record element bounds for auto-zoom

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

        # Convert planned actions to ShotActions (P0 Fix 1: validate element IDs first)
        shot_actions = []
        valid_action_count = 0
        for action in planned_shot.actions:
            shot_action = self._convert_action(action, site_model)
            if shot_action:
                shot_actions.append(shot_action)
                if action.element_id:
                    # Check if element actually exists
                    if site_model.get_element(action.element_id):
                        valid_action_count += 1
                    else:
                        logger.warning(f"⚠️ Element not found: {action.element_id}")
                else:
                    # Non-element actions (scroll, wait) are valid
                    valid_action_count += 1

        # Build cinematography effects (will be enhanced by auto-zoom)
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

            # Execute actions with P0 tracking (cursor, zoom targets, success/failure)
            action_results = await self._execute_actions_with_p0_tracking(
                page=page,
                shot=shot,
                planned_actions=planned_shot.actions,
                site_model=site_model,
                element_positions=element_positions,
                cursor_positions=cursor_positions,
            )

            # Wait for frame capture to complete
            await capture_task

            # Update shot with action results (P0 Fix 1)
            shot.actions_executed = sum(1 for r in action_results if r.success)
            shot.actions_failed = sum(1 for r in action_results if not r.success)

            shot.mark_captured(frames)

            logger.info(
                f"✅ Shot {shot.sequence}: {len(frames)} frames, "
                f"{shot.actions_executed}/{len(action_results)} actions succeeded"
            )

            # Log warning if all actions failed (step label should be hidden)
            if shot.all_actions_failed:
                logger.warning(
                    f"⚠️ Shot {shot.sequence} had all actions fail - step label will be hidden"
                )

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

    async def _execute_actions_with_p0_tracking(
        self,
        page: Page,
        shot: Shot,
        planned_actions: list[PlannedAction],
        site_model: SiteModel,
        element_positions: ElementPositions,
        cursor_positions: list[tuple[int, int]],
    ) -> list[ActionResult]:
        """Execute actions with P0 tracking for cursor, zoom, and success/failure.

        P0 Fix 1: Track action success/failure with ActionResult
        P0 Fix 2: Record cursor positions at action time for visualization
        P0 Fix 3: Record element bounds for auto-zoom
        SYNC FIX: Pace actions across shot duration for proper timing

        Args:
            page: Playwright page
            shot: Shot model to update with cursor/zoom data
            planned_actions: List of planned actions
            site_model: Site model for locator lookup
            element_positions: Dict to populate with element positions
            cursor_positions: List to populate with cursor positions

        Returns:
            List of ActionResult for each action
        """
        results: list[ActionResult] = []
        shot_start_time = asyncio.get_event_loop().time()

        # SYNC FIX: Calculate action pacing to spread actions across shot duration
        # Count non-wait actions (wait actions already have their own timing)
        active_actions = [a for a in planned_actions if a.type != ActionType.WAIT]
        num_active_actions = len(active_actions)

        # Reserve 15% at start and end for visual breathing room
        usable_duration_ms = shot.duration_ms * 0.7
        start_delay_ms = shot.duration_ms * 0.15

        # Calculate interval between actions
        if num_active_actions > 1:
            action_interval_ms = usable_duration_ms / (num_active_actions - 1)
        else:
            action_interval_ms = 0

        active_action_index = 0

        for i, action in enumerate(planned_actions):
            # SYNC FIX: Wait until the scheduled time for this action
            if action.type != ActionType.WAIT:
                # Calculate when this action should execute
                target_time_ms = start_delay_ms + (active_action_index * action_interval_ms)
                current_time = asyncio.get_event_loop().time()
                elapsed_ms = (current_time - shot_start_time) * 1000

                # Wait if we're ahead of schedule
                if elapsed_ms < target_time_ms:
                    wait_time_s = (target_time_ms - elapsed_ms) / 1000
                    await asyncio.sleep(wait_time_s)

                active_action_index += 1

            # Calculate timestamp relative to shot start (after any waiting)
            current_time = asyncio.get_event_loop().time()
            timestamp_ms = int((current_time - shot_start_time) * 1000)

            result = ActionResult(timestamp_ms=timestamp_ms)

            try:
                # Get element position for cursor and zoom tracking
                element_bounds = None
                if action.element_id:
                    element = site_model.get_element(action.element_id)
                    if element:
                        # Priority 1: Re-find element by pattern (role/name) and get fresh bounds
                        # This is the correct approach since backend_node_id is stale after navigation
                        element_bounds, _ = await self._get_fresh_bounds_by_pattern(page, element)

                        # Priority 2: Fall back to Playwright locator
                        if not element_bounds:
                            element_bounds = await self._get_element_position(page, element.locator)

                        if element_bounds:
                            element_positions[action.element_id] = element_bounds

                            # P0 Fix 2: Record cursor position
                            center_x = element_bounds["x"] + element_bounds["width"] // 2
                            center_y = element_bounds["y"] + element_bounds["height"] // 2
                            cursor_positions.append((center_x, center_y))
                            result.cursor_position = (center_x, center_y)
                            result.element_bounds = element_bounds

                            # Record in shot's cursor timeline
                            shot.add_cursor_position(
                                timestamp_ms=timestamp_ms,
                                x=center_x,
                                y=center_y,
                                action_type=action.type.value,
                            )

                            # P0 Fix 3: Record auto-zoom target for element-based actions
                            if action.type in [ActionType.CLICK, ActionType.TYPE, ActionType.HOVER]:
                                shot.add_zoom_target(
                                    timestamp_ms=timestamp_ms,
                                    bounds=element_bounds,
                                    action_type=action.type.value,
                                    duration_ms=action.duration_ms,
                                )
                        else:
                            logger.warning(f"⚠️ Could not get bounds for element: {action.element_id}")
                    else:
                        # P0 Fix 1: Element not found - mark action as failed
                        logger.warning(f"⚠️ Element not found in registry: {action.element_id}")
                        result.success = False
                        result.error = f"Element not found: {action.element_id}"
                        results.append(result)
                        continue

                # Execute the action
                success = await self._execute_action_with_result(page, action, site_model)

                result.success = success
                if not success:
                    result.error = "Action execution failed"

            except Exception as e:
                logger.warning(f"⚠️ Action failed ({action.type}): {e}")
                result.success = False
                result.error = str(e)

            results.append(result)

            # Update the corresponding ShotAction with result
            if i < len(shot.actions):
                shot.actions[i].result = result

        return results

    async def _execute_action_with_result(
        self,
        page: Page,
        action: PlannedAction,
        site_model: SiteModel,
    ) -> bool:
        """Execute a single action and return success/failure.

        Execution priority:
        1. Re-find element by pattern (role/name) → fresh CDP coordinates
        2. Playwright locator (fallback) - may hit strict mode violations

        NOTE: We don't use cached backend_node_id or bounding_box because
        they're only valid for a single page load. After navigation, they're stale.

        Args:
            page: Playwright page
            action: Planned action to execute
            site_model: Site model for locator lookup

        Returns:
            True if action succeeded, False otherwise
        """
        try:
            element = None
            if action.element_id:
                element = site_model.get_element(action.element_id)
                if not element:
                    logger.warning(f"Element not found: {action.element_id}")
                    return False

            # Priority 1: Re-find element by pattern and execute with fresh CDP bounds
            if element:
                bounds, fresh_backend_node_id = await self._get_fresh_bounds_by_pattern(page, element)
                if bounds and fresh_backend_node_id:
                    result = await self._execute_with_fresh_cdp(page, action, bounds, fresh_backend_node_id)
                    if result:
                        return True
                    logger.debug(f"Fresh CDP execution failed for {element.id}, trying locator")

            # Priority 2: Playwright locator fallback
            return await self._execute_with_locator(page, action, element)

        except Exception as e:
            logger.warning(f"Action execution failed: {e}")
            return False

    async def _execute_with_fresh_cdp(
        self,
        page: Page,
        action: PlannedAction,
        bounds: dict[str, int],
        backend_node_id: int,
    ) -> bool:
        """Execute action using freshly-extracted CDP bounds and backend_node_id."""
        cdp = CDPService(page)
        await cdp.connect()

        try:
            x = bounds["x"] + bounds["width"] // 2
            y = bounds["y"] + bounds["height"] // 2

            if action.type == ActionType.CLICK:
                # Scroll into view if needed
                viewport_height = settings.playwright_viewport_height
                if y < 0 or y > viewport_height:
                    scroll_to = max(0, y - viewport_height // 2)
                    await page.evaluate(f"window.scrollTo(0, {scroll_to})")
                    await asyncio.sleep(0.2)
                    # Get fresh bounds after scroll
                    new_bounds = await cdp.get_element_bounds(backend_node_id)
                    if new_bounds:
                        y = int(new_bounds[1] + new_bounds[3] / 2)

                await cdp.click_at_coordinates(x, y)
                await asyncio.sleep(action.duration_ms / 1000)
                return True

            elif action.type == ActionType.TYPE:
                if action.value:
                    await cdp.click_at_coordinates(x, y)
                    await asyncio.sleep(0.1)
                    await cdp.type_text(action.value)
                    await asyncio.sleep(action.duration_ms / 1000)
                    return True
                return False

            elif action.type == ActionType.HOVER:
                await page.mouse.move(x, y)
                await asyncio.sleep(action.duration_ms / 1000)
                return True

            elif action.type == ActionType.SCROLL:
                return await self._execute_scroll(page, action)

            elif action.type == ActionType.WAIT:
                await asyncio.sleep(action.duration_ms / 1000)
                return True

            elif action.type == ActionType.NAVIGATE:
                return await self._execute_navigate(page, action)

            return False

        except Exception as e:
            logger.debug(f"Fresh CDP execution failed: {e}")
            return False
        finally:
            await cdp.disconnect()

    async def _execute_with_cdp_coordinates(
        self,
        page: Page,
        action: PlannedAction,
        element: SiteElement,
    ) -> bool:
        """Execute action using pre-computed CDP bounding box coordinates.

        This is the fastest and most reliable method - no locator resolution needed.
        """
        if not element.bounding_box:
            return False

        cdp = CDPService(page)
        await cdp.connect()

        try:
            x, y = element.bounding_box.center()
            x, y = int(x), int(y)

            if action.type == ActionType.CLICK:
                # Scroll element into view if needed
                viewport_height = settings.playwright_viewport_height
                if y < 0 or y > viewport_height:
                    scroll_to = y - viewport_height // 2
                    await page.evaluate(f"window.scrollTo(0, {scroll_to})")
                    await asyncio.sleep(0.2)
                    # Recalculate y after scroll
                    y = int(element.bounding_box.y + element.bounding_box.height / 2) - scroll_to

                await cdp.click_at_coordinates(x, y)
                await asyncio.sleep(action.duration_ms / 1000)
                return True

            elif action.type == ActionType.TYPE:
                if action.value:
                    await cdp.click_at_coordinates(x, y)
                    await asyncio.sleep(0.1)
                    await cdp.type_text(action.value)
                    await asyncio.sleep(action.duration_ms / 1000)
                    return True
                return False

            elif action.type == ActionType.HOVER:
                await page.mouse.move(x, y)
                await asyncio.sleep(action.duration_ms / 1000)
                return True

            elif action.type == ActionType.SCROLL:
                return await self._execute_scroll(page, action)

            elif action.type == ActionType.WAIT:
                await asyncio.sleep(action.duration_ms / 1000)
                return True

            elif action.type == ActionType.NAVIGATE:
                return await self._execute_navigate(page, action)

            return False

        except Exception as e:
            logger.debug(f"CDP coordinates execution failed: {e}")
            return False
        finally:
            await cdp.disconnect()

    async def _execute_with_cdp_element(
        self,
        page: Page,
        action: PlannedAction,
        element: SiteElement,
    ) -> bool:
        """Execute action using CDP backend_node_id with fresh bounds lookup."""
        if not element.backend_node_id:
            return False

        cdp = CDPService(page)
        await cdp.connect()

        try:
            # Check if element is still valid (not stale)
            if not await cdp.is_element_valid(element.backend_node_id):
                logger.debug(f"Element {element.id} is stale, CDP execution skipped")
                return False

            if action.type == ActionType.CLICK:
                await cdp.click_element(element.backend_node_id)
                await asyncio.sleep(action.duration_ms / 1000)
                return True

            elif action.type == ActionType.TYPE:
                if action.value:
                    # Click to focus, then type
                    await cdp.click_element(element.backend_node_id)
                    await asyncio.sleep(0.1)
                    await cdp.type_text(action.value)
                    await asyncio.sleep(action.duration_ms / 1000)
                    return True
                return False

            elif action.type == ActionType.HOVER:
                # Get fresh bounds and move mouse there
                bounds = await cdp.get_element_bounds(element.backend_node_id)
                if bounds:
                    x = int(bounds[0] + bounds[2] / 2)
                    y = int(bounds[1] + bounds[3] / 2)
                    await page.mouse.move(x, y)
                    await asyncio.sleep(action.duration_ms / 1000)
                    return True
                return False

            elif action.type == ActionType.SCROLL:
                return await self._execute_scroll(page, action)

            elif action.type == ActionType.WAIT:
                await asyncio.sleep(action.duration_ms / 1000)
                return True

            elif action.type == ActionType.NAVIGATE:
                return await self._execute_navigate(page, action)

            return False

        except Exception as e:
            logger.debug(f"CDP element execution failed: {e}")
            return False
        finally:
            await cdp.disconnect()

    async def _execute_with_locator(
        self,
        page: Page,
        action: PlannedAction,
        element: SiteElement | None,
    ) -> bool:
        """Execute action using Playwright locator (fallback method)."""
        locator = None
        if element:
            locator = self._resolve_locator(page, element.locator)

        if action.type == ActionType.CLICK:
            if locator:
                await locator.click(timeout=10000)
                await asyncio.sleep(action.duration_ms / 1000)
                return True
            return False

        elif action.type == ActionType.TYPE:
            if locator and action.value:
                await locator.fill("")  # Clear first
                await locator.press_sequentially(action.value, delay=50)
                await asyncio.sleep(action.duration_ms / 1000)
                return True
            return False

        elif action.type == ActionType.SCROLL:
            return await self._execute_scroll(page, action)

        elif action.type == ActionType.HOVER:
            if locator:
                await locator.hover(timeout=10000)
                await asyncio.sleep(action.duration_ms / 1000)
                return True
            return False

        elif action.type == ActionType.WAIT:
            await asyncio.sleep(action.duration_ms / 1000)
            return True

        elif action.type == ActionType.NAVIGATE:
            return await self._execute_navigate(page, action)

        return False

    def _is_same_page(self, current_url: str, target_url: str) -> bool:
        """Check if current URL is effectively the same as target URL.

        Handles trailing slashes, query params, and fragments.
        """
        from urllib.parse import urlparse

        current = urlparse(current_url)
        target = urlparse(target_url)

        # Compare netloc (domain) and path (ignoring trailing slashes)
        current_path = current.path.rstrip("/") or "/"
        target_path = target.path.rstrip("/") or "/"

        return (
            current.netloc == target.netloc
            and current_path == target_path
        )

    async def _execute_scroll(self, page: Page, action: PlannedAction) -> bool:
        """Execute scroll action."""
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
        return True

    async def _execute_navigate(self, page: Page, action: PlannedAction) -> bool:
        """Execute navigate action.

        Skips navigation if we're already on the target page to avoid
        resetting state (e.g., after clicking a nav link in previous shot).
        """
        if action.value:
            # Skip if we're already on this page
            if self._is_same_page(page.url, action.value):
                logger.debug(f"Skipping redundant navigation to {action.value} (already on page)")
                return True

            await page.goto(action.value, wait_until="domcontentloaded")
            await asyncio.sleep(action.duration_ms / 1000)
            return True
        return False

    async def _execute_action(
        self,
        page: Page,
        action: PlannedAction,
        site_model: SiteModel,
    ) -> None:
        """Execute a single action (legacy method, delegates to _execute_action_with_result)."""
        await self._execute_action_with_result(page, action, site_model)

    def _resolve_locator(self, page: Page, locator_str: str) -> Locator:
        """Convert locator string to Playwright Locator.

        Handles: get_by_role('button', name='Submit')
        Also handles names with quotes inside by using a more robust parser.
        """
        if locator_str.startswith("get_by_role("):
            try:
                # Extract the arguments portion
                args_start = locator_str.index("(") + 1
                args_end = locator_str.rindex(")")
                args_str = locator_str[args_start:args_end]

                # Parse role (first argument) - find first quoted string
                role_match = re.match(r"['\"](\w+)['\"]", args_str.strip())
                if role_match:
                    role = role_match.group(1)

                    # Check for name argument - more robust parsing
                    # Find "name='" or 'name="' and then find matching closing quote
                    name_idx = args_str.find("name='")
                    quote_char = "'"
                    if name_idx == -1:
                        name_idx = args_str.find('name="')
                        quote_char = '"'

                    if name_idx != -1:
                        # Find the value after name='
                        value_start = name_idx + 6  # len("name='")
                        # Find matching closing quote (not escaped)
                        value_end = len(args_str) - 1  # Should end with closing quote

                        if args_str[value_end] == quote_char:
                            name = args_str[value_start:value_end]
                            # Handle escaped quotes
                            name = name.replace("\\'", "'").replace('\\"', '"')
                            return page.get_by_role(role, name=name)

                    # No name argument, just role
                    return page.get_by_role(role)
            except Exception as e:
                logger.warning(f"Failed to parse get_by_role locator: {e}")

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

    async def _get_fresh_cdp_bounds(
        self,
        page: Page,
        backend_node_id: int,
    ) -> dict[str, int] | None:
        """Get fresh element bounds from CDP using backend_node_id.

        NOTE: backend_node_id is only valid for a single page load.
        This will fail if the page was navigated since extraction.
        Use _get_fresh_bounds_by_pattern for cross-navigation scenarios.
        """
        cdp = CDPService(page)
        try:
            await cdp.connect()
            bounds = await cdp.get_element_bounds(backend_node_id)
            if bounds:
                x, y, w, h = bounds
                if w > 0 and h > 0:
                    return {
                        "x": int(x),
                        "y": int(y),
                        "width": int(w),
                        "height": int(h),
                    }
        except Exception as e:
            logger.debug(f"Could not get fresh CDP bounds for backend_node_id={backend_node_id}: {e}")
        finally:
            await cdp.disconnect()
        return None

    async def _get_fresh_bounds_by_pattern(
        self,
        page: Page,
        element: SiteElement,
    ) -> tuple[dict[str, int] | None, int | None]:
        """Re-find element on current page using role/name pattern and get fresh bounds.

        This is the correct approach for cross-navigation scenarios where
        backend_node_id from analysis time is stale.

        Returns:
            Tuple of (bounds_dict, fresh_backend_node_id) or (None, None)
        """
        cdp = CDPService(page)
        try:
            await cdp.connect()

            # Extract current page elements
            cdp_elements = await cdp.extract_elements_parallel()

            # Find matching element by role and name
            target_role = element.role.value.lower() if element.role else ""
            target_name = element.name.lower() if element.name else ""

            for cdp_el in cdp_elements:
                el_role = (cdp_el.role or "").lower()
                el_name = (cdp_el.name or "").lower()

                # Match by role and name (with some flexibility)
                if el_role == target_role and el_name == target_name:
                    if cdp_el.bounds:
                        x, y, w, h = cdp_el.bounds
                        if w > 0 and h > 0:
                            bounds = {
                                "x": int(x),
                                "y": int(y),
                                "width": int(w),
                                "height": int(h),
                            }
                            return bounds, cdp_el.backend_node_id

            # If exact match fails, try partial name match
            for cdp_el in cdp_elements:
                el_role = (cdp_el.role or "").lower()
                el_name = (cdp_el.name or "").lower()

                if el_role == target_role and target_name and target_name in el_name:
                    if cdp_el.bounds:
                        x, y, w, h = cdp_el.bounds
                        if w > 0 and h > 0:
                            bounds = {
                                "x": int(x),
                                "y": int(y),
                                "width": int(w),
                                "height": int(h),
                            }
                            logger.debug(f"Partial match: '{element.name}' → '{cdp_el.name}'")
                            return bounds, cdp_el.backend_node_id

        except Exception as e:
            logger.debug(f"Could not re-find element {element.id} by pattern: {e}")
        finally:
            await cdp.disconnect()

        return None, None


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
