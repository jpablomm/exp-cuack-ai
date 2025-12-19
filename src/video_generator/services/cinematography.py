"""Cinematography service for visual effects."""

import asyncio
import logging
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter

from video_generator.config import get_settings
from video_generator.models.shot import Shot, CinematographyEffect, CapturedFrame

logger = logging.getLogger(__name__)
settings = get_settings()


class CinematographyService:
    """Service for applying cinematography effects to frames."""

    def __init__(
        self,
        zoom_factor: float | None = None,
        highlight_color: tuple[int, int, int] = (255, 215, 0),  # Gold
        highlight_width: int = 3,
    ):
        """Initialize cinematography service.

        Args:
            zoom_factor: Default zoom factor
            highlight_color: RGB color for highlights
            highlight_width: Border width for highlights
        """
        self.zoom_factor = zoom_factor or settings.zoom_factor
        self.highlight_color = highlight_color
        self.highlight_width = highlight_width

    async def apply_effects(
        self,
        shot: Shot,
        element_positions: dict[str, dict[str, int]] | None = None,
    ) -> list[CapturedFrame]:
        """Apply cinematography effects to all frames in a shot.

        P0 Fixes:
        - Fix 2: Uses cursor_timeline from shot for real cursor positions
        - Fix 3: Uses auto_zoom_targets from shot for action-based zooming

        Args:
            shot: Shot with frames and effects configuration
            element_positions: Dict mapping selectors to {x, y, width, height}

        Returns:
            Updated frames with effects applied
        """
        if not shot.frames:
            return shot.frames

        logger.info(f"Applying effects to shot {shot.sequence}: {len(shot.frames)} frames")

        # P0 Fix 3: Apply auto-zoom to frames based on action timing
        if shot.auto_zoom_targets:
            await self._apply_auto_zoom(shot)

        # Apply configured effects (highlight selectors, etc.)
        if shot.effects:
            tasks = []
            for frame in shot.frames:
                task = self._apply_frame_effects(
                    frame=frame,
                    effects=shot.effects,
                    element_positions=element_positions,
                )
                tasks.append(task)
            await asyncio.gather(*tasks)

        # P0 Fix 2: Apply cursor animation based on real action positions
        if shot.cursor_timeline:
            await self._apply_cursor_from_timeline(shot)

        return shot.frames

    async def _apply_auto_zoom(self, shot: Shot) -> None:
        """Apply auto-zoom effects based on action timing.

        P0 Fix 3: Automatically zoom to elements during click/type/hover actions.
        This ensures the viewer's attention is drawn to where the action is happening.

        Args:
            shot: Shot with auto_zoom_targets populated from action execution
        """
        if not shot.frames or not shot.auto_zoom_targets:
            return

        frame_duration_ms = 1000 / settings.video_fps
        zoom_applied = 0

        for zoom_target in shot.auto_zoom_targets:
            # Find frames that fall within this action's duration
            action_start_ms = zoom_target["timestamp_ms"]
            action_duration_ms = zoom_target.get("duration_ms", 1000)
            action_end_ms = action_start_ms + action_duration_ms
            bounds = zoom_target["bounds"]

            for frame in shot.frames:
                frame_time_ms = frame.timestamp_ms
                if action_start_ms <= frame_time_ms <= action_end_ms:
                    # Apply zoom centered on this element
                    await self._apply_zoom_to_frame(
                        frame=frame,
                        zoom_factor=1.5,
                        target_pos=bounds,
                    )
                    zoom_applied += 1

        if zoom_applied > 0:
            logger.debug(f"Applied auto-zoom to {zoom_applied} frames in shot {shot.sequence}")

    async def _apply_zoom_to_frame(
        self,
        frame: CapturedFrame,
        zoom_factor: float,
        target_pos: dict[str, int],
    ) -> None:
        """Apply zoom effect to a single frame.

        Args:
            frame: Frame to zoom
            zoom_factor: Zoom magnification
            target_pos: Target element bounds to center zoom on
        """
        image_path = Path(frame.image_path)
        if not image_path.exists():
            return

        loop = asyncio.get_event_loop()
        img = await loop.run_in_executor(None, Image.open, image_path)
        img = await self._apply_zoom(img, zoom_factor, target_pos)
        await loop.run_in_executor(None, img.save, image_path)

    async def _apply_cursor_from_timeline(self, shot: Shot) -> None:
        """Apply cursor animation based on recorded action positions.

        P0 Fix 2: Uses the actual cursor positions recorded during action
        execution, not hardcoded start/end positions.

        Args:
            shot: Shot with cursor_timeline populated from action execution
        """
        if not shot.frames or not shot.cursor_timeline:
            return

        # Get cursor image
        cursor = await self._get_cursor_image()
        loop = asyncio.get_event_loop()

        frame_duration_ms = 1000 / settings.video_fps

        # Build a mapping of timestamp -> cursor position
        # For frames between cursor positions, interpolate
        cursor_positions = shot.cursor_timeline

        for frame in shot.frames:
            frame_time_ms = frame.timestamp_ms

            # Find the cursor position closest to this frame's time
            cursor_pos = self._interpolate_cursor_position(
                cursor_positions, frame_time_ms
            )

            if cursor_pos:
                # Apply cursor with click ripple if this is an action frame
                is_click = any(
                    abs(cp["timestamp_ms"] - frame_time_ms) < 100
                    and cp["action_type"] == "click"
                    for cp in cursor_positions
                )

                await loop.run_in_executor(
                    None,
                    self._overlay_cursor_with_ripple if is_click else self._overlay_cursor,
                    frame.image_path,
                    cursor,
                    cursor_pos,
                )

    def _interpolate_cursor_position(
        self,
        cursor_timeline: list[dict],
        frame_time_ms: int,
    ) -> tuple[int, int] | None:
        """Interpolate cursor position for a given frame time.

        Args:
            cursor_timeline: List of {timestamp_ms, x, y, action_type}
            frame_time_ms: Frame timestamp in ms

        Returns:
            (x, y) cursor position or None
        """
        if not cursor_timeline:
            return None

        # Find positions before and after this frame time
        before = None
        after = None

        for pos in cursor_timeline:
            if pos["timestamp_ms"] <= frame_time_ms:
                before = pos
            if pos["timestamp_ms"] >= frame_time_ms and after is None:
                after = pos
                break

        if before is None and after is None:
            return None
        if before is None:
            return (after["x"], after["y"])
        if after is None:
            return (before["x"], before["y"])
        if before == after:
            return (before["x"], before["y"])

        # Linear interpolation between before and after
        t_range = after["timestamp_ms"] - before["timestamp_ms"]
        if t_range == 0:
            return (before["x"], before["y"])

        t = (frame_time_ms - before["timestamp_ms"]) / t_range
        x = int(before["x"] + (after["x"] - before["x"]) * t)
        y = int(before["y"] + (after["y"] - before["y"]) * t)

        return (x, y)

    def _overlay_cursor_with_ripple(
        self,
        frame_path: str,
        cursor: Image.Image,
        position: tuple[int, int],
    ) -> None:
        """Overlay cursor with click ripple effect.

        P0 Fix 2: Shows a visual ripple when clicking to make the action
        more visible to viewers.

        Args:
            frame_path: Path to frame image
            cursor: Cursor image
            position: Cursor position (x, y)
        """
        img = Image.open(frame_path).convert("RGBA")
        draw = ImageDraw.Draw(img)

        # Draw ripple circles
        ripple_color = (66, 133, 244, 100)  # Semi-transparent blue
        for radius in [30, 20, 10]:
            x, y = position
            draw.ellipse(
                [x - radius, y - radius, x + radius, y + radius],
                outline=ripple_color,
                width=2,
            )

        # Add cursor
        cursor_rgba = cursor.convert("RGBA")
        img.paste(cursor_rgba, position, cursor_rgba)

        img.convert("RGB").save(frame_path)

    async def _apply_frame_effects(
        self,
        frame: CapturedFrame,
        effects: CinematographyEffect,
        element_positions: dict[str, dict[str, int]] | None = None,
    ) -> None:
        """Apply effects to a single frame.

        Args:
            frame: Frame to modify
            effects: Effects to apply
            element_positions: Element position lookup
        """
        image_path = Path(frame.image_path)

        if not image_path.exists():
            logger.warning(f"Frame not found: {image_path}")
            return

        # Load image
        loop = asyncio.get_event_loop()
        img = await loop.run_in_executor(None, Image.open, image_path)

        # Apply zoom
        if effects.zoom and effects.zoom > 1.0:
            target_pos = None
            if effects.zoom_target_selector and element_positions:
                target_pos = element_positions.get(effects.zoom_target_selector)

            img = await self._apply_zoom(img, effects.zoom, target_pos)

        # Apply highlights
        if effects.highlight_selectors and element_positions:
            for selector in effects.highlight_selectors:
                pos = element_positions.get(selector)
                if pos:
                    img = await self._apply_highlight(img, pos)

        # Save modified image
        await loop.run_in_executor(None, img.save, image_path)

    async def _apply_zoom(
        self,
        img: Image.Image,
        zoom_factor: float,
        target_pos: dict[str, int] | None = None,
    ) -> Image.Image:
        """Apply zoom effect to image.

        Args:
            img: PIL Image
            zoom_factor: Zoom magnification (1.0 = no zoom)
            target_pos: Target element position to center zoom

        Returns:
            Zoomed image
        """
        loop = asyncio.get_event_loop()

        def zoom():
            width, height = img.size

            # Calculate zoom region
            new_width = int(width / zoom_factor)
            new_height = int(height / zoom_factor)

            # Center on target element if provided
            if target_pos:
                center_x = target_pos["x"] + target_pos["width"] // 2
                center_y = target_pos["y"] + target_pos["height"] // 2
            else:
                center_x = width // 2
                center_y = height // 2

            # Calculate crop box
            left = max(0, center_x - new_width // 2)
            top = max(0, center_y - new_height // 2)
            right = min(width, left + new_width)
            bottom = min(height, top + new_height)

            # Adjust if we hit bounds
            if right - left < new_width:
                left = max(0, right - new_width)
            if bottom - top < new_height:
                top = max(0, bottom - new_height)

            # Crop and resize
            cropped = img.crop((left, top, right, bottom))
            return cropped.resize((width, height), Image.Resampling.LANCZOS)

        return await loop.run_in_executor(None, zoom)

    async def _apply_highlight(
        self,
        img: Image.Image,
        pos: dict[str, int],
    ) -> Image.Image:
        """Apply highlight effect to an element.

        Args:
            img: PIL Image
            pos: Element position {x, y, width, height}

        Returns:
            Image with highlight
        """
        loop = asyncio.get_event_loop()

        def highlight():
            # Create a copy to draw on
            img_copy = img.copy()
            draw = ImageDraw.Draw(img_copy)

            # Draw rounded rectangle around element
            x, y = pos["x"], pos["y"]
            w, h = pos["width"], pos["height"]

            # Add padding
            padding = 5
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(img.width, x + w + padding)
            y2 = min(img.height, y + h + padding)

            # Draw border
            draw.rectangle(
                [x1, y1, x2, y2],
                outline=self.highlight_color,
                width=self.highlight_width,
            )

            # Add subtle glow effect
            # Create mask for glow
            mask = Image.new("L", img.size, 0)
            mask_draw = ImageDraw.Draw(mask)
            mask_draw.rectangle(
                [x1 - 10, y1 - 10, x2 + 10, y2 + 10],
                fill=50,
            )
            mask = mask.filter(ImageFilter.GaussianBlur(radius=10))

            # Apply glow
            glow = Image.new("RGB", img.size, self.highlight_color)
            img_copy = Image.composite(glow, img_copy, mask)

            return img_copy

        return await loop.run_in_executor(None, highlight)

    async def add_cursor_animation(
        self,
        frames: list[CapturedFrame],
        start_pos: tuple[int, int],
        end_pos: tuple[int, int],
        cursor_image: str | None = None,
    ) -> list[CapturedFrame]:
        """Add animated cursor movement across frames.

        Args:
            frames: List of frames
            start_pos: Starting cursor position (x, y)
            end_pos: Ending cursor position (x, y)
            cursor_image: Path to custom cursor image

        Returns:
            Frames with cursor overlay
        """
        if not frames:
            return frames

        num_frames = len(frames)

        # Calculate cursor positions for each frame (linear interpolation)
        positions = []
        for i in range(num_frames):
            t = i / max(1, num_frames - 1)
            x = int(start_pos[0] + (end_pos[0] - start_pos[0]) * t)
            y = int(start_pos[1] + (end_pos[1] - start_pos[1]) * t)
            positions.append((x, y))

        # Load cursor image or create default
        cursor = await self._get_cursor_image(cursor_image)

        loop = asyncio.get_event_loop()

        for frame, pos in zip(frames, positions):
            await loop.run_in_executor(
                None,
                self._overlay_cursor,
                frame.image_path,
                cursor,
                pos,
            )

        return frames

    async def _get_cursor_image(self, cursor_path: str | None = None) -> Image.Image:
        """Get or create cursor image.

        Args:
            cursor_path: Optional path to cursor image

        Returns:
            Cursor PIL Image
        """
        if cursor_path and Path(cursor_path).exists():
            return Image.open(cursor_path)

        # Create default cursor
        cursor = Image.new("RGBA", (20, 24), (0, 0, 0, 0))
        draw = ImageDraw.Draw(cursor)

        # Draw arrow cursor
        points = [(0, 0), (0, 20), (5, 15), (8, 23), (11, 22), (8, 14), (14, 14)]
        draw.polygon(points, fill=(0, 0, 0, 255), outline=(255, 255, 255, 255))

        return cursor

    def _overlay_cursor(
        self,
        frame_path: str,
        cursor: Image.Image,
        position: tuple[int, int],
    ) -> None:
        """Overlay cursor on a frame.

        Args:
            frame_path: Path to frame image
            cursor: Cursor image
            position: Cursor position (x, y)
        """
        img = Image.open(frame_path).convert("RGBA")
        cursor_rgba = cursor.convert("RGBA")

        # Paste cursor at position
        img.paste(cursor_rgba, position, cursor_rgba)

        # Save back
        img.convert("RGB").save(frame_path)

    async def apply_fade(
        self,
        frames: list[CapturedFrame],
        fade_in_frames: int = 5,
        fade_out_frames: int = 5,
    ) -> list[CapturedFrame]:
        """Apply fade in/out effect to frames.

        Args:
            frames: List of frames
            fade_in_frames: Number of fade-in frames
            fade_out_frames: Number of fade-out frames

        Returns:
            Frames with fade effect
        """
        if not frames:
            return frames

        loop = asyncio.get_event_loop()

        # Fade in
        for i in range(min(fade_in_frames, len(frames))):
            alpha = (i + 1) / fade_in_frames
            await loop.run_in_executor(
                None,
                self._apply_alpha,
                frames[i].image_path,
                alpha,
            )

        # Fade out
        for i in range(min(fade_out_frames, len(frames))):
            idx = len(frames) - 1 - i
            alpha = (i + 1) / fade_out_frames
            await loop.run_in_executor(
                None,
                self._apply_alpha,
                frames[idx].image_path,
                alpha,
            )

        return frames

    def _apply_alpha(self, frame_path: str, alpha: float) -> None:
        """Apply alpha transparency to frame.

        Args:
            frame_path: Path to frame
            alpha: Alpha value (0.0 to 1.0)
        """
        img = Image.open(frame_path)

        # Create black background
        black = Image.new("RGB", img.size, (0, 0, 0))

        # Blend
        blended = Image.blend(black, img, alpha)
        blended.save(frame_path)
