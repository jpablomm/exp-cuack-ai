"""Overlay service for rendering text and graphics on video frames.

Uses Playwright to render HTML/CSS templates as images, then composites
them onto video frames using Pillow.
"""

import asyncio
import logging
import tempfile
from datetime import datetime
from io import BytesIO
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape
from PIL import Image

from video_ai.config import get_settings
from video_ai.models.overlay import (
    Overlay,
    OverlayPosition,
    OverlayStyle,
    OverlayType,
    ShotOverlays,
    VideoOverlays,
)
from video_ai.models.shot import CapturedFrame, Shot, ShotType
from video_ai.services.browser_service import get_browser_service

logger = logging.getLogger(__name__)
settings = get_settings()


class OverlayService:
    """Service for applying visual overlays to video frames.

    Renders HTML/CSS templates via Playwright and composites them onto
    frames using Pillow for transparency support.
    """

    def __init__(self, template_dir: str | Path | None = None):
        """Initialize overlay service.

        Args:
            template_dir: Directory containing HTML/CSS templates.
                         Defaults to video_ai/templates/
        """
        if template_dir:
            self.template_dir = Path(template_dir)
        else:
            self.template_dir = Path(__file__).parent.parent / "templates"

        self.jinja_env = Environment(
            loader=FileSystemLoader(str(self.template_dir)),
            autoescape=select_autoescape(["html", "xml"]),
        )

        self._browser = None
        self._temp_dir = Path(tempfile.mkdtemp(prefix="overlay_"))

    async def _get_browser(self):
        """Get browser instance for rendering."""
        if self._browser is None:
            self._browser = await get_browser_service()
        return self._browser

    # ==================== Main API ====================

    async def apply_overlays(
        self,
        shots: list[Shot],
        video_overlays: VideoOverlays,
    ) -> list[Shot]:
        """Apply all overlays to shots.

        Args:
            shots: List of shots with captured frames
            video_overlays: Complete overlay configuration

        Returns:
            Shots with overlays applied to frames
        """
        if not shots:
            return shots

        logger.info(
            f"Applying overlays to {len(shots)} shots "
            f"(intro={video_overlays.intro is not None}, "
            f"outro={video_overlays.outro is not None}, "
            f"step_labels={video_overlays.show_step_numbers})"
        )

        # Apply intro card (creates new frames at beginning)
        if video_overlays.intro:
            shots = await self._apply_intro(shots, video_overlays.intro)

        # Apply per-shot overlays
        for shot_config in video_overlays.shot_overlays:
            shot = next(
                (s for s in shots if s.sequence == shot_config.shot_sequence),
                None,
            )
            if shot:
                await self._apply_shot_overlays(shot, shot_config)

        # Auto-generate step labels if enabled
        if video_overlays.show_step_numbers:
            await self._apply_step_labels(shots, video_overlays.default_style)

        # Apply progress bar if enabled
        if video_overlays.show_progress_bar:
            await self._apply_progress_bar(shots, video_overlays.default_style)

        # Apply outro card (creates new frames at end)
        if video_overlays.outro:
            shots = await self._apply_outro(shots, video_overlays.outro)

        return shots

    # ==================== Overlay Renderers ====================

    async def render_title_card(
        self,
        title: str,
        subtitle: str | None = None,
        style: OverlayStyle | None = None,
    ) -> Image.Image:
        """Render a full-screen title card.

        Args:
            title: Main title text
            subtitle: Optional subtitle
            style: Style options

        Returns:
            PIL Image (RGB)
        """
        style = style or OverlayStyle()
        css_vars = style.to_css_vars()

        html = self.jinja_env.get_template("title_card.html").render(
            title=title,
            subtitle=subtitle,
            style=css_vars,
            logo_url=css_vars.get("logo_url"),
            width=settings.video_width,
            height=settings.video_height,
        )

        return await self._render_html_to_image(html, transparent=False)

    async def render_step_label(
        self,
        step_number: int,
        description: str,
        position: OverlayPosition = OverlayPosition.TOP_LEFT,
        style: OverlayStyle | None = None,
    ) -> Image.Image:
        """Render a step label overlay.

        Args:
            step_number: Step number (1, 2, 3...)
            description: Step description text
            position: Where to place the label
            style: Style options

        Returns:
            Transparent PNG overlay
        """
        style = style or OverlayStyle()

        html = self.jinja_env.get_template("step_label.html").render(
            step_number=step_number,
            description=description,
            position=position.value,
            style=style.to_css_vars(),
            width=settings.video_width,
            height=settings.video_height,
        )

        return await self._render_html_to_image(html, transparent=True)

    async def render_lower_third(
        self,
        title: str,
        subtitle: str | None = None,
        style: OverlayStyle | None = None,
    ) -> Image.Image:
        """Render a lower-third info bar.

        Args:
            title: Main text
            subtitle: Secondary text
            style: Style options

        Returns:
            Transparent PNG overlay
        """
        style = style or OverlayStyle()

        html = self.jinja_env.get_template("lower_third.html").render(
            title=title,
            subtitle=subtitle,
            style=style.to_css_vars(),
            width=settings.video_width,
            height=settings.video_height,
        )

        return await self._render_html_to_image(html, transparent=True)

    async def render_side_panel(
        self,
        title: str,
        bullets: list[str],
        position: OverlayPosition = OverlayPosition.RIGHT_PANEL,
        style: OverlayStyle | None = None,
    ) -> Image.Image:
        """Render a side panel with bullet points.

        Args:
            title: Panel title
            bullets: List of bullet points
            position: LEFT_PANEL or RIGHT_PANEL
            style: Style options

        Returns:
            Image with panel (for compositing)
        """
        style = style or OverlayStyle()

        html = self.jinja_env.get_template("side_panel.html").render(
            title=title,
            bullets=bullets,
            position=position.value,
            style=style.to_css_vars(),
            width=settings.video_width,
            height=settings.video_height,
        )

        return await self._render_html_to_image(html, transparent=True)

    async def render_caption(
        self,
        text: str,
        style: OverlayStyle | None = None,
    ) -> Image.Image:
        """Render a caption/subtitle.

        Args:
            text: Caption text
            style: Style options

        Returns:
            Transparent PNG overlay
        """
        style = style or OverlayStyle()

        html = self.jinja_env.get_template("caption.html").render(
            text=text,
            style=style.to_css_vars(),
            width=settings.video_width,
            height=settings.video_height,
        )

        return await self._render_html_to_image(html, transparent=True)

    async def render_callout(
        self,
        text: str,
        target_x: int,
        target_y: int,
        style: OverlayStyle | None = None,
    ) -> Image.Image:
        """Render a callout with arrow pointing to target.

        Args:
            text: Callout text
            target_x: X coordinate to point to
            target_y: Y coordinate to point to
            style: Style options

        Returns:
            Transparent PNG overlay with arrow
        """
        style = style or OverlayStyle()

        html = self.jinja_env.get_template("callout.html").render(
            text=text,
            target_x=target_x,
            target_y=target_y,
            style=style.to_css_vars(),
            width=settings.video_width,
            height=settings.video_height,
        )

        return await self._render_html_to_image(html, transparent=True)

    async def render_progress_bar(
        self,
        progress: float,
        style: OverlayStyle | None = None,
    ) -> Image.Image:
        """Render a progress bar overlay.

        Args:
            progress: Progress value (0.0 to 1.0)
            style: Style options

        Returns:
            Transparent PNG overlay
        """
        style = style or OverlayStyle()

        html = self.jinja_env.get_template("progress_bar.html").render(
            progress=progress,
            style=style.to_css_vars(),
            width=settings.video_width,
            height=settings.video_height,
        )

        return await self._render_html_to_image(html, transparent=True)

    async def render_outro_card(
        self,
        title: str,
        subtitle: str | None = None,
        style: OverlayStyle | None = None,
    ) -> Image.Image:
        """Render a full-screen outro card.

        Args:
            title: Main title text
            subtitle: Optional subtitle
            style: Style options

        Returns:
            PIL Image (RGB)
        """
        style = style or OverlayStyle()
        css_vars = style.to_css_vars()

        html = self.jinja_env.get_template("outro_card.html").render(
            title=title,
            subtitle=subtitle,
            style=css_vars,
            logo_url=css_vars.get("logo_url"),
            width=settings.video_width,
            height=settings.video_height,
        )

        return await self._render_html_to_image(html, transparent=False)

    # ==================== Rendering Helpers ====================

    async def _render_html_to_image(
        self,
        html: str,
        transparent: bool = True,
    ) -> Image.Image:
        """Render HTML to a PIL Image.

        Args:
            html: HTML content to render
            transparent: Whether to preserve transparency

        Returns:
            PIL Image (RGBA if transparent, RGB otherwise)
        """
        browser = await self._get_browser()

        async with browser.new_page() as page:
            await page.set_viewport_size({
                "width": settings.video_width,
                "height": settings.video_height,
            })
            await page.set_content(html)

            # Wait for fonts to load
            try:
                await page.wait_for_load_state("networkidle", timeout=5000)
            except Exception:
                # networkidle may timeout on simple pages, that's OK
                pass

            # Additional wait for font rendering
            await asyncio.sleep(0.1)

            # Screenshot with or without transparency
            screenshot = await page.screenshot(
                type="png",
                omit_background=transparent,
            )

        img = Image.open(BytesIO(screenshot))

        if transparent:
            return img.convert("RGBA")
        else:
            return img.convert("RGB")

    async def _render_html_to_frames(
        self,
        html: str,
        duration_frames: int,
        transparent: bool = False,
    ) -> list[Image.Image]:
        """Render HTML to multiple frames (for animations).

        For static content, duplicates the same image.

        Args:
            html: HTML content
            duration_frames: Number of frames to generate
            transparent: Whether to preserve transparency

        Returns:
            List of PIL Images
        """
        image = await self._render_html_to_image(html, transparent=transparent)
        return [image.copy() for _ in range(duration_frames)]

    # ==================== Application Helpers ====================

    async def _apply_intro(
        self,
        shots: list[Shot],
        intro: Overlay,
    ) -> list[Shot]:
        """Apply intro title card at beginning of video.

        Args:
            shots: List of shots
            intro: Intro overlay configuration

        Returns:
            Shots with intro prepended
        """
        logger.info("Rendering intro title card")

        # Render title card
        image = await self.render_title_card(
            title=intro.title or "Demo Video",
            subtitle=intro.subtitle,
            style=intro.style,
        )

        # Create frames (3 seconds at current FPS)
        duration_frames = settings.video_fps * 3
        frames = []

        intro_dir = self._temp_dir / "intro"
        intro_dir.mkdir(exist_ok=True)

        for i in range(duration_frames):
            frame_path = intro_dir / f"frame_{i:05d}.png"
            image.save(frame_path)

            frame = CapturedFrame(
                shot_sequence=0,
                frame_number=i,
                image_path=str(frame_path),
                timestamp_ms=int(i * (1000 / settings.video_fps)),
                viewport_width=settings.video_width,
                viewport_height=settings.video_height,
            )
            frames.append(frame)

        # Create intro shot as synthetic (sequence=0, won't be stored in DB)
        intro_shot = Shot(
            sequence=0,
            shot_type=ShotType.TITLE_CARD,
            description="Introduction",
            url="",
            duration_ms=duration_frames * (1000 // settings.video_fps),
            frames=frames,
            is_captured=True,
            capture_completed_at=datetime.utcnow(),
        )

        # NOTE: Do NOT increment existing shot sequences!
        # Content shots keep their original sequences (1-N) which match DB records.
        # Synthetic shots (intro) use sequence=0 and are filtered out during
        # narration and audio phases.

        # Prepend intro shot
        shots.insert(0, intro_shot)

        logger.info(f"Added intro title card with {len(frames)} frames (synthetic, sequence=0)")
        return shots

    async def _apply_outro(
        self,
        shots: list[Shot],
        outro: Overlay,
    ) -> list[Shot]:
        """Apply outro card at end of video.

        Args:
            shots: List of shots
            outro: Outro overlay configuration

        Returns:
            Shots with outro appended
        """
        logger.info("Rendering outro card")

        # Render outro card
        image = await self.render_outro_card(
            title=outro.title or "Thanks for watching!",
            subtitle=outro.subtitle,
            style=outro.style,
        )

        # Create frames (3 seconds)
        duration_frames = settings.video_fps * 3
        frames = []

        outro_dir = self._temp_dir / "outro"
        outro_dir.mkdir(exist_ok=True)

        next_sequence = max(s.sequence for s in shots) + 1 if shots else 1

        for i in range(duration_frames):
            frame_path = outro_dir / f"frame_{i:05d}.png"
            image.save(frame_path)

            frame = CapturedFrame(
                shot_sequence=next_sequence,
                frame_number=i,
                image_path=str(frame_path),
                timestamp_ms=int(i * (1000 / settings.video_fps)),
                viewport_width=settings.video_width,
                viewport_height=settings.video_height,
            )
            frames.append(frame)

        # Create outro shot as synthetic (won't be stored in DB or get narration)
        outro_shot = Shot(
            sequence=next_sequence,
            shot_type=ShotType.TITLE_CARD,
            description="Outro",
            url="",
            duration_ms=duration_frames * (1000 // settings.video_fps),
            frames=frames,
            is_captured=True,
            capture_completed_at=datetime.utcnow(),
        )

        shots.append(outro_shot)

        logger.info(f"Added outro title card with {len(frames)} frames (synthetic)")
        return shots

    async def _apply_shot_overlays(
        self,
        shot: Shot,
        config: ShotOverlays,
    ) -> None:
        """Apply overlays to a single shot's frames.

        Args:
            shot: Shot to apply overlays to
            config: Overlay configuration for this shot
        """
        for overlay in config.overlays:
            await self._apply_overlay_to_frames(shot, overlay)

    async def _apply_overlay_to_frames(
        self,
        shot: Shot,
        overlay: Overlay,
    ) -> None:
        """Apply a single overlay to relevant frames in a shot.

        Args:
            shot: Shot containing frames
            overlay: Overlay to apply
        """
        if not shot.frames:
            return

        # Determine frame range
        start = overlay.start_frame
        end = overlay.end_frame if overlay.end_frame is not None else len(shot.frames)
        end = min(end, len(shot.frames))

        if start >= end:
            return

        # Render the overlay once
        overlay_image = await self._render_overlay(overlay)

        loop = asyncio.get_event_loop()

        for i in range(start, end):
            frame = shot.frames[i]

            # Calculate fade alpha
            alpha = self._calculate_fade_alpha(
                frame_index=i - start,
                total_frames=end - start,
                fade_in=overlay.fade_in_frames,
                fade_out=overlay.fade_out_frames,
            )

            # Composite overlay onto frame
            await loop.run_in_executor(
                None,
                self._composite_overlay,
                frame.image_path,
                overlay_image,
                alpha,
            )

    async def _render_overlay(self, overlay: Overlay) -> Image.Image:
        """Render an overlay based on its type.

        Args:
            overlay: Overlay configuration

        Returns:
            Rendered overlay image (RGBA)
        """
        match overlay.type:
            case OverlayType.STEP_LABEL:
                return await self.render_step_label(
                    step_number=overlay.step_number or 1,
                    description=overlay.title or "",
                    position=overlay.position,
                    style=overlay.style,
                )
            case OverlayType.LOWER_THIRD:
                return await self.render_lower_third(
                    title=overlay.title or "",
                    subtitle=overlay.subtitle,
                    style=overlay.style,
                )
            case OverlayType.SIDE_PANEL:
                return await self.render_side_panel(
                    title=overlay.title or "",
                    bullets=overlay.bullets or [],
                    position=overlay.position,
                    style=overlay.style,
                )
            case OverlayType.CAPTION:
                return await self.render_caption(
                    text=overlay.body or overlay.title or "",
                    style=overlay.style,
                )
            case OverlayType.CALLOUT:
                pos = overlay.target_position or {"x": 960, "y": 540}
                return await self.render_callout(
                    text=overlay.title or "",
                    target_x=pos.get("x", 960),
                    target_y=pos.get("y", 540),
                    style=overlay.style,
                )
            case OverlayType.PROGRESS_BAR:
                return await self.render_progress_bar(
                    progress=0.5,  # Will be calculated per-frame
                    style=overlay.style,
                )
            case _:
                raise ValueError(f"Unknown overlay type: {overlay.type}")

    def _composite_overlay(
        self,
        frame_path: str,
        overlay: Image.Image,
        alpha: float = 1.0,
    ) -> None:
        """Composite overlay onto frame image.

        Args:
            frame_path: Path to frame image file
            overlay: Overlay image (RGBA)
            alpha: Opacity (0.0 to 1.0)
        """
        frame = Image.open(frame_path).convert("RGBA")

        # Adjust overlay alpha if needed
        if alpha < 1.0:
            overlay = overlay.copy()
            r, g, b, a = overlay.split()
            a = a.point(lambda x: int(x * alpha))
            overlay = Image.merge("RGBA", (r, g, b, a))

        # Composite
        frame = Image.alpha_composite(frame, overlay)

        # Save back as RGB (for video encoding)
        frame.convert("RGB").save(frame_path)

    def _calculate_fade_alpha(
        self,
        frame_index: int,
        total_frames: int,
        fade_in: int,
        fade_out: int,
    ) -> float:
        """Calculate alpha value for fade in/out effect.

        Args:
            frame_index: Current frame index (0-based within overlay range)
            total_frames: Total frames the overlay is shown
            fade_in: Number of fade-in frames
            fade_out: Number of fade-out frames

        Returns:
            Alpha value (0.0 to 1.0)
        """
        if total_frames == 0:
            return 1.0

        # Fade in
        if fade_in > 0 and frame_index < fade_in:
            return (frame_index + 1) / fade_in

        # Fade out
        if fade_out > 0 and frame_index >= total_frames - fade_out:
            frames_from_end = total_frames - frame_index
            return frames_from_end / fade_out

        return 1.0

    async def _apply_step_labels(
        self,
        shots: list[Shot],
        style: OverlayStyle,
    ) -> None:
        """Auto-apply step labels to all content shots.

        P0 Fix 1: Skips shots where all actions failed - these shots don't
        represent actual progress and showing step labels would be misleading.

        Skips intro/outro shots (those with empty descriptions).

        Args:
            shots: List of shots
            style: Default style to use
        """
        step_number = 0
        applied_count = 0
        skipped_count = 0

        for shot in shots:
            # Skip intro/outro (empty description)
            if not shot.description or shot.description in ["Introduction", "Outro"]:
                continue

            step_number += 1

            if not shot.frames:
                continue

            # P0 Fix 1: Skip step label if all actions failed
            # This prevents showing "Click the button" when nothing happened
            if shot.all_actions_failed:
                logger.warning(
                    f"⚠️ Skipping step label for shot {shot.sequence}: "
                    f"all {shot.actions_failed} actions failed"
                )
                skipped_count += 1
                continue

            # Show step label for first 2 seconds (or entire shot if shorter)
            label_frames = min(settings.video_fps * 2, len(shot.frames))

            overlay = Overlay(
                type=OverlayType.STEP_LABEL,
                position=OverlayPosition.TOP_LEFT,
                step_number=step_number,
                title=shot.description,
                start_frame=0,
                end_frame=label_frames,
                fade_in_frames=10,
                fade_out_frames=10,
                style=style,
            )

            await self._apply_overlay_to_frames(shot, overlay)
            applied_count += 1

        logger.info(
            f"Applied step labels to {applied_count} shots "
            f"(skipped {skipped_count} with failed actions)"
        )

    async def _apply_progress_bar(
        self,
        shots: list[Shot],
        style: OverlayStyle,
    ) -> None:
        """Apply progress bar to all frames.

        Args:
            shots: List of shots
            style: Default style
        """
        total_frames = sum(len(s.frames) for s in shots)
        if total_frames == 0:
            return

        current_frame = 0
        loop = asyncio.get_event_loop()

        for shot in shots:
            for frame in shot.frames:
                progress = current_frame / total_frames
                overlay = await self.render_progress_bar(progress, style)

                await loop.run_in_executor(
                    None,
                    self._composite_overlay,
                    frame.image_path,
                    overlay,
                    1.0,
                )

                current_frame += 1

        logger.info(f"Applied progress bar to {total_frames} frames")


# Global overlay service instance
_overlay_service: OverlayService | None = None


async def get_overlay_service() -> OverlayService:
    """Get or create the global overlay service instance."""
    global _overlay_service
    if _overlay_service is None:
        _overlay_service = OverlayService()
    return _overlay_service
