# Overlay Implementation Plan for neatix-video

This document outlines the implementation plan for adding text overlays, side panels, title cards, and other visual enhancements to make generated videos more compelling.

## Executive Summary

**Goal**: Transform screenshot-only videos into professional demo videos with text overlays, step labels, captions, intro/outro slides, and side panels.

**Approach**: Create an `OverlayService` that uses Playwright to render HTML/CSS templates as images, integrated into the existing LangGraph workflow.

**Why Playwright for overlays?**
- Already in the stack (no new dependencies)
- Full CSS styling (gradients, shadows, custom fonts, animations)
- Easy to iterate on designs (just edit HTML/CSS templates)
- Consistent with existing frame capture approach

---

## Architecture Overview

### Current Pipeline
```
plan_shots → capture_frames → add_cinematography → generate_narration → synthesize_audio → render_video
```

### Enhanced Pipeline
```
plan_shots → capture_frames → add_cinematography → APPLY_OVERLAYS → generate_narration → synthesize_audio → render_video
                                                        ↓
                                              ┌─────────────────────────┐
                                              │    OverlayService       │
                                              ├─────────────────────────┤
                                              │ • Title cards (intro)   │
                                              │ • Step labels           │
                                              │ • Lower thirds          │
                                              │ • Side panels           │
                                              │ • Captions/subtitles    │
                                              │ • Outro slides          │
                                              │ • Progress indicators   │
                                              └─────────────────────────┘
```

---

## New Components

### 1. Data Models (`models/overlay.py`)

```python
from enum import Enum
from pydantic import BaseModel, Field

class OverlayType(str, Enum):
    """Types of overlays that can be applied."""
    TITLE_CARD = "title_card"           # Full-screen intro slide
    STEP_LABEL = "step_label"           # "Step 1: Click Settings"
    LOWER_THIRD = "lower_third"         # Bottom info bar
    SIDE_PANEL = "side_panel"           # Split-screen with text
    CAPTION = "caption"                 # Subtitle-style text
    CALLOUT = "callout"                 # Arrow pointing to element
    OUTRO_CARD = "outro_card"           # Full-screen ending slide
    PROGRESS_BAR = "progress_bar"       # Video progress indicator

class OverlayPosition(str, Enum):
    """Position of overlay on frame."""
    TOP_LEFT = "top_left"
    TOP_CENTER = "top_center"
    TOP_RIGHT = "top_right"
    CENTER = "center"
    BOTTOM_LEFT = "bottom_left"
    BOTTOM_CENTER = "bottom_center"
    BOTTOM_RIGHT = "bottom_right"
    LEFT_PANEL = "left_panel"           # 30% left side panel
    RIGHT_PANEL = "right_panel"         # 30% right side panel
    FULL_SCREEN = "full_screen"         # Covers entire frame

class OverlayStyle(BaseModel):
    """Styling options for overlays."""
    background_color: str = Field(default="rgba(0, 0, 0, 0.8)")
    text_color: str = Field(default="#FFFFFF")
    accent_color: str = Field(default="#3B82F6")  # Blue-500
    font_family: str = Field(default="Inter, system-ui, sans-serif")
    font_size: int = Field(default=24)
    padding: int = Field(default=20)
    border_radius: int = Field(default=8)
    animation: str | None = Field(default=None)  # fade_in, slide_up, etc.

class Overlay(BaseModel):
    """A single overlay to apply to frames."""
    type: OverlayType
    position: OverlayPosition = Field(default=OverlayPosition.BOTTOM_CENTER)

    # Content
    title: str | None = Field(default=None)
    subtitle: str | None = Field(default=None)
    body: str | None = Field(default=None)
    step_number: int | None = Field(default=None)
    bullets: list[str] | None = Field(default=None)

    # Timing (which frames to apply to)
    start_frame: int = Field(default=0)
    end_frame: int | None = Field(default=None)  # None = until end of shot
    fade_in_frames: int = Field(default=5)
    fade_out_frames: int = Field(default=5)

    # Styling
    style: OverlayStyle = Field(default_factory=OverlayStyle)

    # For callouts - element to point to
    target_selector: str | None = Field(default=None)
    target_position: dict[str, int] | None = Field(default=None)  # {x, y, width, height}

class ShotOverlays(BaseModel):
    """Overlays configuration for a shot."""
    shot_sequence: int
    overlays: list[Overlay] = Field(default_factory=list)

class VideoOverlays(BaseModel):
    """Complete overlay configuration for a video."""
    job_id: str
    intro: Overlay | None = Field(default=None)       # Title card
    outro: Overlay | None = Field(default=None)       # Ending card
    shot_overlays: list[ShotOverlays] = Field(default_factory=list)
    show_progress_bar: bool = Field(default=False)
    show_step_numbers: bool = Field(default=True)
```

### 2. Overlay Service (`services/overlay_service.py`)

```python
"""Overlay service for rendering text and graphics on video frames."""

import asyncio
import logging
from pathlib import Path
from typing import Any
from io import BytesIO

from PIL import Image
from jinja2 import Environment, FileSystemLoader

from video_generator.config import get_settings
from video_generator.models.overlay import (
    Overlay, OverlayType, OverlayPosition, VideoOverlays, ShotOverlays
)
from video_generator.models.shot import Shot, CapturedFrame
from video_generator.services.browser_service import get_browser_service

logger = logging.getLogger(__name__)
settings = get_settings()


class OverlayService:
    """Service for applying visual overlays to video frames."""

    def __init__(self, template_dir: str | None = None):
        """Initialize overlay service.

        Args:
            template_dir: Directory containing HTML/CSS templates
        """
        self.template_dir = Path(template_dir or Path(__file__).parent.parent / "templates")
        self.jinja_env = Environment(
            loader=FileSystemLoader(str(self.template_dir)),
            autoescape=True,
        )
        self._browser = None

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
            video_overlays: Overlay configuration

        Returns:
            Shots with overlays applied to frames
        """
        logger.info(f"Applying overlays to {len(shots)} shots")

        # Apply intro card (creates new frames at beginning)
        if video_overlays.intro:
            shots = await self._apply_intro(shots, video_overlays.intro)

        # Apply per-shot overlays
        for shot_config in video_overlays.shot_overlays:
            shot = next((s for s in shots if s.sequence == shot_config.shot_sequence), None)
            if shot:
                await self._apply_shot_overlays(shot, shot_config)

        # Auto-generate step labels if enabled
        if video_overlays.show_step_numbers:
            await self._apply_step_labels(shots)

        # Apply progress bar if enabled
        if video_overlays.show_progress_bar:
            await self._apply_progress_bar(shots)

        # Apply outro card (creates new frames at end)
        if video_overlays.outro:
            shots = await self._apply_outro(shots, video_overlays.outro)

        return shots

    # ==================== Overlay Types ====================

    async def render_title_card(
        self,
        title: str,
        subtitle: str | None = None,
        style: dict[str, Any] | None = None,
    ) -> list[Image.Image]:
        """Render a full-screen title card.

        Args:
            title: Main title text
            subtitle: Optional subtitle
            style: Style overrides

        Returns:
            List of frames (multiple for animation)
        """
        html = self.jinja_env.get_template("title_card.html").render(
            title=title,
            subtitle=subtitle,
            style=style or {},
            width=settings.video_width,
            height=settings.video_height,
        )

        return await self._render_html_to_frames(html, duration_frames=90)  # 3 seconds at 30fps

    async def render_step_label(
        self,
        step_number: int,
        description: str,
        position: OverlayPosition = OverlayPosition.TOP_LEFT,
        style: dict[str, Any] | None = None,
    ) -> Image.Image:
        """Render a step label overlay.

        Args:
            step_number: Step number (1, 2, 3...)
            description: Step description
            position: Where to place the label
            style: Style overrides

        Returns:
            Transparent PNG overlay
        """
        html = self.jinja_env.get_template("step_label.html").render(
            step_number=step_number,
            description=description,
            position=position.value,
            style=style or {},
            width=settings.video_width,
            height=settings.video_height,
        )

        return await self._render_html_to_image(html)

    async def render_lower_third(
        self,
        title: str,
        subtitle: str | None = None,
        style: dict[str, Any] | None = None,
    ) -> Image.Image:
        """Render a lower-third info bar.

        Args:
            title: Main text
            subtitle: Secondary text
            style: Style overrides

        Returns:
            Transparent PNG overlay
        """
        html = self.jinja_env.get_template("lower_third.html").render(
            title=title,
            subtitle=subtitle,
            style=style or {},
            width=settings.video_width,
            height=settings.video_height,
        )

        return await self._render_html_to_image(html)

    async def render_side_panel(
        self,
        title: str,
        bullets: list[str],
        position: OverlayPosition = OverlayPosition.RIGHT_PANEL,
        style: dict[str, Any] | None = None,
    ) -> Image.Image:
        """Render a side panel with bullet points.

        Args:
            title: Panel title
            bullets: List of bullet points
            position: LEFT_PANEL or RIGHT_PANEL
            style: Style overrides

        Returns:
            Image with panel (to be composited)
        """
        html = self.jinja_env.get_template("side_panel.html").render(
            title=title,
            bullets=bullets,
            position=position.value,
            style=style or {},
            width=settings.video_width,
            height=settings.video_height,
        )

        return await self._render_html_to_image(html)

    async def render_caption(
        self,
        text: str,
        style: dict[str, Any] | None = None,
    ) -> Image.Image:
        """Render a caption/subtitle.

        Args:
            text: Caption text
            style: Style overrides

        Returns:
            Transparent PNG overlay
        """
        html = self.jinja_env.get_template("caption.html").render(
            text=text,
            style=style or {},
            width=settings.video_width,
            height=settings.video_height,
        )

        return await self._render_html_to_image(html)

    async def render_callout(
        self,
        text: str,
        target_x: int,
        target_y: int,
        style: dict[str, Any] | None = None,
    ) -> Image.Image:
        """Render a callout with arrow pointing to target.

        Args:
            text: Callout text
            target_x: X coordinate to point to
            target_y: Y coordinate to point to
            style: Style overrides

        Returns:
            Transparent PNG overlay with arrow
        """
        html = self.jinja_env.get_template("callout.html").render(
            text=text,
            target_x=target_x,
            target_y=target_y,
            style=style or {},
            width=settings.video_width,
            height=settings.video_height,
        )

        return await self._render_html_to_image(html)

    async def render_progress_bar(
        self,
        progress: float,  # 0.0 to 1.0
        style: dict[str, Any] | None = None,
    ) -> Image.Image:
        """Render a progress bar overlay.

        Args:
            progress: Progress value (0.0 to 1.0)
            style: Style overrides

        Returns:
            Transparent PNG overlay
        """
        html = self.jinja_env.get_template("progress_bar.html").render(
            progress=progress,
            style=style or {},
            width=settings.video_width,
            height=settings.video_height,
        )

        return await self._render_html_to_image(html)

    # ==================== Rendering Helpers ====================

    async def _render_html_to_image(self, html: str) -> Image.Image:
        """Render HTML to a PIL Image.

        Args:
            html: HTML content to render

        Returns:
            PIL Image (RGBA for transparency)
        """
        browser = await self._get_browser()

        async with browser.new_page() as page:
            await page.set_viewport_size({
                "width": settings.video_width,
                "height": settings.video_height,
            })
            await page.set_content(html)

            # Wait for fonts to load
            await page.wait_for_load_state("networkidle")

            # Screenshot with transparency
            screenshot = await page.screenshot(type="png", omit_background=True)

        return Image.open(BytesIO(screenshot)).convert("RGBA")

    async def _render_html_to_frames(
        self,
        html: str,
        duration_frames: int,
    ) -> list[Image.Image]:
        """Render HTML to multiple frames (for animations).

        Args:
            html: HTML content
            duration_frames: Number of frames to generate

        Returns:
            List of PIL Images
        """
        # For static content, just duplicate the same image
        image = await self._render_html_to_image(html)
        return [image.copy() for _ in range(duration_frames)]

    # ==================== Application Helpers ====================

    async def _apply_intro(
        self,
        shots: list[Shot],
        intro: Overlay,
    ) -> list[Shot]:
        """Apply intro title card."""
        # Render title card frames
        frames = await self.render_title_card(
            title=intro.title or "Demo Video",
            subtitle=intro.subtitle,
            style=intro.style.model_dump() if intro.style else None,
        )

        # Create intro shot
        intro_shot = Shot(
            sequence=0,
            description="Introduction",
            url="",
            duration_ms=len(frames) * (1000 // settings.video_fps),
        )

        # Save frames and create CapturedFrame objects
        # ... (implementation details)

        # Insert at beginning
        for shot in shots:
            shot.sequence += 1
        shots.insert(0, intro_shot)

        return shots

    async def _apply_shot_overlays(
        self,
        shot: Shot,
        config: ShotOverlays,
    ) -> None:
        """Apply overlays to a single shot's frames."""
        for overlay in config.overlays:
            await self._apply_overlay_to_frames(shot, overlay)

    async def _apply_overlay_to_frames(
        self,
        shot: Shot,
        overlay: Overlay,
    ) -> None:
        """Apply a single overlay to relevant frames in a shot."""
        # Determine frame range
        start = overlay.start_frame
        end = overlay.end_frame or len(shot.frames)

        # Render the overlay once
        overlay_image = await self._render_overlay(overlay)

        loop = asyncio.get_event_loop()

        for i, frame in enumerate(shot.frames[start:end], start=start):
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
        """Render an overlay based on its type."""
        match overlay.type:
            case OverlayType.STEP_LABEL:
                return await self.render_step_label(
                    step_number=overlay.step_number or 1,
                    description=overlay.title or "",
                    position=overlay.position,
                )
            case OverlayType.LOWER_THIRD:
                return await self.render_lower_third(
                    title=overlay.title or "",
                    subtitle=overlay.subtitle,
                )
            case OverlayType.SIDE_PANEL:
                return await self.render_side_panel(
                    title=overlay.title or "",
                    bullets=overlay.bullets or [],
                    position=overlay.position,
                )
            case OverlayType.CAPTION:
                return await self.render_caption(text=overlay.body or "")
            case OverlayType.CALLOUT:
                pos = overlay.target_position or {"x": 0, "y": 0}
                return await self.render_callout(
                    text=overlay.title or "",
                    target_x=pos["x"],
                    target_y=pos["y"],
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
            frame_path: Path to frame image
            overlay: Overlay image (RGBA)
            alpha: Opacity (0.0 to 1.0)
        """
        frame = Image.open(frame_path).convert("RGBA")

        # Adjust overlay alpha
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
        """Calculate alpha value for fade in/out effect."""
        if frame_index < fade_in:
            return (frame_index + 1) / fade_in
        elif frame_index >= total_frames - fade_out:
            frames_from_end = total_frames - frame_index
            return frames_from_end / fade_out
        return 1.0

    async def _apply_step_labels(self, shots: list[Shot]) -> None:
        """Auto-apply step labels to all shots."""
        for i, shot in enumerate(shots):
            if shot.description:  # Skip intro/outro
                overlay = Overlay(
                    type=OverlayType.STEP_LABEL,
                    position=OverlayPosition.TOP_LEFT,
                    step_number=i + 1,
                    title=shot.description,
                    start_frame=0,
                    end_frame=min(60, len(shot.frames)),  # Show for 2 seconds
                    fade_in_frames=10,
                    fade_out_frames=10,
                )
                await self._apply_overlay_to_frames(shot, overlay)

    async def _apply_progress_bar(self, shots: list[Shot]) -> None:
        """Apply progress bar to all frames."""
        total_frames = sum(len(s.frames) for s in shots)
        current_frame = 0

        for shot in shots:
            for frame in shot.frames:
                progress = current_frame / total_frames
                overlay = await self.render_progress_bar(progress)
                self._composite_overlay(frame.image_path, overlay)
                current_frame += 1

    async def _apply_outro(
        self,
        shots: list[Shot],
        outro: Overlay,
    ) -> list[Shot]:
        """Apply outro card at end."""
        # Similar to _apply_intro but at end
        # ... (implementation)
        return shots
```

### 3. HTML/CSS Templates (`templates/`)

#### `templates/title_card.html`
```html
<!DOCTYPE html>
<html>
<head>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            width: {{ width }}px;
            height: {{ height }}px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: {{ style.background_color | default('linear-gradient(135deg, #1e3a5f 0%, #0f172a 100%)') }};
            font-family: {{ style.font_family | default('Inter, system-ui, sans-serif') }};
            color: {{ style.text_color | default('#FFFFFF') }};
        }

        .container {
            text-align: center;
            padding: 60px;
        }

        .title {
            font-size: {{ style.title_size | default(72) }}px;
            font-weight: 700;
            margin-bottom: 24px;
            text-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        }

        .subtitle {
            font-size: {{ style.subtitle_size | default(32) }}px;
            font-weight: 400;
            opacity: 0.8;
        }

        .accent-line {
            width: 120px;
            height: 4px;
            background: {{ style.accent_color | default('#3B82F6') }};
            margin: 40px auto;
            border-radius: 2px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1 class="title">{{ title }}</h1>
        {% if subtitle %}
        <div class="accent-line"></div>
        <p class="subtitle">{{ subtitle }}</p>
        {% endif %}
    </div>
</body>
</html>
```

#### `templates/step_label.html`
```html
<!DOCTYPE html>
<html>
<head>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@500;600&display=swap');

        * { margin: 0; padding: 0; box-sizing: border-box; }

        body {
            width: {{ width }}px;
            height: {{ height }}px;
            background: transparent;
            font-family: Inter, system-ui, sans-serif;
        }

        .step-label {
            position: absolute;
            {{ 'top: 40px; left: 40px;' if position == 'top_left' else '' }}
            {{ 'top: 40px; right: 40px;' if position == 'top_right' else '' }}
            {{ 'bottom: 40px; left: 40px;' if position == 'bottom_left' else '' }}
            {{ 'bottom: 40px; right: 40px;' if position == 'bottom_right' else '' }}

            display: flex;
            align-items: center;
            gap: 16px;

            background: {{ style.background_color | default('rgba(0, 0, 0, 0.85)') }};
            padding: 16px 24px;
            border-radius: 12px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        }

        .step-number {
            width: 40px;
            height: 40px;
            background: {{ style.accent_color | default('#3B82F6') }};
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 18px;
            font-weight: 600;
            color: white;
        }

        .step-text {
            font-size: 20px;
            font-weight: 500;
            color: {{ style.text_color | default('#FFFFFF') }};
            max-width: 400px;
        }
    </style>
</head>
<body>
    <div class="step-label">
        <div class="step-number">{{ step_number }}</div>
        <div class="step-text">{{ description }}</div>
    </div>
</body>
</html>
```

#### `templates/lower_third.html`
```html
<!DOCTYPE html>
<html>
<head>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap');

        * { margin: 0; padding: 0; box-sizing: border-box; }

        body {
            width: {{ width }}px;
            height: {{ height }}px;
            background: transparent;
            font-family: Inter, system-ui, sans-serif;
        }

        .lower-third {
            position: absolute;
            bottom: 80px;
            left: 60px;

            background: {{ style.background_color | default('rgba(0, 0, 0, 0.9)') }};
            padding: 20px 32px;
            border-radius: 8px;
            border-left: 4px solid {{ style.accent_color | default('#3B82F6') }};

            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
        }

        .title {
            font-size: 24px;
            font-weight: 600;
            color: {{ style.text_color | default('#FFFFFF') }};
            margin-bottom: 4px;
        }

        .subtitle {
            font-size: 16px;
            color: {{ style.text_color | default('#FFFFFF') }};
            opacity: 0.7;
        }
    </style>
</head>
<body>
    <div class="lower-third">
        <div class="title">{{ title }}</div>
        {% if subtitle %}
        <div class="subtitle">{{ subtitle }}</div>
        {% endif %}
    </div>
</body>
</html>
```

#### `templates/side_panel.html`
```html
<!DOCTYPE html>
<html>
<head>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

        * { margin: 0; padding: 0; box-sizing: border-box; }

        body {
            width: {{ width }}px;
            height: {{ height }}px;
            background: transparent;
            font-family: Inter, system-ui, sans-serif;
        }

        .side-panel {
            position: absolute;
            top: 0;
            {{ 'left: 0;' if position == 'left_panel' else 'right: 0;' }}
            width: 30%;
            height: 100%;

            background: {{ style.background_color | default('rgba(15, 23, 42, 0.95)') }};
            padding: 60px 40px;

            display: flex;
            flex-direction: column;
            justify-content: center;
        }

        .panel-title {
            font-size: 28px;
            font-weight: 600;
            color: {{ style.text_color | default('#FFFFFF') }};
            margin-bottom: 32px;
            padding-bottom: 16px;
            border-bottom: 2px solid {{ style.accent_color | default('#3B82F6') }};
        }

        .bullet-list {
            list-style: none;
        }

        .bullet-item {
            display: flex;
            align-items: flex-start;
            gap: 16px;
            margin-bottom: 20px;
            font-size: 18px;
            color: {{ style.text_color | default('#FFFFFF') }};
            opacity: 0.9;
        }

        .bullet-icon {
            width: 24px;
            height: 24px;
            background: {{ style.accent_color | default('#3B82F6') }};
            border-radius: 50%;
            flex-shrink: 0;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .bullet-icon::after {
            content: '✓';
            color: white;
            font-size: 14px;
        }
    </style>
</head>
<body>
    <div class="side-panel">
        <h2 class="panel-title">{{ title }}</h2>
        <ul class="bullet-list">
            {% for bullet in bullets %}
            <li class="bullet-item">
                <span class="bullet-icon"></span>
                <span>{{ bullet }}</span>
            </li>
            {% endfor %}
        </ul>
    </div>
</body>
</html>
```

#### `templates/caption.html`
```html
<!DOCTYPE html>
<html>
<head>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@500&display=swap');

        * { margin: 0; padding: 0; box-sizing: border-box; }

        body {
            width: {{ width }}px;
            height: {{ height }}px;
            background: transparent;
            font-family: Inter, system-ui, sans-serif;
        }

        .caption {
            position: absolute;
            bottom: 60px;
            left: 50%;
            transform: translateX(-50%);

            max-width: 80%;
            padding: 16px 32px;

            background: {{ style.background_color | default('rgba(0, 0, 0, 0.85)') }};
            border-radius: 8px;

            font-size: 22px;
            font-weight: 500;
            color: {{ style.text_color | default('#FFFFFF') }};
            text-align: center;
            line-height: 1.4;

            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        }
    </style>
</head>
<body>
    <div class="caption">{{ text }}</div>
</body>
</html>
```

#### `templates/progress_bar.html`
```html
<!DOCTYPE html>
<html>
<head>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }

        body {
            width: {{ width }}px;
            height: {{ height }}px;
            background: transparent;
        }

        .progress-container {
            position: absolute;
            bottom: 0;
            left: 0;
            right: 0;
            height: 4px;
            background: rgba(255, 255, 255, 0.2);
        }

        .progress-bar {
            height: 100%;
            width: {{ (progress * 100) | round(1) }}%;
            background: {{ style.accent_color | default('#3B82F6') }};
            transition: width 0.1s linear;
        }
    </style>
</head>
<body>
    <div class="progress-container">
        <div class="progress-bar"></div>
    </div>
</body>
</html>
```

### 4. Workflow Integration

Update `workflows/video_generation.py`:

```python
# Add to VideoGenerationState
class VideoGenerationState(TypedDict):
    # ... existing fields ...
    video_overlays: VideoOverlays | None  # NEW

# Add new node
workflow.add_node("apply_overlays", self._apply_overlays)

# Update edges
workflow.add_conditional_edges(
    "add_cinematography",  # Changed from going to generate_narration
    self._route_after_cinematography,
    {
        "overlays": "apply_overlays",  # NEW
        "error": "handle_error",
    },
)

workflow.add_conditional_edges(
    "apply_overlays",  # NEW
    self._route_after_overlays,
    {
        "narration": "generate_narration",
        "error": "handle_error",
    },
)

# New node implementation
@instrument_workflow("apply_overlays")
async def _apply_overlays(self, state: VideoGenerationState) -> VideoGenerationState:
    """Apply visual overlays to frames."""
    job = state["job"]
    job.current_step = "Adding visual overlays..."

    try:
        from video_generator.services.overlay_service import OverlayService

        overlay_service = OverlayService()

        # Build overlay config from job settings and AI-generated plan
        video_overlays = await self._plan_overlays(state)

        # Apply overlays
        shots = await overlay_service.apply_overlays(
            shots=state["shots"],
            video_overlays=video_overlays,
        )

        state["shots"] = shots
        state["video_overlays"] = video_overlays

    except Exception as e:
        logger.error(f"Overlay application failed: {e}")
        state["error"] = f"Overlay application failed: {e}"

    return state

async def _plan_overlays(self, state: VideoGenerationState) -> VideoOverlays:
    """Plan overlays based on job config and shot plan."""
    job = state["job"]
    shots = state["shots"]

    # Create intro card
    intro = Overlay(
        type=OverlayType.TITLE_CARD,
        position=OverlayPosition.FULL_SCREEN,
        title=f"Demo: {job.config.goal}",
        subtitle=job.config.url,
    )

    # Create outro card
    outro = Overlay(
        type=OverlayType.OUTRO_CARD,
        position=OverlayPosition.FULL_SCREEN,
        title="Thanks for watching!",
        subtitle="Generated with Neatix Video",
    )

    return VideoOverlays(
        job_id=job.id,
        intro=intro,
        outro=outro,
        show_step_numbers=True,
        show_progress_bar=True,
    )
```

### 5. Configuration (`config/settings.py`)

Add new settings:

```python
# Overlay Configuration
enable_overlays: bool = Field(True, description="Enable visual overlays")
enable_intro_card: bool = Field(True, description="Enable intro title card")
enable_outro_card: bool = Field(True, description="Enable outro card")
enable_step_labels: bool = Field(True, description="Enable step number labels")
enable_progress_bar: bool = Field(False, description="Enable progress bar")
enable_captions: bool = Field(False, description="Enable captions from narration")

# Overlay Style Defaults
overlay_background_color: str = Field("rgba(0, 0, 0, 0.85)", description="Default overlay background")
overlay_text_color: str = Field("#FFFFFF", description="Default text color")
overlay_accent_color: str = Field("#3B82F6", description="Default accent color")
overlay_font_family: str = Field("Inter, system-ui, sans-serif", description="Default font")
```

---

## Implementation Phases

### Phase 1: Foundation (Core Service)
- [ ] Create `models/overlay.py` with data models
- [ ] Create `services/overlay_service.py` skeleton
- [ ] Create `templates/` directory with base templates
- [ ] Add Jinja2 dependency to `pyproject.toml`
- [ ] Add configuration options to `settings.py`

### Phase 2: Title Card & Step Labels
- [ ] Implement `render_title_card()` with template
- [ ] Implement `render_step_label()` with template
- [ ] Add intro/outro logic to workflow
- [ ] Add auto step label generation

### Phase 3: Lower Thirds & Captions
- [ ] Implement `render_lower_third()` with template
- [ ] Implement `render_caption()` with template
- [ ] Integrate captions with narration text

### Phase 4: Side Panels & Callouts
- [ ] Implement `render_side_panel()` with template
- [ ] Implement `render_callout()` with arrow rendering
- [ ] Add AI planning for when to use panels

### Phase 5: Progress Bar & Polish
- [ ] Implement `render_progress_bar()` with template
- [ ] Add fade in/out animations
- [ ] Add template hot-reloading for development

### Phase 6: Testing & Documentation
- [ ] Unit tests for OverlayService
- [ ] Integration tests for workflow
- [ ] Update CLAUDE.md with new features
- [ ] Create sample template customization guide

---

## API Changes

### Video Generation Request (enhanced)

```json
{
  "url": "https://app.example.com",
  "goal": "Show how to create a new project",
  "voice_id": "alloy",
  "resolution": "1080p",

  // NEW: Overlay options
  "overlays": {
    "enable_intro": true,
    "enable_outro": true,
    "enable_step_labels": true,
    "enable_progress_bar": false,
    "enable_captions": true,

    "custom_intro": {
      "title": "Getting Started with Acme",
      "subtitle": "Learn how to create your first project"
    },

    "style": {
      "accent_color": "#10B981",
      "background_color": "rgba(0, 0, 0, 0.9)"
    }
  }
}
```

---

## File Structure

```
neatix-video/
└── src/video_generator/
    ├── models/
    │   └── overlay.py              # NEW: Overlay data models
    ├── services/
    │   └── overlay_service.py      # NEW: Overlay rendering service
    ├── templates/                   # NEW: HTML/CSS templates
    │   ├── title_card.html
    │   ├── step_label.html
    │   ├── lower_third.html
    │   ├── side_panel.html
    │   ├── caption.html
    │   ├── callout.html
    │   ├── progress_bar.html
    │   └── outro_card.html
    ├── workflows/
    │   └── video_generation.py     # MODIFIED: Add apply_overlays node
    └── config/
        └── settings.py             # MODIFIED: Add overlay settings
```

---

## Cost Impact

**Additional cost per video**: ~$0.01-0.02
- Playwright rendering: negligible (reuses existing browser)
- Extra processing time: ~5-10 seconds per video
- No additional API calls required

---

## Future Enhancements

1. **Animated overlays**: CSS animations captured as multiple frames
2. **Custom branding**: Upload logo, custom fonts
3. **Template marketplace**: Pre-built overlay themes
4. **AI-powered placement**: GPT decides optimal overlay timing
5. **Interactive editor**: GUI for adjusting overlay timing in browser
6. **Multi-language captions**: Translate narration to subtitles
