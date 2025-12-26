"""Shot and frame capture models."""

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ShotActionType(str, Enum):
    """Types of actions that can be performed in a shot."""

    CLICK = "click"
    TYPE = "type"
    SCROLL = "scroll"
    HOVER = "hover"
    WAIT = "wait"
    NAVIGATE = "navigate"


class ShotType(str, Enum):
    """Type of shot for filtering content vs decoration shots.

    Content shots contain actual demo content and need narration.
    Decoration shots (intros, outros, transitions) are visual-only.
    """

    CONTENT = "content"           # Demo content - needs narration
    LOGO_INTRO = "logo_intro"     # Animated logo at video start
    LOGO_OUTRO = "logo_outro"     # Animated logo at video end
    TRANSITION = "transition"     # Between-shot transitions
    TITLE_CARD = "title_card"     # Static title/chapter slides


class ActionResult(BaseModel):
    """Result of executing an action."""

    success: bool = Field(default=False, description="Whether action executed successfully")
    error: str | None = Field(default=None, description="Error message if failed")
    timestamp_ms: int = Field(default=0, description="Timestamp when action was executed")
    cursor_position: tuple[int, int] | None = Field(
        default=None, description="Cursor position during action (x, y)"
    )
    element_bounds: dict[str, int] | None = Field(
        default=None, description="Element bounding box {x, y, width, height}"
    )


class ShotAction(BaseModel):
    """A single action to perform during shot capture."""

    type: ShotActionType = Field(..., description="Action type")
    selector: str | None = Field(default=None, description="CSS selector for target element")
    value: str | None = Field(default=None, description="Value for type action or scroll amount")
    duration_ms: int = Field(default=500, description="Action duration in milliseconds")
    description: str | None = Field(default=None, description="Human-readable action description")

    # Execution result (populated during capture)
    result: ActionResult | None = Field(default=None, description="Result of action execution")


class CinematographyEffect(BaseModel):
    """Cinematography effect to apply to a shot."""

    zoom: float | None = Field(
        default=None,
        ge=1.0,
        le=3.0,
        description="Zoom factor (1.0 = no zoom, 2.0 = 2x zoom)"
    )
    zoom_target_selector: str | None = Field(
        default=None,
        description="CSS selector to center zoom on"
    )
    highlight_selectors: list[str] | None = Field(
        default=None,
        description="CSS selectors of elements to highlight"
    )
    cursor_visible: bool = Field(
        default=True,
        description="Whether to show animated cursor"
    )
    fade_in_ms: int = Field(default=0, description="Fade in duration")
    fade_out_ms: int = Field(default=0, description="Fade out duration")


class CapturedFrame(BaseModel):
    """A single captured frame from a shot."""

    shot_sequence: int = Field(..., description="Shot sequence number this frame belongs to")
    frame_number: int = Field(..., description="Frame number within the shot")
    image_path: str = Field(..., description="Path to the frame image")
    timestamp_ms: int = Field(..., description="Timestamp in milliseconds from shot start")
    viewport_width: int = Field(..., description="Viewport width at capture")
    viewport_height: int = Field(..., description="Viewport height at capture")
    captured_at: datetime = Field(default_factory=datetime.utcnow)


class Shot(BaseModel):
    """A single shot in the video - represents a continuous recording segment."""

    sequence: int = Field(..., description="Shot sequence number (1-indexed)")
    shot_type: ShotType = Field(
        default=ShotType.CONTENT,
        description="Type of shot (content needs narration, decoration shots don't)"
    )
    description: str = Field(..., description="AI-generated description of what happens")
    url: str = Field(..., description="URL being captured")

    # Actions to perform
    actions: list[ShotAction] = Field(default_factory=list, description="Actions to perform")

    # Timing
    duration_ms: int = Field(default=3000, description="Shot duration in milliseconds")
    start_delay_ms: int = Field(default=500, description="Delay before starting capture")

    # Cinematography
    effects: CinematographyEffect | None = Field(
        default=None,
        description="Cinematography effects to apply"
    )

    # Narration alignment
    narration_text: str | None = Field(
        default=None,
        description="Narration text for this shot (set during narration phase)"
    )

    # Capture results (populated during capture phase)
    frames: list[CapturedFrame] = Field(default_factory=list, description="Captured frames")
    capture_started_at: datetime | None = Field(default=None)
    capture_completed_at: datetime | None = Field(default=None)

    # State
    is_captured: bool = Field(default=False, description="Whether frames have been captured")
    error: str | None = Field(default=None, description="Error if capture failed")

    # Action execution tracking (P0 Fix 1)
    actions_executed: int = Field(default=0, description="Number of actions successfully executed")
    actions_failed: int = Field(default=0, description="Number of actions that failed")

    # Cursor tracking for visualization (P0 Fix 2)
    cursor_timeline: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Cursor positions over time: [{timestamp_ms, x, y, action_type}]"
    )

    # Auto-zoom targets (P0 Fix 3)
    auto_zoom_targets: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Elements to auto-zoom during actions: [{timestamp_ms, bounds, action_type}]"
    )

    # Edit workflow fields
    audio_url: str | None = Field(default=None, description="URL to audio file for this shot")
    audio_needs_regen: bool = Field(default=False, description="Whether audio needs to be regenerated")
    needs_recapture: bool = Field(default=False, description="Whether shot needs to be re-captured")
    redo_notes: str | None = Field(default=None, description="Notes from user for redo")
    insert_after: int = Field(default=0, description="For new shots: insert after this sequence")

    def mark_captured(self, frames: list[CapturedFrame]) -> None:
        """Mark shot as captured with frames.

        Args:
            frames: List of captured frames
        """
        self.frames = frames
        self.is_captured = True
        self.capture_completed_at = datetime.utcnow()

    def mark_failed(self, error: str) -> None:
        """Mark shot capture as failed.

        Args:
            error: Error message
        """
        self.error = error
        self.capture_completed_at = datetime.utcnow()

    @property
    def frame_count(self) -> int:
        """Get number of captured frames."""
        return len(self.frames)

    @property
    def actual_duration_ms(self) -> int:
        """Get actual duration based on captured frames."""
        if not self.frames:
            return self.duration_ms

        return max(f.timestamp_ms for f in self.frames)

    @property
    def has_successful_actions(self) -> bool:
        """Check if any actions were successfully executed."""
        return self.actions_executed > 0

    @property
    def all_actions_failed(self) -> bool:
        """Check if all actions failed (should hide step label)."""
        total_actions = len([a for a in self.actions if a.type != ShotActionType.WAIT])
        return total_actions > 0 and self.actions_executed == 0

    @property
    def needs_narration(self) -> bool:
        """Check if this shot needs narration.

        Only content shots get narration. Decoration shots (logo intros,
        transitions, title cards) are visual-only.
        """
        return self.shot_type == ShotType.CONTENT

    @property
    def is_synthetic(self) -> bool:
        """Check if this is a synthetic (decoration) shot.

        Synthetic shots are not stored in the database and don't have
        corresponding backend records. They're created during the overlay
        phase for visual effects.
        """
        return self.shot_type != ShotType.CONTENT

    def add_cursor_position(
        self,
        timestamp_ms: int,
        x: int,
        y: int,
        action_type: str,
    ) -> None:
        """Record cursor position at a specific time."""
        self.cursor_timeline.append({
            "timestamp_ms": timestamp_ms,
            "x": x,
            "y": y,
            "action_type": action_type,
        })

    def add_zoom_target(
        self,
        timestamp_ms: int,
        bounds: dict[str, int],
        action_type: str,
        duration_ms: int = 1000,
    ) -> None:
        """Record an element to auto-zoom during action."""
        self.auto_zoom_targets.append({
            "timestamp_ms": timestamp_ms,
            "bounds": bounds,
            "action_type": action_type,
            "duration_ms": duration_ms,
        })
