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


class ShotAction(BaseModel):
    """A single action to perform during shot capture."""

    type: ShotActionType = Field(..., description="Action type")
    selector: str | None = Field(default=None, description="CSS selector for target element")
    value: str | None = Field(default=None, description="Value for type action or scroll amount")
    duration_ms: int = Field(default=500, description="Action duration in milliseconds")
    description: str | None = Field(default=None, description="Human-readable action description")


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
