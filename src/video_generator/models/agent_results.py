"""Pydantic models for AI agent structured outputs."""

from pydantic import BaseModel, Field


class PlannedShot(BaseModel):
    """AI-planned shot for the video."""

    sequence: int = Field(..., description="Shot sequence number (1-indexed)")
    description: str = Field(..., description="What happens in this shot")
    url: str = Field(..., description="URL to navigate to for this shot")
    duration_seconds: float = Field(
        default=3.0,
        ge=1.0,
        le=30.0,
        description="Shot duration in seconds"
    )
    actions: list[str] = Field(
        default_factory=list,
        description="Actions to perform (e.g., 'click on Submit button', 'scroll down')"
    )
    focus_element: str | None = Field(
        default=None,
        description="CSS selector of element to zoom in on"
    )
    highlight_elements: list[str] = Field(
        default_factory=list,
        description="CSS selectors of elements to highlight"
    )


class ShotPlanResult(BaseModel):
    """Result of shot planning AI agent."""

    shots: list[PlannedShot] = Field(..., description="Ordered list of shots for the video")
    estimated_duration_seconds: float = Field(
        ...,
        description="Estimated total video duration"
    )
    summary: str = Field(..., description="Brief summary of the video plan")


class NarrationSegmentResult(BaseModel):
    """Single narration segment for a shot."""

    shot_sequence: int = Field(..., description="Shot sequence this narration is for")
    text: str = Field(..., description="Narration text to speak")
    tone: str = Field(
        default="professional",
        description="Tone of voice (professional, friendly, enthusiastic)"
    )


class NarrationScriptResult(BaseModel):
    """Result of narration generation AI agent."""

    segments: list[NarrationSegmentResult] = Field(
        ...,
        description="Narration segments aligned to shots"
    )
    intro_text: str | None = Field(
        default=None,
        description="Optional intro before first shot"
    )
    outro_text: str | None = Field(
        default=None,
        description="Optional outro after last shot"
    )
    total_word_count: int = Field(..., description="Total words in script")


class ActionParsed(BaseModel):
    """Parsed action from natural language."""

    action_type: str = Field(
        ...,
        description="Action type: click, type, scroll, hover, wait, navigate"
    )
    selector: str | None = Field(
        default=None,
        description="CSS selector for target element"
    )
    value: str | None = Field(
        default=None,
        description="Value for type action or scroll amount"
    )
    duration_ms: int = Field(
        default=500,
        description="Action duration in milliseconds"
    )


class PageAnalysisResult(BaseModel):
    """Result of AI page analysis for planning."""

    page_type: str = Field(
        ...,
        description="Type of page (dashboard, form, list, detail, settings, etc.)"
    )
    main_purpose: str = Field(..., description="Main purpose of this page")
    key_elements: list[str] = Field(
        ...,
        description="Key interactive elements on the page"
    )
    suggested_actions: list[str] = Field(
        default_factory=list,
        description="Suggested demo actions for this page"
    )
    navigation_options: list[str] = Field(
        default_factory=list,
        description="Available navigation paths from this page"
    )
