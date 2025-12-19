"""Pydantic models for AI agent structured outputs.

Note: Shot planning models are now in site_model.py as part of the
element-based architecture. This file only contains narration models.
"""

from pydantic import BaseModel, Field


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
