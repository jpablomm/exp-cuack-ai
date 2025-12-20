"""Narration models for voiceover generation."""

from datetime import datetime

from pydantic import BaseModel, Field


class NarrationSegment(BaseModel):
    """A single segment of narration aligned to a shot."""

    shot_sequence: int = Field(..., description="Shot sequence number this narration is for")
    text: str = Field(..., description="Narration text to speak")
    duration_ms: int = Field(..., description="Estimated speech duration in milliseconds")

    # Timing within final video
    start_time_ms: int | None = Field(default=None, description="Start time in final video")
    end_time_ms: int | None = Field(default=None, description="End time in final video")

    # Audio file path (set after synthesis)
    audio_path: str | None = Field(default=None, description="Path to synthesized audio segment")

    # Synthesis metadata
    word_count: int = Field(default=0, description="Number of words")
    estimated_wpm: int = Field(default=150, description="Estimated words per minute")

    @classmethod
    def from_text(cls, shot_sequence: int, text: str, wpm: int = 150) -> "NarrationSegment":
        """Create a narration segment from text with auto-calculated duration.

        Args:
            shot_sequence: Shot sequence number
            text: Narration text
            wpm: Words per minute for duration estimation

        Returns:
            NarrationSegment instance
        """
        words = text.split()
        word_count = len(words)
        duration_ms = int((word_count / wpm) * 60 * 1000)

        return cls(
            shot_sequence=shot_sequence,
            text=text,
            duration_ms=duration_ms,
            word_count=word_count,
            estimated_wpm=wpm,
        )


class NarrationScript(BaseModel):
    """Complete narration script for a video."""

    job_id: str = Field(..., description="Video job ID this narration is for")
    segments: list[NarrationSegment] = Field(
        default_factory=list,
        description="Ordered list of narration segments"
    )

    # Voice settings
    voice_id: str = Field(default="alloy", description="TTS voice ID")
    speed: float = Field(default=1.0, ge=0.5, le=2.0, description="Speech speed multiplier")

    # Synthesis status
    is_synthesized: bool = Field(default=False, description="Whether all segments synthesized")
    combined_audio_path: str | None = Field(
        default=None,
        description="Path to combined audio file"
    )

    # Metadata
    total_duration_ms: int = Field(default=0, description="Total narration duration")
    total_word_count: int = Field(default=0, description="Total word count")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    synthesized_at: datetime | None = Field(default=None)

    def add_segment(self, segment: NarrationSegment) -> None:
        """Add a narration segment and update totals.

        Args:
            segment: Narration segment to add
        """
        self.segments.append(segment)
        self.total_duration_ms += segment.duration_ms
        self.total_word_count += segment.word_count

    def mark_synthesized(self, combined_audio_path: str) -> None:
        """Mark script as fully synthesized.

        Args:
            combined_audio_path: Path to combined audio file
        """
        self.is_synthesized = True
        self.combined_audio_path = combined_audio_path
        self.synthesized_at = datetime.utcnow()

    def get_segment_for_shot(self, shot_sequence: int) -> NarrationSegment | None:
        """Get narration segment for a specific shot.

        Args:
            shot_sequence: Shot sequence number

        Returns:
            NarrationSegment or None if not found
        """
        for segment in self.segments:
            if segment.shot_sequence == shot_sequence:
                return segment
        return None

    @property
    def full_text(self) -> str:
        """Get full narration text concatenated."""
        return " ".join(s.text for s in self.segments)
