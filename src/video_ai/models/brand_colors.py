"""Brand color extraction models.

This module provides data models for representing brand colors extracted
from websites during video generation. Colors are extracted from multiple
sources (meta tags, CSS variables, computed styles, image analysis) and
used to style video overlays.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field


class ExtractedLogo(BaseModel):
    """An extracted logo from a website."""

    url: str = Field(description="URL of the logo image")
    source: str = Field(
        description="Extraction source: apple_touch_icon, og_image, favicon, dom_logo"
    )
    width: int | None = Field(default=None, description="Logo width in pixels")
    height: int | None = Field(default=None, description="Logo height in pixels")
    is_svg: bool = Field(default=False, description="Whether the logo is SVG")
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence score for logo quality",
    )


class ExtractedColor(BaseModel):
    """A single extracted color with metadata."""

    hex: str = Field(description="Hex color code (e.g., '#3B82F6')")
    rgb: tuple[int, int, int] = Field(description="RGB tuple (e.g., (59, 130, 246))")
    source: str = Field(
        description="Extraction source: meta_theme, css_variable, computed_button, image_dominant"
    )
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence score (0.0-1.0), lower for image extraction",
    )
    css_variable: str | None = Field(
        default=None,
        description="CSS variable name if extracted from CSS (e.g., '--primary-color')",
    )


class BrandColors(BaseModel):
    """Brand color palette extracted from a website.

    Contains primary and secondary colors extracted from various sources,
    with confidence scores to help decide when to use them.
    """

    # Logo
    logo: ExtractedLogo | None = Field(
        default=None,
        description="Extracted logo image",
    )

    # Primary colors (high confidence)
    primary: ExtractedColor | None = Field(
        default=None,
        description="Main brand color (highest confidence)",
    )
    secondary: ExtractedColor | None = Field(
        default=None,
        description="Secondary accent color",
    )

    # Semantic colors
    background: ExtractedColor | None = Field(
        default=None,
        description="Page background color",
    )
    text: ExtractedColor | None = Field(
        default=None,
        description="Primary text color",
    )

    # Raw extraction results (for debugging/analysis)
    all_extracted: list[ExtractedColor] = Field(
        default_factory=list,
        description="All extracted colors before deduplication",
    )

    # Metadata
    extraction_method: str = Field(
        default="none",
        description="Primary extraction method used: meta, css, computed, image, hybrid",
    )
    extraction_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Overall confidence score for extraction",
    )

    def get_accent_color(self, default: str = "#3B82F6") -> str:
        """Get the best accent color for overlays.

        Args:
            default: Fallback color if no brand color is available.

        Returns:
            Hex color code.
        """
        if self.primary and self.primary.confidence >= 0.3:
            return self.primary.hex
        if self.secondary and self.secondary.confidence >= 0.3:
            return self.secondary.hex
        return default

    def get_text_color(self, default: str = "#FFFFFF") -> str:
        """Get text color for overlays.

        For now, always returns white since overlays have dark backgrounds.

        Args:
            default: Fallback color.

        Returns:
            Hex color code.
        """
        return default

    def get_background_tint(self, opacity: float = 0.85) -> str:
        """Get a tinted background color based on brand colors.

        Args:
            opacity: Background opacity (0.0-1.0).

        Returns:
            RGBA color string.
        """
        if self.primary and self.primary.confidence >= 0.5:
            r, g, b = self.primary.rgb
            # Darken the color significantly for overlay backgrounds
            return f"rgba({r // 4}, {g // 4}, {b // 4}, {opacity})"
        return f"rgba(0, 0, 0, {opacity})"

    def has_usable_colors(self, min_confidence: float = 0.3) -> bool:
        """Check if we have colors with sufficient confidence.

        Args:
            min_confidence: Minimum confidence threshold.

        Returns:
            True if at least one color meets the threshold.
        """
        if self.primary and self.primary.confidence >= min_confidence:
            return True
        if self.secondary and self.secondary.confidence >= min_confidence:
            return True
        return False

    def get_logo_url(self, min_confidence: float = 0.5) -> str | None:
        """Get the logo URL if available with sufficient confidence.

        Args:
            min_confidence: Minimum confidence threshold.

        Returns:
            Logo URL or None if not available.
        """
        if self.logo and self.logo.confidence >= min_confidence:
            return self.logo.url
        return None

    def has_logo(self, min_confidence: float = 0.5) -> bool:
        """Check if we have a usable logo.

        Args:
            min_confidence: Minimum confidence threshold.

        Returns:
            True if a logo is available with sufficient confidence.
        """
        return self.logo is not None and self.logo.confidence >= min_confidence


# =============================================================================
# Utility Functions
# =============================================================================


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert hex color to RGB tuple.

    Args:
        hex_color: Hex color string (e.g., '#3B82F6' or '3B82F6').

    Returns:
        RGB tuple (e.g., (59, 130, 246)).

    Raises:
        ValueError: If hex color is invalid.
    """
    hex_color = hex_color.lstrip("#")

    # Handle shorthand hex (e.g., #FFF)
    if len(hex_color) == 3:
        hex_color = "".join(c * 2 for c in hex_color)

    if len(hex_color) != 6:
        raise ValueError(f"Invalid hex color: {hex_color}")

    return (
        int(hex_color[0:2], 16),
        int(hex_color[2:4], 16),
        int(hex_color[4:6], 16),
    )


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    """Convert RGB tuple to hex color.

    Args:
        rgb: RGB tuple (e.g., (59, 130, 246)).

    Returns:
        Hex color string (e.g., '#3b82f6').
    """
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def parse_rgb_string(rgb_string: str) -> tuple[int, int, int] | None:
    """Parse 'rgb(r, g, b)' or 'rgba(r, g, b, a)' string.

    Args:
        rgb_string: CSS color string.

    Returns:
        RGB tuple or None if parsing fails.
    """
    match = re.match(r"rgba?\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)", rgb_string)
    if match:
        return (int(match.group(1)), int(match.group(2)), int(match.group(3)))
    return None


def is_interesting_color(rgb: tuple[int, int, int]) -> bool:
    """Check if a color is interesting (not grayscale, white, or black).

    Args:
        rgb: RGB tuple.

    Returns:
        True if the color is interesting for branding.
    """
    r, g, b = rgb

    # Too dark or too light
    brightness = (r + g + b) / 3
    if brightness < 30 or brightness > 240:
        return False

    # Grayscale check (R ≈ G ≈ B)
    max_diff = max(abs(r - g), abs(g - b), abs(r - b))
    if max_diff < 25:
        return False

    return True


def color_distance(rgb1: tuple[int, int, int], rgb2: tuple[int, int, int]) -> float:
    """Calculate Euclidean distance between two RGB colors.

    Args:
        rgb1: First RGB tuple.
        rgb2: Second RGB tuple.

    Returns:
        Distance value (0 = identical, higher = more different).
    """
    return sum((a - b) ** 2 for a, b in zip(rgb1, rgb2, strict=True)) ** 0.5
