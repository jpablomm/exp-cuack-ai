"""Data models for video generation."""

from video_ai.models.agent_results import (
    NarrationScriptResult,
    NarrationSegmentResult,
)
from video_ai.models.brand_colors import (
    BrandColors,
    ExtractedColor,
    color_distance,
    hex_to_rgb,
    is_interesting_color,
    parse_rgb_string,
    rgb_to_hex,
)
from video_ai.models.narration import (
    NarrationScript,
    NarrationSegment,
)
from video_ai.models.overlay import (
    Overlay,
    OverlayPosition,
    OverlayStyle,
    OverlayType,
    ShotOverlays,
    VideoOverlayConfig,
    VideoOverlays,
)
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
    ElementRole,
    FormField,
    NavigationPath,
    # Enums
    PageType,
    # Shot plan models
    PlannedAction,
    PlannedShot,
    ShotPlan,
    # Element models
    SiteElement,
    SiteForm,
    SiteModel,
    SitePage,
)
from video_ai.models.video_job import (
    VideoJob,
    VideoJobConfig,
    VideoJobStatus,
)

__all__ = [
    # Video Job
    "VideoJob",
    "VideoJobConfig",
    "VideoJobStatus",
    # Shot
    "Shot",
    "ShotAction",
    "ShotActionType",
    "CapturedFrame",
    "CinematographyEffect",
    "ActionResult",
    # Narration
    "NarrationScript",
    "NarrationSegment",
    # Agent Results (narration only)
    "NarrationSegmentResult",
    "NarrationScriptResult",
    # Site Model
    "PageType",
    "ElementRole",
    "ActionType",
    "SiteElement",
    "FormField",
    "SiteForm",
    "SitePage",
    "NavigationPath",
    "SiteModel",
    "PlannedAction",
    "PlannedShot",
    "ShotPlan",
    # Overlay
    "Overlay",
    "OverlayType",
    "OverlayPosition",
    "OverlayStyle",
    "ShotOverlays",
    "VideoOverlays",
    "VideoOverlayConfig",
    # Brand Colors
    "BrandColors",
    "ExtractedColor",
    "hex_to_rgb",
    "rgb_to_hex",
    "parse_rgb_string",
    "is_interesting_color",
    "color_distance",
]
