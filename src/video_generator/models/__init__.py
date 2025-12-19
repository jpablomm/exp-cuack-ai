"""Data models for video generation."""

from video_generator.models.video_job import (
    VideoJob,
    VideoJobConfig,
    VideoJobStatus,
)
from video_generator.models.shot import (
    Shot,
    ShotAction,
    ShotActionType,
    CapturedFrame,
    CinematographyEffect,
    ActionResult,
)
from video_generator.models.narration import (
    NarrationScript,
    NarrationSegment,
)
from video_generator.models.agent_results import (
    NarrationSegmentResult,
    NarrationScriptResult,
)
from video_generator.models.site_model import (
    # Enums
    PageType,
    ElementRole,
    ActionType,
    # Element models
    SiteElement,
    FormField,
    SiteForm,
    SitePage,
    NavigationPath,
    SiteModel,
    # Shot plan models
    PlannedAction,
    PlannedShot,
    ShotPlan,
)
from video_generator.models.overlay import (
    Overlay,
    OverlayType,
    OverlayPosition,
    OverlayStyle,
    ShotOverlays,
    VideoOverlays,
    VideoOverlayConfig,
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
]
