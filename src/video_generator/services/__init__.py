"""Service modules."""

from video_generator.services.gcs_storage import GCSStorageService
from video_generator.services.browser_service import (
    BrowserService,
    get_browser_service,
    shutdown_browser_service,
)
from video_generator.services.frame_capture import FrameCaptureService
from video_generator.services.tts_service import TTSService
from video_generator.services.video_renderer import VideoRenderer
from video_generator.services.cinematography import CinematographyService
from video_generator.services.accessibility_service import (
    AccessibilityService,
    accessibility_service,
    PageSemantics,
    InteractiveElement,
)
from video_generator.services.overlay_service import (
    OverlayService,
    get_overlay_service,
)
from video_generator.services.brand_color_extractor import BrandColorExtractor

__all__ = [
    "GCSStorageService",
    "BrowserService",
    "get_browser_service",
    "shutdown_browser_service",
    "FrameCaptureService",
    "TTSService",
    "VideoRenderer",
    "CinematographyService",
    "AccessibilityService",
    "accessibility_service",
    "PageSemantics",
    "InteractiveElement",
    "OverlayService",
    "get_overlay_service",
    "BrandColorExtractor",
]
