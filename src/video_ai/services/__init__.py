"""Service modules."""

from video_ai.services.accessibility_service import (
    AccessibilityService,
    InteractiveElement,
    PageSemantics,
    accessibility_service,
)
from video_ai.services.backend_client import BackendClient
from video_ai.services.brand_color_extractor import BrandColorExtractor
from video_ai.services.browser_service import (
    BrowserService,
    get_browser_service,
    shutdown_browser_service,
)
from video_ai.services.cinematography import CinematographyService
from video_ai.services.frame_capture import FrameCaptureService
from video_ai.services.gcs_storage import GCSStorageService
from video_ai.services.overlay_service import (
    OverlayService,
    get_overlay_service,
)
from video_ai.services.tts import TTSProvider, create_tts_provider
from video_ai.services.tts_service import TTSService
from video_ai.services.video_renderer import VideoRenderer

__all__ = [
    "GCSStorageService",
    "BrowserService",
    "get_browser_service",
    "shutdown_browser_service",
    "FrameCaptureService",
    "TTSService",
    "TTSProvider",
    "create_tts_provider",
    "VideoRenderer",
    "CinematographyService",
    "AccessibilityService",
    "accessibility_service",
    "PageSemantics",
    "InteractiveElement",
    "OverlayService",
    "get_overlay_service",
    "BrandColorExtractor",
    "BackendClient",
]
