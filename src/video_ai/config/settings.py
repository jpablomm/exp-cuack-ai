"""Application settings and configuration."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        env_prefix="VIDEO_",  # All env vars prefixed with VIDEO_
    )

    # AI Configuration
    openai_api_key: str = Field(..., description="OpenAI API key")
    default_llm_model: str = Field("gpt-5", description="Default LLM model (gpt-5, gpt-5-mini, gpt-4o)")
    max_tokens: int = Field(4000, description="Max tokens per LLM call")

    # GPT-5 Reasoning Configuration
    gpt5_reasoning_effort: Literal["minimal", "low", "medium", "high"] = Field(
        "medium", description="Reasoning effort for GPT-5 (minimal=fastest, low, medium, high=thorough)"
    )
    gpt5_text_verbosity: Literal["low", "medium", "high"] = Field(
        "low", description="Output verbosity for GPT-5 (low=concise, medium, high=detailed)"
    )
    gpt5_reasoning_summary: Literal["none", "concise", "detailed"] = Field(
        "none", description="GPT-5 reasoning summary (none/concise/detailed)"
    )
    gpt5_max_completion_tokens: int = Field(16000, description="Max completion tokens for GPT-5")

    # TTS Configuration
    tts_provider: Literal["openai", "elevenlabs"] = Field(
        "openai", description="TTS provider (openai or elevenlabs)"
    )
    tts_voice_id: str = Field(
        "alloy",
        description="Default TTS voice (OpenAI: alloy/echo/fable/onyx/nova/shimmer, ElevenLabs: voice UUID)",
    )
    tts_model: str = Field(
        "tts-1",
        description="TTS model (OpenAI: tts-1/tts-1-hd, ElevenLabs: eleven_multilingual_v2/etc)",
    )

    # ElevenLabs-specific settings
    elevenlabs_api_key: str | None = Field(
        None, description="ElevenLabs API key (required if tts_provider=elevenlabs)"
    )
    elevenlabs_output_format: str = Field(
        "mp3_44100_128",
        description="ElevenLabs output format (mp3_44100_128, mp3_44100_192, pcm_16000, etc)",
    )
    elevenlabs_stability: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description="ElevenLabs voice stability (0.0-1.0)",
    )
    elevenlabs_similarity_boost: float = Field(
        0.75,
        ge=0.0,
        le=1.0,
        description="ElevenLabs similarity boost (0.0-1.0)",
    )
    elevenlabs_style: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description="ElevenLabs style exaggeration (0.0-1.0, only for some models)",
    )

    # Google Cloud Storage Configuration (optional - if not set, uses local storage)
    gcs_project_id: str | None = Field(None, description="GCP project ID")
    gcs_bucket_name: str | None = Field(None, description="GCS bucket for video storage")
    gcs_signed_url_expiry: int = Field(86400, description="Signed URL expiry in seconds (default: 24 hours)")

    # Local Storage Configuration (used when GCS is not configured)
    local_video_dir: str = Field("./videos", description="Local directory for video storage")

    # Redis Configuration (Job Queue / Caching - standalone mode only)
    redis_url: str | None = Field(
        None,
        description="Redis URL for job queue and caching (e.g., redis://localhost:6379/0)"
    )
    redis_job_ttl: int = Field(
        86400,
        description="Job data TTL in seconds (default: 24 hours)"
    )

    # Backend Integration (integrated mode with neatix-video-backend)
    backend_url: str | None = Field(
        None,
        description="URL of neatix-video-backend for integrated mode (e.g., http://localhost:3003)"
    )
    backend_timeout: float = Field(
        30.0,
        description="Timeout for backend callbacks in seconds"
    )

    # Server Configuration
    host: str = Field("0.0.0.0", description="Server host")
    port: int = Field(8002, description="Server port", validation_alias="PORT")
    debug: bool = Field(False, description="Debug mode")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        "INFO", description="Logging level"
    )

    # Rich Logging Configuration
    enable_rich_logging: bool = Field(
        True, description="Enable Rich library for beautiful console logging"
    )

    # Playwright Configuration
    playwright_headless: bool = Field(True, description="Run Playwright in headless mode")
    playwright_timeout: int = Field(45000, description="Playwright page timeout in milliseconds")
    playwright_navigation_timeout: int = Field(
        60000, description="Navigation timeout (longer for slow pages)"
    )
    playwright_viewport_width: int = Field(1920, description="Browser viewport width")
    playwright_viewport_height: int = Field(1080, description="Browser viewport height")

    # Video Rendering Configuration
    video_fps: int = Field(30, description="Video frames per second")
    video_resolution: Literal["720p", "1080p"] = Field("1080p", description="Output video resolution")
    video_format: str = Field("mp4", description="Output video format")
    video_codec: str = Field("libx264", description="Video codec")
    audio_codec: str = Field("aac", description="Audio codec")
    shot_default_duration_ms: int = Field(3000, description="Default shot duration in milliseconds")

    # Cinematography Configuration
    enable_zoom_effects: bool = Field(True, description="Enable AI-controlled zoom effects")
    enable_highlights: bool = Field(True, description="Enable element highlighting")
    enable_cursor_animation: bool = Field(True, description="Enable cursor animation")
    zoom_factor: float = Field(1.5, description="Default zoom magnification factor")

    # Overlay Configuration
    enable_overlays: bool = Field(True, description="Enable visual overlays")
    enable_intro_card: bool = Field(False, description="DEPRECATED: Use logo animation instead")
    enable_outro_card: bool = Field(False, description="DEPRECATED: End on product instead")
    enable_step_labels: bool = Field(True, description="Enable step number labels")
    enable_progress_bar: bool = Field(False, description="Enable progress bar at bottom")
    enable_captions: bool = Field(False, description="Enable captions from narration")

    # Logo Animation Configuration (Phase 1 - replaces static intro/outro)
    enable_logo_animation: bool = Field(True, description="Enable animated logo reveal at start")
    logo_animation_duration_ms: int = Field(1500, description="Logo animation duration (ms)")
    enable_logo_watermark: bool = Field(True, description="Show small logo watermark at end")
    logo_watermark_duration_ms: int = Field(3000, description="How long to show watermark at end (ms)")
    logo_watermark_opacity: float = Field(0.6, description="Watermark opacity (0.0-1.0)")

    # Overlay Style Defaults
    overlay_background_color: str = Field(
        "rgba(0, 0, 0, 0.85)",
        description="Default overlay background color"
    )
    overlay_text_color: str = Field("#FFFFFF", description="Default text color")
    overlay_accent_color: str = Field("#3B82F6", description="Default accent color (blue-500)")
    overlay_font_family: str = Field(
        "Inter, system-ui, sans-serif",
        description="Default font family"
    )

    # Workflow Configuration
    max_shots_per_video: int = Field(50, description="Maximum shots in a single video")
    workflow_timeout_seconds: int = Field(600, description="Workflow timeout in seconds (10 min)")

    # Logfire Configuration (observability)
    logfire_token: str | None = Field(None, description="Logfire API token")
    logfire_project: str = Field("neatix-video", description="Logfire project name")
    logfire_environment: str = Field("development", description="Logfire environment")
    logfire_enabled: bool = Field(True, description="Enable Logfire observability")
    logfire_console: bool = Field(True, description="Enable console logging in Logfire")

    # Environment
    node_env: Literal["development", "production", "test"] = Field(
        "development", description="Environment"
    )

    @property
    def is_development(self) -> bool:
        """Check if running in development mode."""
        return self.node_env == "development"

    @property
    def is_production(self) -> bool:
        """Check if running in production mode."""
        return self.node_env == "production"

    @property
    def use_gcs(self) -> bool:
        """Check if GCS is configured and should be used."""
        return bool(self.gcs_project_id and self.gcs_bucket_name)

    @property
    def use_backend(self) -> bool:
        """Check if running in integrated mode with neatix-video-backend."""
        return bool(self.backend_url)

    @property
    def video_width(self) -> int:
        """Get video width based on resolution setting."""
        return 1920 if self.video_resolution == "1080p" else 1280

    @property
    def video_height(self) -> int:
        """Get video height based on resolution setting."""
        return 1080 if self.video_resolution == "1080p" else 720


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()  # type: ignore


# Global settings instance
settings = get_settings()
