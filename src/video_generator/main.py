"""Main entry point for video-generator service."""

from video_generator.config import get_settings
from video_generator.utils.logger import setup_rich_logging


def main():
    """Run the video generator service in production mode."""
    settings = get_settings()

    # Setup logging
    setup_rich_logging(
        level=settings.log_level,
        enable_rich=settings.enable_rich_logging,
    )

    # Import and run server
    from video_generator.api.server import run_server

    run_server()


def dev():
    """Run the video generator service in development mode."""
    import os

    os.environ["DEBUG"] = "true"

    settings = get_settings()

    # Setup logging with debug level
    setup_rich_logging(
        level="DEBUG",
        show_path=True,
        enable_rich=settings.enable_rich_logging,
    )

    # Import and run server with reload enabled
    import uvicorn

    uvicorn.run(
        "video_generator.api.server:app",
        host=settings.host,
        port=settings.port,
        reload=True,
        reload_dirs=["src"],  # Only watch src directory
        log_level="info",  # Avoid noisy file watcher logs
    )


if __name__ == "__main__":
    main()
