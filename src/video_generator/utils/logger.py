"""Logging utilities with Rich formatting."""

import logging
import sys

from rich.console import Console
from rich.logging import RichHandler
from rich.theme import Theme


# Custom theme for video-generator logs
VIDEO_THEME = Theme({
    "info": "cyan",
    "warning": "yellow",
    "error": "red bold",
    "critical": "white on red bold",
    "debug": "dim",
    "shot": "magenta bold",
    "render": "green",
    "workflow": "blue bold",
})


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance.

    Args:
        name: Logger name

    Returns:
        Logger instance
    """
    return logging.getLogger(name)


def setup_rich_logging(
    level: str = "INFO",
    show_time: bool = True,
    show_path: bool = False,
    enable_rich: bool = True,
) -> None:
    """Configure rich logging for beautiful console output.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        show_time: Whether to show timestamp
        show_path: Whether to show file path
        enable_rich: Whether to use Rich formatting
    """
    log_level = getattr(logging, level.upper())

    if enable_rich:
        console = Console(theme=VIDEO_THEME, stderr=True)

        handler = RichHandler(
            console=console,
            show_time=show_time,
            show_path=show_path,
            show_level=True,
            rich_tracebacks=True,
            tracebacks_show_locals=True,
            markup=True,
            log_time_format="[%H:%M:%S]",
        )

        formatter = logging.Formatter("%(message)s", datefmt="[%X]")
        handler.setFormatter(formatter)
    else:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        handler.setFormatter(formatter)

    logging.basicConfig(
        level=log_level,
        handlers=[handler],
        force=True,
    )

    # Silence noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("playwright").setLevel(logging.WARNING)


# Default logger instance
logger = logging.getLogger("video_generator")
