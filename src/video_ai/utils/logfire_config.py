"""Logfire observability configuration."""

import logging
from collections.abc import Callable
from contextlib import contextmanager
from functools import wraps
from typing import Any

import logfire

from video_ai.config import Settings

logger = logging.getLogger(__name__)

_logfire_configured = False


def configure_logfire(settings: Settings) -> None:
    """Configure Logfire for observability.

    Args:
        settings: Application settings
    """
    global _logfire_configured

    if _logfire_configured:
        return

    if not settings.logfire_enabled:
        logger.info("Logfire observability is disabled")
        return

    try:
        console_config = logfire.ConsoleOptions() if settings.logfire_console else False

        logfire.configure(
            token=settings.logfire_token,
            environment=settings.logfire_environment,
            service_name="neatix-video",
            console=console_config,
            inspect_arguments=False,
            distributed_tracing=True,
        )

        # Instrument PydanticAI
        logfire.instrument_pydantic_ai()

        # Instrument httpx for HTTP client tracing
        logfire.instrument_httpx()

        _logfire_configured = True
        logger.info(
            f"Logfire configured: project={settings.logfire_project}, "
            f"env={settings.logfire_environment}"
        )

    except Exception as e:
        logger.warning(f"Failed to configure Logfire: {e}. Continuing without observability.")


def instrument_workflow(workflow_name: str) -> Callable:
    """Decorator to instrument a workflow node with Logfire tracing.

    Args:
        workflow_name: Name of the workflow node

    Returns:
        Decorator function
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            state = None
            if len(args) > 1:
                state = args[1]
            elif "state" in kwargs:
                state = kwargs["state"]

            span_attrs: dict[str, Any] = {
                "workflow_name": workflow_name,
            }

            if state and isinstance(state, dict):
                if "job_id" in state:
                    span_attrs["job_id"] = state["job_id"]
                if "status" in state:
                    span_attrs["status"] = state["status"]
                if "progress" in state:
                    span_attrs["progress"] = state["progress"]
                if "error" in state and state["error"]:
                    span_attrs["has_error"] = True
                    span_attrs["error_preview"] = str(state["error"])[:100]

            with logfire.span(
                f"workflow.{workflow_name}",
                _span_name=workflow_name,
                _level="info",
                **span_attrs,
            ):
                return await func(*args, **kwargs)

        return wrapper

    return decorator


def log_error(
    error_name: str,
    error: Exception,
    **context: Any,
) -> None:
    """Log an error with full exception details and context.

    Args:
        error_name: Short name for the error type
        error: The exception object
        **context: Additional context
    """
    logfire.exception(
        error_name,
        _exc_info=error,
        **context,
    )


@contextmanager
def track_video_progress(
    job_id: str,
    stage: str,
    **context: Any,
):
    """Context manager to track video generation progress.

    Args:
        job_id: Video job ID
        stage: Current processing stage
        **context: Additional context
    """
    import time

    start_time = time.time()
    success = False

    try:
        with logfire.span(
            f"video.{stage}",
            _span_name=stage,
            job_id=job_id,
            **context,
        ):
            yield
            success = True
    finally:
        duration = time.time() - start_time
        logfire.info(
            "video_progress",
            job_id=job_id,
            stage=stage,
            duration_seconds=duration,
            success=success,
            **context,
        )
