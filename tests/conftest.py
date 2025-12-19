"""Pytest configuration and fixtures."""

import os
import pytest
from unittest.mock import AsyncMock, MagicMock

# Set test environment variables before importing settings
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("GCS_PROJECT_ID", "test-project")
os.environ.setdefault("GCS_BUCKET_NAME", "test-bucket")
os.environ.setdefault("NODE_ENV", "test")
os.environ["DEBUG"] = "false"


@pytest.fixture
def video_job_config():
    """Create a sample VideoJobConfig."""
    from video_generator.models import VideoJobConfig

    return VideoJobConfig(
        url="https://example.com",
        goal="Show how to create a new project",
        voice_id="alloy",
        resolution="1080p",
        cookies=None,
        max_shots=10,
    )


@pytest.fixture
def video_job(video_job_config):
    """Create a sample VideoJob."""
    from video_generator.models import VideoJob

    return VideoJob(
        id="vid_test_123",
        config=video_job_config,
    )


@pytest.fixture
def sample_shot():
    """Create a sample Shot."""
    from video_generator.models import Shot, ShotAction, ShotActionType

    return Shot(
        sequence=1,
        description="Navigate to homepage and click sign up",
        url="https://example.com",
        actions=[
            ShotAction(
                action_type=ShotActionType.NAVIGATE,
                target="https://example.com",
            ),
            ShotAction(
                action_type=ShotActionType.CLICK,
                target="button#signup",
            ),
        ],
        duration_ms=3000,
    )


@pytest.fixture
def sample_narration_segment():
    """Create a sample NarrationSegment."""
    from video_generator.models import NarrationSegment

    return NarrationSegment(
        shot_sequence=1,
        text="Welcome to the application. Let's create a new project.",
        start_time_ms=0,
        duration_ms=3000,
        audio_path=None,
    )


@pytest.fixture
def mock_openai_client():
    """Create a mock OpenAI client."""
    mock_client = MagicMock()
    mock_client.audio.speech.create = MagicMock()
    return mock_client


@pytest.fixture
def mock_gcs_client():
    """Create a mock GCS client."""
    mock_bucket = MagicMock()
    mock_blob = MagicMock()
    mock_blob.generate_signed_url = MagicMock(return_value="https://storage.googleapis.com/signed-url")
    mock_bucket.blob = MagicMock(return_value=mock_blob)

    mock_client = MagicMock()
    mock_client.bucket = MagicMock(return_value=mock_bucket)
    return mock_client
