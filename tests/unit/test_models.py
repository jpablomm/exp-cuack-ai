"""Unit tests for data models."""

import pytest
from datetime import datetime

from video_generator.models import (
    VideoJob,
    VideoJobConfig,
    VideoJobStatus,
    Shot,
    ShotAction,
    ShotActionType,
    CapturedFrame,
    CinematographyEffect,
    NarrationScript,
    NarrationSegment,
    PlannedShot,
    ShotPlanResult,
)


class TestVideoJobConfig:
    """Tests for VideoJobConfig model."""

    def test_create_with_required_fields(self):
        """Test creating config with required fields only."""
        config = VideoJobConfig(
            url="https://example.com",
            goal="Demo the product",
        )
        assert config.url == "https://example.com"
        assert config.goal == "Demo the product"
        assert config.voice_id == "alloy"  # default
        assert config.resolution == "1080p"  # default
        assert config.cookies is None
        assert config.max_shots == 20  # default

    def test_create_with_all_fields(self):
        """Test creating config with all fields."""
        config = VideoJobConfig(
            url="https://app.example.com",
            goal="Create a new project",
            voice_id="nova",
            resolution="720p",
            cookies=[{"name": "session", "value": "abc123"}],
            max_shots=30,
        )
        assert config.voice_id == "nova"
        assert config.resolution == "720p"
        assert len(config.cookies) == 1
        assert config.max_shots == 30


class TestVideoJob:
    """Tests for VideoJob model."""

    def test_create_job(self, video_job_config):
        """Test creating a video job."""
        job = VideoJob(id="vid_123", config=video_job_config)

        assert job.id == "vid_123"
        assert job.config == video_job_config
        assert job.status == VideoJobStatus.PENDING
        assert job.progress == 0
        assert job.shot_list is None
        assert job.narration_script is None
        assert job.video_url is None
        assert job.error is None
        assert isinstance(job.created_at, datetime)

    def test_update_status(self, video_job):
        """Test updating job status with progress."""
        video_job.update_status(VideoJobStatus.PLANNING, progress=10)

        assert video_job.status == VideoJobStatus.PLANNING
        assert video_job.progress == 10

    def test_fail_method(self, video_job):
        """Test failing a job."""
        video_job.fail("Something went wrong")

        assert video_job.status == VideoJobStatus.FAILED
        assert video_job.error == "Something went wrong"

    def test_complete_method(self, video_job):
        """Test completing a job."""
        video_job.complete(
            video_url="https://storage.googleapis.com/video.mp4",
            duration_seconds=45.5,
        )

        assert video_job.status == VideoJobStatus.COMPLETED
        assert video_job.progress == 100
        assert video_job.video_url == "https://storage.googleapis.com/video.mp4"
        assert video_job.duration_seconds == 45.5

    def test_serialization(self, video_job):
        """Test job can be serialized and deserialized."""
        json_str = video_job.model_dump_json()
        restored = VideoJob.model_validate_json(json_str)

        assert restored.id == video_job.id
        assert restored.status == video_job.status
        assert restored.config.url == video_job.config.url


class TestShot:
    """Tests for Shot model."""

    def test_create_shot(self):
        """Test creating a shot."""
        shot = Shot(
            sequence=1,
            description="Click the signup button",
            url="https://example.com/signup",
            actions=[
                ShotAction(
                    type=ShotActionType.CLICK,
                    selector="button.signup",
                )
            ],
            duration_ms=2500,
        )

        assert shot.sequence == 1
        assert shot.description == "Click the signup button"
        assert len(shot.actions) == 1
        assert shot.duration_ms == 2500
        assert shot.effects is None
        assert len(shot.frames) == 0

    def test_shot_with_effects(self):
        """Test creating a shot with cinematography effects."""
        shot = Shot(
            sequence=1,
            description="Zoom on form",
            url="https://example.com",
            actions=[],
            duration_ms=3000,
            effects=CinematographyEffect(
                zoom=1.5,
                zoom_target_selector="form.signup",
                highlight_selectors=["input.email"],
                fade_in_ms=500,
            ),
        )

        assert shot.effects is not None
        assert shot.effects.zoom == 1.5
        assert shot.effects.fade_in_ms == 500


class TestShotAction:
    """Tests for ShotAction model."""

    def test_click_action(self):
        """Test creating a click action."""
        action = ShotAction(
            type=ShotActionType.CLICK,
            selector="button#submit",
        )
        assert action.type == ShotActionType.CLICK
        assert action.selector == "button#submit"

    def test_type_action(self):
        """Test creating a type action."""
        action = ShotAction(
            type=ShotActionType.TYPE,
            selector="input[name=email]",
            value="test@example.com",
        )
        assert action.type == ShotActionType.TYPE
        assert action.value == "test@example.com"

    def test_scroll_action(self):
        """Test creating a scroll action."""
        action = ShotAction(
            type=ShotActionType.SCROLL,
            selector="div.content",
            value="500",
        )
        assert action.type == ShotActionType.SCROLL

    def test_wait_action(self):
        """Test creating a wait action."""
        action = ShotAction(
            type=ShotActionType.WAIT,
            duration_ms=1000,
        )
        assert action.type == ShotActionType.WAIT
        assert action.duration_ms == 1000


class TestNarrationSegment:
    """Tests for NarrationSegment model."""

    def test_create_segment(self):
        """Test creating a narration segment."""
        segment = NarrationSegment(
            shot_sequence=1,
            text="Welcome to our application.",
            start_time_ms=0,
            duration_ms=2500,
        )

        assert segment.shot_sequence == 1
        assert segment.text == "Welcome to our application."
        assert segment.start_time_ms == 0
        assert segment.duration_ms == 2500
        assert segment.audio_path is None


class TestNarrationScript:
    """Tests for NarrationScript model."""

    def test_create_script(self, sample_narration_segment):
        """Test creating a narration script."""
        script = NarrationScript(
            job_id="vid_123",
            segments=[sample_narration_segment],
            voice_id="alloy",
            total_duration_ms=3000,
        )

        assert script.job_id == "vid_123"
        assert len(script.segments) == 1
        assert script.voice_id == "alloy"
        assert script.combined_audio_path is None


class TestPlannedShot:
    """Tests for PlannedShot AI result model."""

    def test_create_planned_shot(self):
        """Test creating a planned shot result."""
        planned = PlannedShot(
            sequence=1,
            description="Navigate to the dashboard",
            url="https://app.example.com/dashboard",
            actions=["navigate to dashboard"],
            duration_seconds=3,
            focus_element=None,
        )

        assert planned.description == "Navigate to the dashboard"
        assert len(planned.actions) == 1
        assert planned.duration_seconds == 3


class TestShotPlanResult:
    """Tests for ShotPlanResult AI result model."""

    def test_create_shot_plan_result(self):
        """Test creating a shot plan result."""
        result = ShotPlanResult(
            shots=[
                PlannedShot(
                    sequence=1,
                    description="Open homepage",
                    url="https://example.com",
                    actions=["navigate to homepage"],
                    duration_seconds=2,
                )
            ],
            estimated_duration_seconds=2,
            summary="Quick demo of homepage",
        )

        assert len(result.shots) == 1
        assert result.estimated_duration_seconds == 2
        assert result.summary == "Quick demo of homepage"
