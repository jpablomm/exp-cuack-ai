"""Integration tests for API endpoints."""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from httpx import AsyncClient, ASGITransport

# Set environment variables before importing app
import os
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("GCS_PROJECT_ID", "test-project")
os.environ.setdefault("GCS_BUCKET_NAME", "test-bucket")
os.environ.setdefault("NODE_ENV", "test")


@pytest.fixture
def mock_job_store():
    """Create a mock job store."""
    store = AsyncMock()
    store.save = AsyncMock()
    store.get = AsyncMock(return_value=None)
    store.list_all = AsyncMock(return_value=[])
    store.delete = AsyncMock(return_value=True)
    store.exists = AsyncMock(return_value=False)
    return store


@pytest.fixture
async def test_client(mock_job_store):
    """Create test client with mocked dependencies."""
    with patch("video_generator.api.server.get_job_store", return_value=mock_job_store), \
         patch("video_generator.api.server.shutdown_job_store", new_callable=AsyncMock):
        from video_generator.api.server import app

        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test"
        ) as client:
            yield client


@pytest.mark.integration
class TestHealthEndpoint:
    """Tests for health check endpoint."""

    @pytest.mark.asyncio
    async def test_health_check(self, test_client, mock_job_store):
        """Test health check returns OK."""
        response = await test_client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["service"] == "video-generator"
        assert "version" in data
        assert "active_jobs" in data


@pytest.mark.integration
class TestVideoGenerateEndpoint:
    """Tests for video generation endpoint."""

    @pytest.mark.asyncio
    async def test_generate_video_success(self, test_client, mock_job_store):
        """Test starting a video generation job."""
        # Mock background task processing
        with patch("video_generator.api.server.process_video_job", new_callable=AsyncMock):
            response = await test_client.post(
                "/api/videos/generate",
                json={
                    "url": "https://example.com",
                    "goal": "Demo the product",
                    "voice_id": "alloy",
                    "resolution": "1080p",
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert "job_id" in data
        assert data["status"] == "pending"
        assert data["progress"] == 0
        mock_job_store.save.assert_called_once()

    @pytest.mark.asyncio
    async def test_generate_video_with_cookies(self, test_client, mock_job_store):
        """Test video generation with authentication cookies."""
        with patch("video_generator.api.server.process_video_job", new_callable=AsyncMock):
            response = await test_client.post(
                "/api/videos/generate",
                json={
                    "url": "https://app.example.com",
                    "goal": "Demo login flow",
                    "cookies": [{"name": "session", "value": "abc123"}],
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "pending"

    @pytest.mark.asyncio
    async def test_generate_video_missing_url(self, test_client):
        """Test error when URL is missing."""
        response = await test_client.post(
            "/api/videos/generate",
            json={
                "goal": "Demo the product",
            },
        )

        assert response.status_code == 422  # Validation error

    @pytest.mark.asyncio
    async def test_generate_video_missing_goal(self, test_client):
        """Test error when goal is missing."""
        response = await test_client.post(
            "/api/videos/generate",
            json={
                "url": "https://example.com",
            },
        )

        assert response.status_code == 422  # Validation error


@pytest.mark.integration
class TestVideoJobEndpoint:
    """Tests for video job status endpoint."""

    @pytest.mark.asyncio
    async def test_get_job_not_found(self, test_client, mock_job_store):
        """Test getting a non-existent job."""
        mock_job_store.get.return_value = None

        response = await test_client.get("/api/videos/vid_nonexistent")

        assert response.status_code == 404
        assert response.json()["detail"] == "Job not found"

    @pytest.mark.asyncio
    async def test_get_job_success(self, test_client, mock_job_store):
        """Test getting an existing job."""
        from video_generator.models import VideoJob, VideoJobConfig

        job = VideoJob(
            id="vid_test_123",
            config=VideoJobConfig(url="https://example.com", goal="Test"),
        )
        mock_job_store.get.return_value = job

        response = await test_client.get("/api/videos/vid_test_123")

        assert response.status_code == 200
        data = response.json()
        assert data["job_id"] == "vid_test_123"
        assert data["status"] == "pending"


@pytest.mark.integration
class TestVideoListEndpoint:
    """Tests for video list endpoint."""

    @pytest.mark.asyncio
    async def test_list_videos_empty(self, test_client, mock_job_store):
        """Test listing videos when none exist."""
        mock_job_store.list_all.return_value = []

        response = await test_client.get("/api/videos")

        assert response.status_code == 200
        data = response.json()
        assert data["jobs"] == []
        assert data["total"] == 0

    @pytest.mark.asyncio
    async def test_list_videos_with_results(self, test_client, mock_job_store):
        """Test listing videos with results."""
        from video_generator.models import VideoJob, VideoJobConfig

        jobs = [
            VideoJob(
                id=f"vid_test_{i}",
                config=VideoJobConfig(url=f"https://example.com/{i}", goal="Test"),
            )
            for i in range(3)
        ]
        mock_job_store.list_all.return_value = jobs

        response = await test_client.get("/api/videos")

        assert response.status_code == 200
        data = response.json()
        assert len(data["jobs"]) == 3
        assert data["total"] == 3

    @pytest.mark.asyncio
    async def test_list_videos_with_pagination(self, test_client, mock_job_store):
        """Test listing videos with pagination."""
        from video_generator.models import VideoJob, VideoJobConfig

        jobs = [
            VideoJob(
                id=f"vid_test_{i}",
                config=VideoJobConfig(url=f"https://example.com/{i}", goal="Test"),
            )
            for i in range(10)
        ]
        mock_job_store.list_all.return_value = jobs

        response = await test_client.get("/api/videos?limit=5&offset=2")

        assert response.status_code == 200
        data = response.json()
        assert len(data["jobs"]) == 5
        assert data["total"] == 10

    @pytest.mark.asyncio
    async def test_list_videos_filter_by_status(self, test_client, mock_job_store):
        """Test filtering videos by status."""
        from video_generator.models import VideoJob, VideoJobConfig, VideoJobStatus

        job1 = VideoJob(
            id="vid_test_1",
            config=VideoJobConfig(url="https://example.com/1", goal="Test"),
        )
        job2 = VideoJob(
            id="vid_test_2",
            config=VideoJobConfig(url="https://example.com/2", goal="Test"),
        )
        job2.update_status(VideoJobStatus.COMPLETED)

        mock_job_store.list_all.return_value = [job1, job2]

        response = await test_client.get("/api/videos?status=completed")

        assert response.status_code == 200
        data = response.json()
        assert len(data["jobs"]) == 1
        assert data["jobs"][0]["status"] == "completed"


@pytest.mark.integration
class TestVideoCancelEndpoint:
    """Tests for video cancellation endpoint."""

    @pytest.mark.asyncio
    async def test_cancel_job_not_found(self, test_client, mock_job_store):
        """Test cancelling a non-existent job."""
        mock_job_store.get.return_value = None

        response = await test_client.delete("/api/videos/vid_nonexistent")

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_cancel_job_success(self, test_client, mock_job_store):
        """Test cancelling a pending job."""
        from video_generator.models import VideoJob, VideoJobConfig

        job = VideoJob(
            id="vid_test_123",
            config=VideoJobConfig(url="https://example.com", goal="Test"),
        )
        mock_job_store.get.return_value = job

        response = await test_client.delete("/api/videos/vid_test_123")

        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["message"] == "Job cancelled"
        mock_job_store.save.assert_called_once()

    @pytest.mark.asyncio
    async def test_cancel_completed_job_fails(self, test_client, mock_job_store):
        """Test that cancelling a completed job fails."""
        from video_generator.models import VideoJob, VideoJobConfig, VideoJobStatus

        job = VideoJob(
            id="vid_test_123",
            config=VideoJobConfig(url="https://example.com", goal="Test"),
        )
        job.update_status(VideoJobStatus.COMPLETED)
        mock_job_store.get.return_value = job

        response = await test_client.delete("/api/videos/vid_test_123")

        assert response.status_code == 400
        assert response.json()["detail"] == "Job already finished"

    @pytest.mark.asyncio
    async def test_cancel_already_cancelled_job_fails(self, test_client, mock_job_store):
        """Test that cancelling an already cancelled job fails."""
        from video_generator.models import VideoJob, VideoJobConfig, VideoJobStatus

        job = VideoJob(
            id="vid_test_123",
            config=VideoJobConfig(url="https://example.com", goal="Test"),
        )
        job.update_status(VideoJobStatus.CANCELLED)
        mock_job_store.get.return_value = job

        response = await test_client.delete("/api/videos/vid_test_123")

        assert response.status_code == 400
        assert response.json()["detail"] == "Job already cancelled"


@pytest.mark.integration
class TestVideoDetailsEndpoint:
    """Tests for video details debug endpoint."""

    @pytest.mark.asyncio
    async def test_get_details_not_found(self, test_client, mock_job_store):
        """Test getting details for non-existent job."""
        mock_job_store.get.return_value = None

        response = await test_client.get("/api/videos/vid_nonexistent/details")

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_details_success(self, test_client, mock_job_store):
        """Test getting full job details."""
        from video_generator.models import VideoJob, VideoJobConfig

        job = VideoJob(
            id="vid_test_123",
            config=VideoJobConfig(url="https://example.com", goal="Test demo"),
        )
        mock_job_store.get.return_value = job

        response = await test_client.get("/api/videos/vid_test_123/details")

        assert response.status_code == 200
        data = response.json()
        assert "job" in data
        assert "config" in data
        assert data["config"]["url"] == "https://example.com"
        assert data["config"]["goal"] == "Test demo"
