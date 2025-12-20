"""Client for communicating with neatix-video-backend.

This client is used to report progress and results back to the backend
when running in integrated mode (vs standalone mode).
"""

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class BackendClient:
    """HTTP client for backend callbacks.

    Used to report job progress, deliver results, and signal completion/failure
    to neatix-video-backend when running in integrated mode.
    """

    def __init__(self, backend_url: str, timeout: float = 30.0):
        """Initialize the backend client.

        Args:
            backend_url: Base URL of neatix-video-backend (e.g., http://localhost:3003)
            timeout: Request timeout in seconds
        """
        self.backend_url = backend_url.rstrip("/")
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None
        logger.info(f"BackendClient initialized with URL: {self.backend_url}")

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.backend_url,
                timeout=self.timeout,
                headers={"Content-Type": "application/json"},
            )
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None

    async def report_progress(
        self,
        job_id: str,
        status: str,
        progress: int,
        current_step: str,
    ) -> bool:
        """Report job progress to backend.

        Args:
            job_id: Video job ID
            status: Current status (ANALYZING, PLANNING, CAPTURING, etc.)
            progress: Progress percentage (0-100)
            current_step: Human-readable step description

        Returns:
            True if report was successful
        """
        try:
            client = await self._get_client()
            url = f"/internal/jobs/{job_id}/progress"
            logger.info(f"Reporting progress to {self.backend_url}{url}: {status} {progress}%")
            response = await client.post(
                url,
                json={
                    "status": status,
                    "progress": progress,
                    "currentStep": current_step,
                },
            )
            response.raise_for_status()
            logger.info(f"✅ Progress reported for job {job_id}: {status} {progress}% (HTTP {response.status_code})")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to report progress for job {job_id}: {e}")
            return False

    async def report_site_model(self, job_id: str, site_model: dict[str, Any]) -> bool:
        """Report site model to backend for storage.

        Args:
            job_id: Video job ID
            site_model: Site model data

        Returns:
            True if report was successful
        """
        try:
            client = await self._get_client()
            response = await client.post(
                f"/internal/jobs/{job_id}/site-model",
                json={"siteModel": site_model},
            )
            response.raise_for_status()
            logger.debug(f"Reported site model for job {job_id}")
            return True
        except Exception as e:
            logger.warning(f"Failed to report site model for job {job_id}: {e}")
            return False

    async def report_shot_plan(self, job_id: str, shot_plan: dict[str, Any]) -> bool:
        """Report shot plan to backend for storage.

        Args:
            job_id: Video job ID
            shot_plan: Shot plan data

        Returns:
            True if report was successful
        """
        try:
            client = await self._get_client()
            response = await client.post(
                f"/internal/jobs/{job_id}/shot-plan",
                json={"shotPlan": shot_plan},
            )
            response.raise_for_status()
            logger.debug(f"Reported shot plan for job {job_id}")
            return True
        except Exception as e:
            logger.warning(f"Failed to report shot plan for job {job_id}: {e}")
            return False

    async def report_narration(self, job_id: str, narration_script: dict[str, Any]) -> bool:
        """Report narration script to backend for storage.

        Args:
            job_id: Video job ID
            narration_script: Narration script data

        Returns:
            True if report was successful
        """
        try:
            client = await self._get_client()
            response = await client.post(
                f"/internal/jobs/{job_id}/narration",
                json={"narrationScript": narration_script},
            )
            response.raise_for_status()
            logger.debug(f"Reported narration for job {job_id}")
            return True
        except Exception as e:
            logger.warning(f"Failed to report narration for job {job_id}: {e}")
            return False

    async def report_complete(
        self,
        job_id: str,
        video_url: str,
        duration_seconds: float,
        thumbnail_url: str | None = None,
    ) -> bool:
        """Report job completion to backend.

        Args:
            job_id: Video job ID
            video_url: Signed URL to final video
            duration_seconds: Video duration
            thumbnail_url: Optional thumbnail URL

        Returns:
            True if report was successful
        """
        try:
            client = await self._get_client()
            response = await client.post(
                f"/internal/jobs/{job_id}/complete",
                json={
                    "videoUrl": video_url,
                    "durationSeconds": duration_seconds,
                    "thumbnailUrl": thumbnail_url,
                },
            )
            response.raise_for_status()
            logger.info(f"Reported completion for job {job_id}")
            return True
        except Exception as e:
            logger.warning(f"Failed to report completion for job {job_id}: {e}")
            return False

    async def report_failure(self, job_id: str, error: str) -> bool:
        """Report job failure to backend.

        Args:
            job_id: Video job ID
            error: Error message

        Returns:
            True if report was successful
        """
        try:
            client = await self._get_client()
            response = await client.post(
                f"/internal/jobs/{job_id}/fail",
                json={"error": error},
            )
            response.raise_for_status()
            logger.info(f"Reported failure for job {job_id}: {error}")
            return True
        except Exception as e:
            logger.warning(f"Failed to report failure for job {job_id}: {e}")
            return False

    async def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Get job details from backend.

        Args:
            job_id: Video job ID

        Returns:
            Job data or None if not found
        """
        try:
            client = await self._get_client()
            response = await client.get(f"/internal/jobs/{job_id}")
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.warning(f"Failed to get job {job_id}: {e}")
            return None

    async def update_shot(
        self,
        job_id: str,
        sequence: int,
        *,
        narration_text: str | None = None,
        audio_url: str | None = None,
        audio_duration: float | None = None,
        thumbnail_url: str | None = None,
        frame_urls: list[str] | None = None,
        effects: dict[str, Any] | None = None,
        status: str | None = None,
        error: str | None = None,
        captured_at: str | None = None,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
        page_title: str | None = None,
        navigated_from: str | None = None,
    ) -> bool:
        """Update a specific shot with narration, audio, or status.

        Args:
            job_id: Video job ID
            sequence: Shot sequence number (1-indexed)
            narration_text: Voiceover text for this shot
            audio_url: GCS URL to audio segment
            audio_duration: Audio duration in seconds
            thumbnail_url: Thumbnail image URL
            frame_urls: Array of frame URLs
            effects: Cinematography effects applied
            status: Shot status (PENDING, CAPTURING, CAPTURED, etc.)
            error: Error message if failed
            captured_at: ISO timestamp when frames were captured
            start_time_ms: Start time in final video
            end_time_ms: End time in final video
            page_title: Page title at time of capture
            navigated_from: Previous page URL

        Returns:
            True if update was successful
        """
        try:
            client = await self._get_client()

            # Build update payload with only non-None values
            payload: dict[str, Any] = {}
            if narration_text is not None:
                payload["narrationText"] = narration_text
            if audio_url is not None:
                payload["audioUrl"] = audio_url
            if audio_duration is not None:
                payload["audioDuration"] = audio_duration
            if thumbnail_url is not None:
                payload["thumbnailUrl"] = thumbnail_url
            if frame_urls is not None:
                payload["frameUrls"] = frame_urls
            if effects is not None:
                payload["effects"] = effects
            if status is not None:
                payload["status"] = status
            if error is not None:
                payload["error"] = error
            if captured_at is not None:
                payload["capturedAt"] = captured_at
            if start_time_ms is not None:
                payload["startTimeMs"] = start_time_ms
            if end_time_ms is not None:
                payload["endTimeMs"] = end_time_ms
            if page_title is not None:
                payload["pageTitle"] = page_title
            if navigated_from is not None:
                payload["navigatedFrom"] = navigated_from

            response = await client.patch(
                f"/internal/jobs/{job_id}/shots/{sequence}",
                json=payload,
            )
            response.raise_for_status()
            logger.debug(f"Updated shot {sequence} for job {job_id}: {list(payload.keys())}")
            return True
        except Exception as e:
            logger.warning(f"Failed to update shot {sequence} for job {job_id}: {e}")
            return False

    async def get_shots(self, job_id: str) -> list[dict[str, Any]]:
        """Get all shots for a job.

        Args:
            job_id: Video job ID

        Returns:
            List of shot data
        """
        try:
            client = await self._get_client()
            response = await client.get(f"/internal/jobs/{job_id}/shots")
            response.raise_for_status()
            return response.json().get("shots", [])
        except Exception as e:
            logger.warning(f"Failed to get shots for job {job_id}: {e}")
            return []

    # ==================== Edit Job Methods ====================

    async def get_edit_job(self, edit_job_id: str) -> dict[str, Any] | None:
        """Get edit job details from backend.

        Args:
            edit_job_id: Edit job ID

        Returns:
            Edit job data including changes and shots, or None if not found
        """
        try:
            client = await self._get_client()
            response = await client.get(f"/internal/edit-jobs/{edit_job_id}")
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.warning(f"Failed to get edit job {edit_job_id}: {e}")
            return None

    async def report_edit_progress(
        self,
        edit_job_id: str,
        status: str,
        progress: int,
        current_step: str,
    ) -> bool:
        """Report edit job progress to backend.

        Args:
            edit_job_id: Edit job ID
            status: Current status (LOADING_SHOTS, REGENERATING_SHOTS, etc.)
            progress: Progress percentage (0-100)
            current_step: Human-readable step description

        Returns:
            True if report was successful
        """
        try:
            client = await self._get_client()
            url = f"/internal/edit-jobs/{edit_job_id}/progress"
            logger.info(f"Reporting edit progress to {self.backend_url}{url}: {status} {progress}%")
            response = await client.post(
                url,
                json={
                    "status": status,
                    "progress": progress,
                    "currentStep": current_step,
                },
            )
            response.raise_for_status()
            logger.info(f"✅ Edit progress reported: {status} {progress}%")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to report edit progress for {edit_job_id}: {e}")
            return False

    async def report_edit_complete(
        self,
        edit_job_id: str,
        new_video_url: str,
        duration_seconds: float,
    ) -> bool:
        """Report edit job completion to backend.

        Args:
            edit_job_id: Edit job ID
            new_video_url: Signed URL to the edited video
            duration_seconds: Video duration

        Returns:
            True if report was successful
        """
        try:
            client = await self._get_client()
            response = await client.post(
                f"/internal/edit-jobs/{edit_job_id}/complete",
                json={
                    "newVideoUrl": new_video_url,
                    "durationSeconds": duration_seconds,
                },
            )
            response.raise_for_status()
            logger.info(f"Reported edit completion for {edit_job_id}")
            return True
        except Exception as e:
            logger.warning(f"Failed to report edit completion for {edit_job_id}: {e}")
            return False

    async def report_edit_failure(self, edit_job_id: str, error: str) -> bool:
        """Report edit job failure to backend.

        Args:
            edit_job_id: Edit job ID
            error: Error message

        Returns:
            True if report was successful
        """
        try:
            client = await self._get_client()
            response = await client.post(
                f"/internal/edit-jobs/{edit_job_id}/fail",
                json={"error": error},
            )
            response.raise_for_status()
            logger.info(f"Reported edit failure for {edit_job_id}: {error}")
            return True
        except Exception as e:
            logger.warning(f"Failed to report edit failure for {edit_job_id}: {e}")
            return False
