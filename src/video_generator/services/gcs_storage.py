"""Google Cloud Storage service for video storage."""

import logging
from datetime import datetime, timedelta
from pathlib import Path

from google.cloud import storage
from google.cloud.storage import Blob

from video_generator.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class GCSStorageService:
    """Service for uploading and managing videos in Google Cloud Storage."""

    def __init__(
        self,
        project_id: str | None = None,
        bucket_name: str | None = None,
    ):
        """Initialize GCS storage service.

        Args:
            project_id: GCP project ID (defaults to settings)
            bucket_name: GCS bucket name (defaults to settings)
        """
        self.project_id = project_id or settings.gcs_project_id
        self.bucket_name = bucket_name or settings.gcs_bucket_name

        # Initialize client lazily
        self._client: storage.Client | None = None
        self._bucket: storage.Bucket | None = None

    @property
    def client(self) -> storage.Client:
        """Get or create GCS client."""
        if self._client is None:
            self._client = storage.Client(project=self.project_id)
            logger.info(f"GCS client initialized for project: {self.project_id}")
        return self._client

    @property
    def bucket(self) -> storage.Bucket:
        """Get or create bucket reference."""
        if self._bucket is None:
            self._bucket = self.client.bucket(self.bucket_name)
            logger.info(f"GCS bucket reference created: {self.bucket_name}")
        return self._bucket

    def upload_video(
        self,
        local_path: str | Path,
        job_id: str,
        filename: str | None = None,
    ) -> str:
        """Upload a video file to GCS.

        Args:
            local_path: Path to local video file
            job_id: Video job ID for organizing files
            filename: Optional custom filename (defaults to original)

        Returns:
            GCS object path (gs://bucket/path)
        """
        local_path = Path(local_path)

        if not local_path.exists():
            raise FileNotFoundError(f"Video file not found: {local_path}")

        # Generate GCS path
        filename = filename or local_path.name
        gcs_path = f"videos/{job_id}/{filename}"

        # Upload file
        blob = self.bucket.blob(gcs_path)
        blob.upload_from_filename(
            str(local_path),
            content_type="video/mp4",
        )

        logger.info(f"Uploaded video to GCS: {gcs_path}")

        return f"gs://{self.bucket_name}/{gcs_path}"

    def upload_audio(
        self,
        local_path: str | Path,
        job_id: str,
        filename: str | None = None,
    ) -> str:
        """Upload an audio file to GCS.

        Args:
            local_path: Path to local audio file
            job_id: Video job ID
            filename: Optional custom filename

        Returns:
            GCS object path
        """
        local_path = Path(local_path)

        if not local_path.exists():
            raise FileNotFoundError(f"Audio file not found: {local_path}")

        filename = filename or local_path.name
        gcs_path = f"videos/{job_id}/audio/{filename}"

        blob = self.bucket.blob(gcs_path)
        blob.upload_from_filename(
            str(local_path),
            content_type="audio/mpeg",
        )

        logger.info(f"Uploaded audio to GCS: {gcs_path}")

        return f"gs://{self.bucket_name}/{gcs_path}"

    def upload_frame(
        self,
        local_path: str | Path,
        job_id: str,
        shot_sequence: int,
        frame_number: int,
    ) -> str:
        """Upload a frame image to GCS.

        Args:
            local_path: Path to local frame image
            job_id: Video job ID
            shot_sequence: Shot sequence number
            frame_number: Frame number within shot

        Returns:
            GCS object path
        """
        local_path = Path(local_path)

        if not local_path.exists():
            raise FileNotFoundError(f"Frame file not found: {local_path}")

        ext = local_path.suffix or ".png"
        gcs_path = f"videos/{job_id}/frames/shot_{shot_sequence:03d}/frame_{frame_number:05d}{ext}"

        blob = self.bucket.blob(gcs_path)
        blob.upload_from_filename(
            str(local_path),
            content_type="image/png",
        )

        return f"gs://{self.bucket_name}/{gcs_path}"

    def get_signed_url(
        self,
        gcs_path: str,
        expiry_seconds: int | None = None,
    ) -> str:
        """Generate a signed URL for a GCS object.

        Args:
            gcs_path: GCS path (gs://bucket/path or just path)
            expiry_seconds: URL expiry in seconds (defaults to settings)

        Returns:
            Signed URL for the object
        """
        # Strip gs:// prefix if present
        if gcs_path.startswith("gs://"):
            # Remove gs://bucket_name/ prefix
            path_parts = gcs_path[5:].split("/", 1)
            if len(path_parts) > 1:
                gcs_path = path_parts[1]

        expiry = expiry_seconds or settings.gcs_signed_url_expiry
        blob = self.bucket.blob(gcs_path)

        url = blob.generate_signed_url(
            version="v4",
            expiration=timedelta(seconds=expiry),
            method="GET",
        )

        logger.debug(f"Generated signed URL for: {gcs_path}")

        return url

    def delete_job_files(self, job_id: str) -> int:
        """Delete all files associated with a video job.

        Args:
            job_id: Video job ID

        Returns:
            Number of files deleted
        """
        prefix = f"videos/{job_id}/"
        blobs = list(self.bucket.list_blobs(prefix=prefix))

        for blob in blobs:
            blob.delete()

        count = len(blobs)
        logger.info(f"Deleted {count} files for job: {job_id}")

        return count

    def list_job_files(self, job_id: str) -> list[str]:
        """List all files for a video job.

        Args:
            job_id: Video job ID

        Returns:
            List of GCS paths
        """
        prefix = f"videos/{job_id}/"
        blobs = self.bucket.list_blobs(prefix=prefix)

        return [f"gs://{self.bucket_name}/{blob.name}" for blob in blobs]

    def file_exists(self, gcs_path: str) -> bool:
        """Check if a file exists in GCS.

        Args:
            gcs_path: GCS path

        Returns:
            True if file exists
        """
        if gcs_path.startswith("gs://"):
            path_parts = gcs_path[5:].split("/", 1)
            if len(path_parts) > 1:
                gcs_path = path_parts[1]

        blob = self.bucket.blob(gcs_path)
        return blob.exists()

    def download_file(
        self,
        gcs_path: str,
        local_path: str | Path,
    ) -> Path:
        """Download a file from GCS.

        Args:
            gcs_path: GCS path
            local_path: Local destination path

        Returns:
            Path to downloaded file
        """
        if gcs_path.startswith("gs://"):
            path_parts = gcs_path[5:].split("/", 1)
            if len(path_parts) > 1:
                gcs_path = path_parts[1]

        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)

        blob = self.bucket.blob(gcs_path)
        blob.download_to_filename(str(local_path))

        logger.debug(f"Downloaded from GCS: {gcs_path} -> {local_path}")

        return local_path
