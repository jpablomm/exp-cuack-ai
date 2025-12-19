"""Job persistence using Redis with fallback to in-memory storage.

This module provides job storage abstraction that uses Redis when available,
falling back to in-memory storage for development and testing.
"""

import json
import logging
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Iterator

import redis.asyncio as redis

from video_generator.config import get_settings
from video_generator.models import VideoJob

logger = logging.getLogger(__name__)


class JobStore(ABC):
    """Abstract base class for job storage."""

    @abstractmethod
    async def save(self, job: VideoJob) -> None:
        """Save a job to storage."""
        pass

    @abstractmethod
    async def get(self, job_id: str) -> VideoJob | None:
        """Get a job by ID."""
        pass

    @abstractmethod
    async def delete(self, job_id: str) -> bool:
        """Delete a job by ID. Returns True if deleted."""
        pass

    @abstractmethod
    async def list_all(self) -> list[VideoJob]:
        """List all jobs."""
        pass

    @abstractmethod
    async def exists(self, job_id: str) -> bool:
        """Check if a job exists."""
        pass

    @abstractmethod
    async def close(self) -> None:
        """Close the storage connection."""
        pass


class InMemoryJobStore(JobStore):
    """In-memory job storage for development and testing."""

    def __init__(self) -> None:
        """Initialize in-memory store."""
        self._jobs: dict[str, VideoJob] = {}
        logger.info("Initialized in-memory job store")

    async def save(self, job: VideoJob) -> None:
        """Save a job to memory."""
        self._jobs[job.id] = job
        logger.debug(f"Saved job {job.id} to memory")

    async def get(self, job_id: str) -> VideoJob | None:
        """Get a job by ID."""
        return self._jobs.get(job_id)

    async def delete(self, job_id: str) -> bool:
        """Delete a job by ID."""
        if job_id in self._jobs:
            del self._jobs[job_id]
            logger.debug(f"Deleted job {job_id} from memory")
            return True
        return False

    async def list_all(self) -> list[VideoJob]:
        """List all jobs."""
        return list(self._jobs.values())

    async def exists(self, job_id: str) -> bool:
        """Check if a job exists."""
        return job_id in self._jobs

    async def close(self) -> None:
        """No-op for in-memory store."""
        pass


class RedisJobStore(JobStore):
    """Redis-based job storage with TTL support."""

    KEY_PREFIX = "video_job:"

    def __init__(self, redis_url: str, ttl_seconds: int = 86400) -> None:
        """Initialize Redis connection.

        Args:
            redis_url: Redis connection URL (e.g., redis://localhost:6379/0)
            ttl_seconds: Time-to-live for jobs in seconds (default: 24 hours)
        """
        self._redis: redis.Redis = redis.from_url(redis_url, decode_responses=True)
        self._ttl = ttl_seconds
        self._connected = False
        logger.info(f"Initialized Redis job store (TTL: {ttl_seconds}s)")

    def _key(self, job_id: str) -> str:
        """Generate Redis key for a job ID."""
        return f"{self.KEY_PREFIX}{job_id}"

    async def _ensure_connected(self) -> bool:
        """Ensure Redis connection is active."""
        if not self._connected:
            try:
                await self._redis.ping()
                self._connected = True
                logger.info("Redis connection established")
            except Exception as e:
                logger.error(f"Redis connection failed: {e}")
                return False
        return True

    async def save(self, job: VideoJob) -> None:
        """Save a job to Redis with TTL."""
        if not await self._ensure_connected():
            raise ConnectionError("Redis not available")

        key = self._key(job.id)
        # Serialize job to JSON
        job_data = job.model_dump_json()

        # Save with TTL
        await self._redis.setex(key, self._ttl, job_data)
        logger.debug(f"Saved job {job.id} to Redis (TTL: {self._ttl}s)")

    async def get(self, job_id: str) -> VideoJob | None:
        """Get a job by ID from Redis."""
        if not await self._ensure_connected():
            return None

        key = self._key(job_id)
        job_data = await self._redis.get(key)

        if job_data is None:
            return None

        try:
            return VideoJob.model_validate_json(job_data)
        except Exception as e:
            logger.error(f"Failed to deserialize job {job_id}: {e}")
            return None

    async def delete(self, job_id: str) -> bool:
        """Delete a job from Redis."""
        if not await self._ensure_connected():
            return False

        key = self._key(job_id)
        deleted = await self._redis.delete(key)
        if deleted:
            logger.debug(f"Deleted job {job_id} from Redis")
        return deleted > 0

    async def list_all(self) -> list[VideoJob]:
        """List all jobs from Redis."""
        if not await self._ensure_connected():
            return []

        jobs: list[VideoJob] = []
        pattern = f"{self.KEY_PREFIX}*"

        # Use SCAN for production safety (doesn't block)
        cursor = 0
        while True:
            cursor, keys = await self._redis.scan(cursor, match=pattern, count=100)
            for key in keys:
                job_data = await self._redis.get(key)
                if job_data:
                    try:
                        jobs.append(VideoJob.model_validate_json(job_data))
                    except Exception as e:
                        logger.warning(f"Failed to deserialize job from {key}: {e}")
            if cursor == 0:
                break

        return jobs

    async def exists(self, job_id: str) -> bool:
        """Check if a job exists in Redis."""
        if not await self._ensure_connected():
            return False

        key = self._key(job_id)
        return await self._redis.exists(key) > 0

    async def extend_ttl(self, job_id: str, additional_seconds: int | None = None) -> bool:
        """Extend the TTL for a job.

        Args:
            job_id: Job ID to extend
            additional_seconds: Additional seconds to add (default: reset to full TTL)

        Returns:
            True if TTL was extended
        """
        if not await self._ensure_connected():
            return False

        key = self._key(job_id)
        ttl = additional_seconds or self._ttl
        return await self._redis.expire(key, ttl)

    async def get_ttl(self, job_id: str) -> int:
        """Get remaining TTL for a job in seconds.

        Returns:
            -2 if key doesn't exist, -1 if no TTL, otherwise seconds remaining
        """
        if not await self._ensure_connected():
            return -2

        key = self._key(job_id)
        return await self._redis.ttl(key)

    async def close(self) -> None:
        """Close Redis connection."""
        await self._redis.close()
        self._connected = False
        logger.info("Redis connection closed")


# Global job store instance
_job_store: JobStore | None = None


async def get_job_store() -> JobStore:
    """Get or create the job store instance.

    Uses Redis if REDIS_URL is configured, otherwise falls back to in-memory storage.
    """
    global _job_store

    if _job_store is not None:
        return _job_store

    settings = get_settings()

    if settings.redis_url:
        try:
            store = RedisJobStore(
                redis_url=settings.redis_url,
                ttl_seconds=settings.redis_job_ttl,
            )
            # Test connection
            await store._ensure_connected()
            _job_store = store
            logger.info("Using Redis for job storage")
        except Exception as e:
            logger.warning(f"Redis unavailable, falling back to in-memory storage: {e}")
            _job_store = InMemoryJobStore()
    else:
        logger.info("REDIS_URL not configured, using in-memory storage")
        _job_store = InMemoryJobStore()

    return _job_store


async def shutdown_job_store() -> None:
    """Shutdown the job store and close connections."""
    global _job_store

    if _job_store is not None:
        await _job_store.close()
        _job_store = None
        logger.info("Job store shutdown complete")
