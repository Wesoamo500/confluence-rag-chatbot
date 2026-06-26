from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

logger = logging.getLogger(__name__)

JobStatus = Literal["queued", "running", "succeeded", "failed"]
_JOB_TTL = 86_400  # 24 hours


@dataclass(slots=True)
class IngestionJob:
    job_id: str
    operation: str
    status: JobStatus = "queued"
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    result: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "operation": self.operation,
            "status": self.status,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "result": self.result,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IngestionJob:
        return cls(
            job_id=data["job_id"],
            operation=data["operation"],
            status=data["status"],
            created_at=datetime.fromisoformat(data["created_at"]),
            updated_at=datetime.fromisoformat(data["updated_at"]),
            result=data.get("result"),
            error=data.get("error"),
        )


class IngestionJobManager:
    """In-memory job manager — suitable for dev/single-process deployments."""

    def __init__(self) -> None:
        self._jobs: dict[str, IngestionJob] = {}

    def create_job(self, operation: str, work: Callable[[], Awaitable[dict[str, Any]]]) -> IngestionJob:
        job = IngestionJob(job_id=str(uuid.uuid4()), operation=operation)
        self._jobs[job.job_id] = job
        asyncio.create_task(self._run(job, work))
        return job

    def get_job(self, job_id: str) -> IngestionJob | None:
        return self._jobs.get(job_id)

    async def _run(self, job: IngestionJob, work: Callable[[], Awaitable[dict[str, Any]]]) -> None:
        self._mark(job, "running")
        try:
            job.result = await work()
            job.error = None
            self._mark(job, "succeeded")
        except Exception as exc:  # pragma: no cover
            logger.exception(
                "ingestion_job_failed",
                extra={"job_id": job.job_id, "operation": job.operation, "exception_type": exc.__class__.__name__},
            )
            job.result = None
            job.error = "Ingestion job failed. Check server logs for details."
            self._mark(job, "failed")

    def _mark(self, job: IngestionJob, status: JobStatus) -> None:
        job.status = status
        job.updated_at = datetime.now(timezone.utc)

    async def close(self) -> None:
        pass


class RedisJobManager:
    """Durable job manager backed by Redis — survives process restarts."""

    def __init__(self, redis_url: str) -> None:
        import redis.asyncio as aioredis

        self._redis: aioredis.Redis = aioredis.from_url(redis_url, decode_responses=True)

    def _key(self, job_id: str) -> str:
        return f"rag:job:{job_id}"

    async def _save(self, job: IngestionJob) -> None:
        await self._redis.set(self._key(job.job_id), json.dumps(job.to_dict()), ex=_JOB_TTL)

    def create_job(self, operation: str, work: Callable[[], Awaitable[dict[str, Any]]]) -> IngestionJob:
        job = IngestionJob(job_id=str(uuid.uuid4()), operation=operation)
        asyncio.create_task(self._run(job, work))
        return job

    async def get_job(self, job_id: str) -> IngestionJob | None:
        raw = await self._redis.get(self._key(job_id))
        if raw is None:
            return None
        return IngestionJob.from_dict(json.loads(raw))

    async def _run(self, job: IngestionJob, work: Callable[[], Awaitable[dict[str, Any]]]) -> None:
        await self._mark(job, "running")
        try:
            job.result = await work()
            job.error = None
            await self._mark(job, "succeeded")
        except Exception as exc:  # pragma: no cover
            logger.exception(
                "ingestion_job_failed",
                extra={"job_id": job.job_id, "operation": job.operation, "exception_type": exc.__class__.__name__},
            )
            job.result = None
            job.error = "Ingestion job failed. Check server logs for details."
            await self._mark(job, "failed")

    async def _mark(self, job: IngestionJob, status: JobStatus) -> None:
        job.status = status
        job.updated_at = datetime.now(timezone.utc)
        await self._save(job)

    async def close(self) -> None:
        await self._redis.aclose()
