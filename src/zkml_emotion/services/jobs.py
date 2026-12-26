"""Bounded asynchronous background job runner with TTL cleanup."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from zkml_emotion.domain.exceptions import JobQueueFullError, ZkmlError
from zkml_emotion.domain.models import JobRecord

logger = logging.getLogger(__name__)


class JobRunner:
    """Thread-safe bounded job queue for non-blocking analysis execution."""

    def __init__(
        self,
        max_workers: int = 2,
        max_queued: int = 16,
        ttl_sec: int = 900,
    ) -> None:
        """Initialize ThreadPoolExecutor and bounded in-memory job registry."""
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="zkml-job")
        self._max_queued = max_queued
        self._ttl_sec = ttl_sec
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._pending_count = 0

    def submit(self, fn: Callable[[Callable[[int, str], None]], dict[str, Any]]) -> JobRecord:
        """Submit a background job or raise JobQueueFullError if queue depth is full."""
        now = time.time()
        with self._lock:
            self._prune_expired_locked(now)
            if self._pending_count >= self._max_queued:
                raise JobQueueFullError("Analysis queue is full. Please retry shortly.")
            job_id = uuid.uuid4().hex
            record = JobRecord(
                job_id=job_id,
                status="queued",
                created_at=now,
                updated_at=now,
                progress=5,
                message="Queued for analysis",
            )
            self._jobs[job_id] = record
            self._pending_count += 1

        try:
            self._executor.submit(self._run_job, job_id, fn)
        except Exception:
            with self._lock:
                self._jobs.pop(job_id, None)
                self._pending_count = max(0, self._pending_count - 1)
            raise
        return record

    def get(self, job_id: str) -> JobRecord | None:
        """Return a snapshot of a job record, or None if missing or expired."""
        now = time.time()
        with self._lock:
            self._prune_expired_locked(now)
            record = self._jobs.get(job_id)
            if record is None:
                return None
            return JobRecord(
                job_id=record.job_id,
                status=record.status,
                created_at=record.created_at,
                updated_at=record.updated_at,
                progress=record.progress,
                message=record.message,
                result=record.result,
                error=record.error,
            )

    def shutdown(self, wait: bool = True) -> None:
        """Shut down the underlying worker pool."""
        self._executor.shutdown(wait=wait)

    def _run_job(
        self,
        job_id: str,
        fn: Callable[[Callable[[int, str], None]], dict[str, Any]],
    ) -> None:
        """Execute job callback and transition state safely."""
        self._update(job_id, status="running", progress=15, message="Starting pipeline")
        try:
            payload = fn(lambda pct, msg: self._update(job_id, progress=pct, message=msg))
            self._update(
                job_id,
                status="completed",
                progress=100,
                message="Analysis complete",
                result=payload,
            )
        except ZkmlError as exc:
            logger.warning("Job %s failed with domain error: %s", job_id, exc)
            self._update(
                job_id,
                status="failed",
                progress=100,
                message="Analysis failed",
                error=str(exc),
            )
        except Exception:
            logger.exception("Job %s failed with unexpected internal error", job_id)
            self._update(
                job_id,
                status="failed",
                progress=100,
                message="Analysis failed",
                error="Internal processing error.",
            )
        finally:
            with self._lock:
                self._pending_count = max(0, self._pending_count - 1)

    def _update(
        self,
        job_id: str,
        *,
        status: str | None = None,
        progress: int | None = None,
        message: str | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        """Update mutable job fields under lock."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return
            if status is not None:
                record.status = status  # type: ignore[assignment]
            if progress is not None:
                record.progress = progress
            if message is not None:
                record.message = message
            if result is not None:
                record.result = result
            if error is not None:
                record.error = error
            record.updated_at = time.time()

    def _prune_expired_locked(self, now: float) -> None:
        """Remove finished jobs older than ttl_sec while lock is held."""
        expired = [
            jid
            for jid, rec in self._jobs.items()
            if rec.status in ("completed", "failed") and (now - rec.updated_at) > self._ttl_sec
        ]
        for jid in expired:
            del self._jobs[jid]
