"""Lightweight in-process bounded async job queue with atomic TTL-managed result storage."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import secrets
import tempfile
import time
from typing import Any, Callable, Literal

from nasca.server.config import LimitsConfig

logger = logging.getLogger("nasca.server.jobs")

JobStatus = Literal["queued", "running", "completed", "failed", "expired"]


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_result_atomic(job_dir: Path, job_id: str, payload: bytes) -> Path:
    target = job_dir / f"{job_id}.bin"
    tmp = job_dir / f".{job_id}.tmp"
    try:
        with tmp.open("wb") as fh:
            fh.write(payload)
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


@dataclass
class JobRecord:
    job_id: str
    kind: Literal["query", "profile"]
    status: JobStatus
    created_at: str
    created_mono: float
    owner_principal: str | None = None
    owner_is_key: bool = False
    started_at: str | None = None
    finished_at: str | None = None
    finished_mono: float | None = None
    error: str | None = None
    result_path: Path | None = None
    result_bytes: int | None = None
    content_type: str | None = None
    active_downloads: int = 0
    pending_unlink: bool = False


class JobManager:
    """Bounded in-process asyncio worker pool for batch queries (zero Redis required)."""

    def __init__(self, limits: LimitsConfig, *, max_workers: int = 1) -> None:
        self.limits = limits
        self.max_workers = max(1, int(max_workers))
        self._owns_tmp = limits.job_dir is None
        if limits.job_dir is not None:
            self.job_dir = Path(limits.job_dir)
            self.job_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.job_dir = Path(tempfile.mkdtemp(prefix="nasca_jobs_"))

        self._jobs: dict[str, JobRecord] = {}
        self._queue: asyncio.Queue[tuple[str, Callable[[], tuple[bytes, str]]]] = asyncio.Queue(
            maxsize=max(1, limits.max_queued_jobs)
        )
        self._worker_tasks: list[asyncio.Task[None]] = []
        self._reaper_task: asyncio.Task[None] | None = None
        self._active_running = 0

    @property
    def active_count(self) -> int:
        return self._active_running

    @property
    def queued_count(self) -> int:
        return self._queue.qsize()

    def has_capacity(self) -> bool:
        return not self._queue.full()

    def _sweep_orphaned_files(self) -> None:
        """Remove stale `.bin`/`.tmp` files left behind by previous crashes in `job_dir`."""
        try:
            for child in self.job_dir.iterdir():
                if child.is_file() and (child.suffix == ".bin" or child.suffix == ".tmp"):
                    try:
                        child.unlink(missing_ok=True)
                    except OSError:
                        pass
        except OSError:
            pass

    async def start(self) -> None:
        self._sweep_orphaned_files()
        for idx in range(self.max_workers):
            self._worker_tasks.append(
                asyncio.create_task(self._worker_loop(), name=f"nasca-job-worker-{idx}")
            )
        self._reaper_task = asyncio.create_task(self._reaper_loop(), name="nasca-job-reaper")

    async def stop(self) -> None:
        tasks = list(self._worker_tasks)
        if self._reaper_task is not None:
            tasks.append(self._reaper_task)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._worker_tasks.clear()
        self._reaper_task = None
        for rec in list(self._jobs.values()):
            self._unlink_result(rec, force=True)
        if self._owns_tmp:
            try:
                self.job_dir.rmdir()
            except OSError:
                pass

    def submit(
        self,
        kind: Literal["query", "profile"],
        runner: Callable[[], tuple[bytes, str]],
        *,
        owner_principal: str | None = None,
        owner_is_key: bool = False,
    ) -> JobRecord:
        job_id = secrets.token_urlsafe(16)
        rec = JobRecord(
            job_id=job_id,
            kind=kind,
            status="queued",
            created_at=_utc_iso(),
            created_mono=time.monotonic(),
            owner_principal=owner_principal,
            owner_is_key=owner_is_key,
        )
        try:
            self._queue.put_nowait((job_id, runner))
        except asyncio.QueueFull as exc:
            raise OverflowError("Job queue is full; please retry shortly") from exc
        self._jobs[job_id] = rec
        return rec

    def get(self, job_id: str) -> JobRecord | None:
        rec = self._jobs.get(job_id)
        if rec is None:
            return None
        self._expire_if_needed(rec, time.monotonic())
        return rec

    def acquire_download(self, rec: JobRecord) -> Path | None:
        """Pin `rec.result_path` against concurrent TTL/quota eviction while FileResponse streams."""
        self._expire_if_needed(rec, time.monotonic())
        if rec.status != "completed" or rec.result_path is None or not rec.result_path.is_file():
            return None
        rec.active_downloads += 1
        return rec.result_path

    def release_download(self, rec: JobRecord) -> None:
        rec.active_downloads = max(0, rec.active_downloads - 1)
        if rec.active_downloads == 0 and rec.pending_unlink:
            self._unlink_result(rec, force=True)

    def _unlink_result(self, rec: JobRecord, *, force: bool = False) -> None:
        if rec.result_path is None:
            return
        if not force and rec.active_downloads > 0:
            rec.pending_unlink = True
            return
        try:
            rec.result_path.unlink(missing_ok=True)
        except OSError:
            pass
        rec.result_path = None
        rec.pending_unlink = False

    def _expire_if_needed(self, rec: JobRecord, now: float) -> None:
        if (
            rec.status == "completed"
            and rec.finished_mono is not None
            and (now - rec.finished_mono) > self.limits.job_ttl_seconds
        ):
            self._unlink_result(rec)
            rec.status = "expired"
            rec.error = "Job result expired after TTL"

    def enforce_ttl_and_quota(self) -> None:
        now = time.monotonic()
        completed: list[JobRecord] = []
        total_bytes = 0
        for rec in list(self._jobs.values()):
            self._expire_if_needed(rec, now)
            if rec.status == "completed" and rec.result_path is not None and not rec.pending_unlink:
                completed.append(rec)
                total_bytes += int(rec.result_bytes or 0)
            elif (
                rec.status in ("failed", "expired")
                and rec.active_downloads == 0
                and rec.finished_mono is not None
                and (now - rec.finished_mono) > max(self.limits.job_ttl_seconds * 2.0, 60.0)
            ):
                self._jobs.pop(rec.job_id, None)

        if total_bytes > self.limits.job_disk_quota_bytes:
            completed.sort(key=lambda r: r.finished_mono or 0.0)
            for rec in completed:
                if total_bytes <= self.limits.job_disk_quota_bytes:
                    break
                total_bytes -= int(rec.result_bytes or 0)
                self._unlink_result(rec)
                rec.status = "expired"
                rec.error = "Evicted due to server job disk quota"

    async def _reaper_loop(self) -> None:
        sleep_s = min(30.0, max(1.0, self.limits.job_ttl_seconds / 4.0))
        while True:
            await asyncio.sleep(sleep_s)
            self.enforce_ttl_and_quota()

    async def _worker_loop(self) -> None:
        while True:
            job_id, runner = await self._queue.get()
            rec = self._jobs.get(job_id)
            if rec is None:
                runner = None  # type: ignore[assignment]
                self._queue.task_done()
                continue
            self._active_running += 1
            rec.status = "running"
            rec.started_at = _utc_iso()
            try:
                payload, content_type = await asyncio.to_thread(runner)
                if len(payload) > self.limits.max_response_bytes:
                    rec.status = "failed"
                    rec.error = (
                        f"Result payload ({len(payload)} bytes) exceeds server limit "
                        f"({self.limits.max_response_bytes} bytes); narrow --where filters or split BED intervals"
                    )
                else:
                    target = await asyncio.to_thread(
                        _write_result_atomic, self.job_dir, job_id, payload
                    )
                    rec.result_path = target
                    rec.result_bytes = len(payload)
                    rec.content_type = content_type
                    rec.status = "completed"
            except Exception as exc:
                logger.exception("Async job %s failed", job_id)
                rec.status = "failed"
                rec.error = str(exc) if isinstance(exc, ValueError) else "Query execution failed"
            finally:
                runner = None  # type: ignore[assignment]
                rec.finished_at = _utc_iso()
                rec.finished_mono = time.monotonic()
                self._active_running -= 1
                self.enforce_ttl_and_quota()
                self._queue.task_done()

    def to_status_dict(self, rec: JobRecord) -> dict[str, Any]:
        return {
            "job_id": rec.job_id,
            "kind": rec.kind,
            "status": rec.status,
            "created_at": rec.created_at,
            "started_at": rec.started_at,
            "finished_at": rec.finished_at,
            "error": rec.error,
            "result_bytes": rec.result_bytes,
            "content_type": rec.content_type,
            "status_url": f"/v1/jobs/{rec.job_id}",
            "result_url": f"/v1/jobs/{rec.job_id}/result",
        }
