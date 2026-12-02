"""Sanitized stage timings for cold start, packing, restoration, and inference.

Elapsed time uses ``time.perf_counter``. Event timestamps use UTC.
Overlapping startup stages are retained and must not be added together.
Missing SDK timings stay null.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

STARTUP_STAGES = (
    "dependency_import",
    "artifact_download",
    "checkpoint_read",
    "dtype_conversion",
    "model_construction",
    "emulated_cuda_registration",
    "zerogpu_packing",
)
REQUEST_STAGES = (
    "allocation_call",
    "worker_cuda_init",
    "worker_restoration",
    "conditioning",
    "denoising",
    "vae_decode",
    "encoding",
    "cleanup",
)
STAGES = STARTUP_STAGES + REQUEST_STAGES
_FORBIDDEN_KEYS = {
    "prompt",
    "path",
    "paths",
    "url",
    "token",
    "authorization",
    "cookie",
    "password",
    "secret",
    "exception",
    "error",
    "traceback",
    "repo",
    "repository",
    "user",
    "user_id",
}


class TimingError(ValueError):
    """A timing record is incomplete or would leak private data."""


@dataclass
class _Span:
    stage: str
    started_counter: float
    stopped_counter: float | None = None
    started_at: str = ""
    duration_seconds: float | None = None
    unavailable: bool = False

    def close(self, when: float) -> None:
        self.stopped_counter = when
        self.duration_seconds = when - self.started_counter


class StageTimer:
    def __init__(self) -> None:
        self._open: dict[str, _Span] = {}
        self._closed: list[_Span] = []

    def start(self, stage: str) -> str:
        self._check_stage(stage)
        if stage in self._open:
            raise TimingError(f"stage already open: {stage}")
        span = _Span(stage, time.perf_counter(), started_at=_utc_now())
        self._open[stage] = span
        return stage

    def stop(self, stage: str) -> float:
        try:
            span = self._open.pop(stage)
        except KeyError as exc:
            raise TimingError(f"stage is not open: {stage}") from exc
        span.close(time.perf_counter())
        self._closed.append(span)
        if span.duration_seconds is None:
            raise TimingError("stage duration was not recorded")
        return span.duration_seconds

    def mark_unavailable(self, stage: str) -> None:
        """Record that an SDK timing does not exist. The duration stays null."""
        self._check_stage(stage)
        self._closed.append(
            _Span(stage, time.perf_counter(), started_at=_utc_now(), unavailable=True)
        )

    def mark_reused_worker(self) -> None:
        """A warm worker did no new tensor restoration."""
        self._closed.append(
            _Span(
                "worker_restoration",
                time.perf_counter(),
                started_at=_utc_now(),
                duration_seconds=0.0,
            )
        )

    def report(self, *, profile_id: str, resolution: str, frame_count: int, success: bool) -> dict[str, Any]:
        if self._open:
            raise TimingError("close every stage before reporting")
        payload: dict[str, Any] = {
            "schema_version": "1",
            "profile_id": profile_id,
            "resolution": resolution,
            "frame_count": frame_count,
            "success": success,
            "startup_stages_overlap": self._startup_overlaps(),
            "startup_stages_are_additive": False,
            "stages": [
                {
                    "stage": span.stage,
                    "started_at": span.started_at,
                    "duration_seconds": span.duration_seconds,
                }
                for span in self._closed
            ],
            "notes": [
                "Overlapping startup stages must not be summed.",
                "Null durations were not measured and must not be guessed.",
            ],
        }
        return sanitize_timing(payload)

    def sum_startup_seconds(self) -> float:
        if self._startup_overlaps():
            raise TimingError("overlapping startup stages must not be summed")
        raise TimingError("startup stages are reported individually")

    def _startup_overlaps(self) -> bool:
        spans = [
            span
            for span in self._closed
            if span.stage in STARTUP_STAGES and span.stopped_counter is not None
        ]
        for left in spans:
            for right in spans:
                if left is right or left.started_counter is None or right.started_counter is None:
                    continue
                if left.stopped_counter is None or right.stopped_counter is None:
                    continue
                if left.started_counter < right.stopped_counter and right.started_counter < left.stopped_counter:
                    return True
        return False

    @staticmethod
    def _check_stage(stage: str) -> None:
        if stage not in STAGES:
            raise TimingError(f"unknown stage: {stage}")


def sanitize_timing(payload: dict[str, Any]) -> dict[str, Any]:
    """Reject records that carry prompts, paths, URLs, credentials, or raw errors."""
    _walk(payload)
    return payload


def export_timing(payload: dict[str, Any]) -> str:
    clean = sanitize_timing(payload)
    return json.dumps(clean, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _walk(value: Any) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() in _FORBIDDEN_KEYS:
                raise TimingError("timing record contains a forbidden field")
            _walk(item)
        return
    if isinstance(value, list):
        for item in value:
            _walk(item)
        return
    if isinstance(value, str):
        lowered = value.lower()
        if (
            "://" in lowered
            or "token" in lowered
            or "bearer " in lowered
            or "prompt" in lowered
            or ":\\" in value
            or value.startswith("/")
            or "traceback" in lowered
        ):
            raise TimingError("timing record contains unsafe text")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
