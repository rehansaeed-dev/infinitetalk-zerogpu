"""Sanitized stage timings."""

from __future__ import annotations

import json

import pytest

from zerogpu_case_study.timing import StageTimer, TimingError, sanitize_timing


def _report(timer: StageTimer, **changes):
    fields = {"profile_id": "bf16-base", "resolution": "720p", "frame_count": 20, "success": True}
    fields.update(changes)
    return timer.report(**fields)


def test_overlapping_startup_stages_are_not_summed() -> None:
    timer = StageTimer()
    timer.start("dependency_import")
    timer.start("artifact_download")
    timer.stop("artifact_download")
    timer.stop("dependency_import")
    report = _report(timer)
    assert report["startup_stages_overlap"] is True
    assert report["startup_stages_are_additive"] is False
    assert "startup_total_seconds" not in report
    with pytest.raises(TimingError, match="must not be summed"):
        timer.sum_startup_seconds()


def test_reused_worker_restoration_can_be_zero() -> None:
    timer = StageTimer()
    timer.mark_reused_worker()
    report = _report(timer)
    stage = report["stages"][0]
    assert stage["stage"] == "worker_restoration"
    assert stage["duration_seconds"] == 0.0


def test_unavailable_restoration_stays_null() -> None:
    timer = StageTimer()
    timer.mark_unavailable("worker_restoration")
    encoded = json.dumps(_report(timer))
    assert '"duration_seconds": null' in encoded


def test_timing_json_rejects_private_material() -> None:
    timer = StageTimer()
    timer.mark_reused_worker()
    report = _report(timer)
    exported = json.loads(json.dumps(report))
    assert "prompt" not in json.dumps(exported).lower()
    for payload in (
        {**report, "prompt": "describe a person"},
        {**report, "url": "https://example.invalid/signed"},
        {**report, "token": "secret-token"},
        {**report, "path": "/tmp/private/output.mp4"},
        {**report, "exception": "Traceback CUDA failure"},
    ):
        with pytest.raises(TimingError):
            sanitize_timing(payload)
