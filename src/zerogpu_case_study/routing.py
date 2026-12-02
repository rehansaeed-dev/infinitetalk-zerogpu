"""Capacity routing for the smaller and larger ZeroGPU allocations.

`large` and `xlarge` are platform size names. This module does not encode a
VRAM quantity. Current hardware sizes belong in the README, with the date they
were checked, because the platform can change them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from zerogpu_case_study.profiles import get_profile, route_for

T = TypeVar("T")
MEMORY = "memory"
QUOTA = "quota"
QUEUE = "queue"
TIMEOUT = "timeout"
INVALID_INPUT = "invalid_input"
RUNTIME = "runtime"
_RETRYABLE = {MEMORY}
_CATEGORIES = {MEMORY, QUOTA, QUEUE, TIMEOUT, INVALID_INPUT, RUNTIME}


class CapacityFailure(RuntimeError):
    """A request was not admitted or did not fit the selected allocation."""

    def __init__(self, category: str, message: str = "capacity failure") -> None:
        if category not in _CATEGORIES:
            raise ValueError(f"unknown failure category: {category}")
        self.category = category
        super().__init__(message)


@dataclass(frozen=True)
class RoutePlan:
    allocation: str
    retry_allocation: str | None
    cache_key: tuple[Any, ...] | None


@dataclass(frozen=True)
class DispatchResult:
    value: Any
    attempts: tuple[str, ...]


def classify_failure(error: BaseException) -> str:
    """Map an exception to a retry category. Only memory failures may be retried."""
    category = getattr(error, "category", None)
    if category in _CATEGORIES:
        return str(category)
    text = " ".join(str(error).lower().split())
    compact = "".join(text.split())
    if (
        "cuda out of memory" in text
        or "cuda error: out of memory" in text
        or ("nvml_success==r" in compact and "cudacachingallocator" in compact)
    ):
        return MEMORY
    if "quota" in text:
        return QUOTA
    if "queue" in text:
        return QUEUE
    if "timeout" in text or "timed out" in text:
        return TIMEOUT
    if "invalid" in text:
        return INVALID_INPUT
    return RUNTIME


def cache_key(resolution: str, image_size: tuple[int, int] | None, frame_count: int | None) -> tuple[Any, ...] | None:
    """Cache only a fully known geometry. Partial requests must not poison other calls."""
    if image_size is None or frame_count is None or len(image_size) != 2:
        return None
    width, height = image_size
    return (resolution, int(width), int(height), int(frame_count))


def plan_route(
    profile_id: str,
    resolution: str,
    *,
    policy: str = "default",
    image_size: tuple[int, int] | None = None,
    frame_count: int | None = None,
    memory_cache: set[tuple[Any, ...]] | None = None,
) -> RoutePlan:
    """Choose one allocation, plus at most one larger retry for the auto policy."""
    if policy not in {"default", "auto"}:
        raise ValueError("policy must be default or auto")
    get_profile(profile_id)
    default = route_for(profile_id, resolution)
    key = cache_key(resolution, image_size, frame_count)
    cache = memory_cache if memory_cache is not None else set()
    if policy == "auto" and profile_id == "int8-lightning" and resolution == "720p":
        if key is not None and key in cache:
            return RoutePlan("xlarge", None, key)
        return RoutePlan("large", "xlarge", key)
    return RoutePlan(default, None, key)


def dispatch(
    profile_id: str,
    resolution: str,
    execute: Callable[[str], T],
    *,
    policy: str = "default",
    image_size: tuple[int, int] | None = None,
    frame_count: int | None = None,
    memory_cache: set[tuple[Any, ...]] | None = None,
) -> DispatchResult:
    """Run a request. Auto mode retries once, and only after a memory failure.

    A retry admits a second allocation. It does not refund or reduce quota.
    """
    cache = memory_cache if memory_cache is not None else set()
    plan = plan_route(
        profile_id,
        resolution,
        policy=policy,
        image_size=image_size,
        frame_count=frame_count,
        memory_cache=cache,
    )
    try:
        value = execute(plan.allocation)
    except Exception as error:
        category = classify_failure(error)
        if category not in _RETRYABLE or plan.retry_allocation is None:
            raise
        if plan.cache_key is not None:
            cache.add(plan.cache_key)
        value = execute(plan.retry_allocation)
        return DispatchResult(value, (plan.allocation, plan.retry_allocation))
    return DispatchResult(value, (plan.allocation,))
