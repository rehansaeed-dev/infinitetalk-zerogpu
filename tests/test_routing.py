"""Capacity routing without a GPU."""

from __future__ import annotations

import pytest

from zerogpu_case_study.routing import CapacityFailure, dispatch


def test_quantized_480p_uses_the_smaller_allocation() -> None:
    calls = []

    def execute(size):
        calls.append(size)
        return "ok"

    result = dispatch("int8-lightning", "480p", execute)
    assert result.attempts == ("large",)
    assert calls == ["large"]


def test_quantized_720p_uses_the_larger_allocation() -> None:
    calls = []

    def execute(size):
        calls.append(size)
        return "ok"

    result = dispatch("int8-lightning", "720p", execute)
    assert result.attempts == ("xlarge",)
    assert calls == ["xlarge"]


def test_auto_retries_only_a_recognized_memory_failure_and_caches_exact_geometry() -> None:
    cache: set[tuple] = set()
    calls = []

    def execute(size):
        calls.append(size)
        if size == "large":
            raise CapacityFailure("memory")
        return "ok"

    geometry = {"image_size": (1280, 720), "frame_count": 81, "policy": "auto", "memory_cache": cache}
    first = dispatch("int8-lightning", "720p", execute, **geometry)
    second = dispatch("int8-lightning", "720p", execute, **geometry)
    assert first.attempts == ("large", "xlarge")
    assert second.attempts == ("xlarge",)
    assert calls == ["large", "xlarge", "xlarge"]
    other = dispatch(
        "int8-lightning",
        "720p",
        execute,
        image_size=(720, 1280),
        frame_count=81,
        policy="auto",
        memory_cache=cache,
    )
    assert other.attempts == ("large", "xlarge")


def test_auto_without_geometry_retries_once_but_does_not_cache() -> None:
    cache: set[tuple] = set()
    calls = []

    def execute(size):
        calls.append(size)
        if size == "large":
            raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
        return "ok"

    for _ in range(2):
        dispatch("int8-lightning", "720p", execute, policy="auto", memory_cache=cache)
    assert calls == ["large", "xlarge", "large", "xlarge"]
    assert cache == set()


@pytest.mark.parametrize(
    "error",
    [
        CapacityFailure("quota"),
        CapacityFailure("queue"),
        CapacityFailure("timeout"),
        CapacityFailure("invalid_input"),
        RuntimeError("queue is full"),
        RuntimeError("quota exceeded"),
        RuntimeError("timed out"),
        RuntimeError("invalid tensor shape"),
        RuntimeError("device-side assert"),
    ],
)
def test_non_memory_failures_are_not_retried(error: Exception) -> None:
    calls = []

    def execute(size):
        calls.append(size)
        raise error

    with pytest.raises(type(error)):
        dispatch(
            "int8-lightning",
            "720p",
            execute,
            policy="auto",
            image_size=(1280, 720),
            frame_count=81,
        )
    assert calls == ["large"]
