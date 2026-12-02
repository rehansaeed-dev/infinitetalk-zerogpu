"""Reservation monotonicity and historical labels."""

from __future__ import annotations

import itertools

import pytest

from zerogpu_case_study.reservations import (
    Workload,
    estimate,
    gpu_duration,
    plan_windows,
    platform_quota_multiplier,
)


def _work(**changes):
    base = {
        "profile_id": "bf16-base",
        "resolution": "720p",
        "frame_rate": 20,
        "duration_seconds": 1,
        "steps": 20,
        "evaluations_per_step": 1,
    }
    base.update(changes)
    return Workload(**base)


def test_historical_points_are_labeled_and_other_shapes_are_extrapolated() -> None:
    twenty = estimate(_work())
    forty = estimate(_work(steps=40))
    shifted = estimate(_work(steps=21))
    assert twenty.estimated_seconds == 96.0
    assert forty.estimated_seconds == 169.3
    assert twenty.source == "historical-owner-observation"
    assert forty.extrapolated is False
    assert shifted.extrapolated is True
    assert shifted.source == "extrapolated-from-historical-seed"
    assert twenty.reservation_seconds >= twenty.estimated_seconds


def test_more_work_cannot_lower_the_reservation() -> None:
    base = estimate(_work())
    higher_resolution = estimate(_work(resolution="720p"))
    lower_resolution = estimate(_work(resolution="480p"))
    more_steps = estimate(_work(steps=30))
    more_evaluations = estimate(_work(evaluations_per_step=3))
    more_frames = estimate(_work(duration_seconds=6))
    assert higher_resolution.reservation_seconds >= lower_resolution.reservation_seconds
    assert more_steps.reservation_seconds >= base.reservation_seconds
    assert more_evaluations.reservation_seconds >= base.reservation_seconds
    assert more_frames.reservation_seconds >= base.reservation_seconds
    assert more_frames.estimated_seconds > base.estimated_seconds
    assert more_steps.estimated_seconds > base.estimated_seconds
    assert more_evaluations.estimated_seconds > base.estimated_seconds


def test_reservation_is_not_capped_to_a_quota_budget() -> None:
    long_clip = estimate(_work(duration_seconds=120, steps=40, evaluations_per_step=2))
    assert long_clip.reservation_seconds > 3600
    assert long_clip.quota_seconds == long_clip.reservation_seconds


def test_every_planned_window_length_is_4n1() -> None:
    examples = {
        20: (21,),
        80: (81,),
        81: (81,),
        82: (85,),
        200: (201,),
        201: (201,),
        202: (201, 13),
        400: (201, 201, 17),
    }
    for frames, expected in examples.items():
        plan = plan_windows(frames)
        assert plan == expected
        assert all((length - 1) % 4 == 0 for length in plan)


def test_temporal_work_grows_and_a_full_window_is_not_the_one_second_seed() -> None:
    seed = estimate(_work())
    around = [
        estimate(_work(frame_rate=1, duration_seconds=frames)).estimated_seconds
        for frames in (200, 201, 202, 400)
    ]
    full = estimate(_work(frame_rate=1, duration_seconds=201))
    assert around == sorted(around)
    assert all(later >= earlier for earlier, later in itertools.pairwise(around))
    assert around[2] > around[1]
    assert around[3] > around[2]
    assert full.windows == 1
    assert full.estimated_seconds > seed.estimated_seconds
    assert full.extrapolated is True
    assert full.source == "extrapolated-from-historical-seed"


def test_caller_supplied_window_count_is_accepted_when_it_matches_the_plan() -> None:
    one = estimate(_work(frame_rate=1, duration_seconds=201, windows=1))
    three = estimate(_work(frame_rate=1, duration_seconds=400, windows=3))
    assert one.windows == 1
    assert three.windows == 3
    with pytest.raises(ValueError, match="windows cannot understate"):
        estimate(_work(frame_rate=1, duration_seconds=400, windows=2))


def test_quota_multiplier_is_configurable() -> None:
    workload = _work()
    single = estimate(workload, quota_multiplier=1)
    double = estimate(workload, quota_multiplier=platform_quota_multiplier("xlarge"))
    assert double.reservation_seconds == single.reservation_seconds
    assert double.quota_seconds == single.quota_seconds * 2
    assert gpu_duration(workload, quota_multiplier=2) == double.reservation_seconds
