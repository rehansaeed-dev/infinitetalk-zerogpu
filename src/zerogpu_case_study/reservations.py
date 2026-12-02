"""Dynamic GPU-duration estimates.

Two one-second 720p dense-BF16 owner observations anchor the seed formula.
Matching those observations is labeled historical evidence. Every other shape
is an extrapolation. The quota multiplier is an input because platform policy
changes. Nothing here silently lowers a result to fit an allowance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

# Checked against the ZeroGPU documentation on 2026-12-02. Not a permanent policy.
PLATFORM_QUOTA_MULTIPLIER = {"large": 1.0, "xlarge": 2.0}
REFERENCE_WIDTH = 960
REFERENCE_HEIGHT = 960
MAX_WINDOW_FRAMES = 201
WINDOW_OVERLAP_FRAMES = 9
REFERENCE_SEED_FRAMES = 21
RESOLUTION_BUCKETS = {"480p": (640, 640), "720p": (960, 960)}

# Owner observations for one-second 720p BF16 base runs. Not CI benchmarks.
OBSERVED_20_STEP_SECONDS = 96.0
OBSERVED_40_STEP_SECONDS = 169.3
SECONDS_PER_EVALUATION = (OBSERVED_40_STEP_SECONDS - OBSERVED_20_STEP_SECONDS) / 20
FIXED_OVERHEAD_SECONDS = OBSERVED_20_STEP_SECONDS - SECONDS_PER_EVALUATION * 20


@dataclass(frozen=True)
class Workload:
    profile_id: str
    resolution: str
    frame_rate: float
    duration_seconds: float
    steps: int
    evaluations_per_step: int
    windows: int | None = None


@dataclass(frozen=True)
class Reservation:
    estimated_seconds: float
    reservation_seconds: int
    quota_seconds: float
    source: str
    extrapolated: bool
    frames: int
    windows: int
    shape_factor: float
    quota_multiplier: float


def platform_quota_multiplier(size: str) -> float:
    """Return the multiplier documented on 2026-12-02 for a platform size name."""
    try:
        return PLATFORM_QUOTA_MULTIPLIER[size]
    except KeyError as exc:
        raise ValueError("size must be large or xlarge") from exc


def frame_count(duration_seconds: float, frame_rate: float) -> int:
    duration = _positive(duration_seconds, "duration")
    rate = _positive(frame_rate, "frame rate")
    frames = round(duration * rate)
    if frames < 1:
        raise ValueError("duration and frame rate must produce at least one frame")
    return frames


def plan_windows(frames: int) -> tuple[int, ...]:
    """Plan model windows: at most 201 frames, every length 4n+1, 9-frame overlap.

    Output frames that fit in one window are raised to the next 4n+1 length.
    The one-second historical clip is 20 output frames, so its model window is
    21 frames, which is the temporal reference. Continuation windows overlap
    the previous window by 9 frames and are also 4n+1.
    """
    remaining_frames = _whole(frames, "frames")
    if remaining_frames <= MAX_WINDOW_FRAMES:
        return (_snap_4n1(remaining_frames),)
    lengths: list[int] = []
    covered = 0
    while covered < remaining_frames:
        if not lengths:
            length = MAX_WINDOW_FRAMES
            advance = length
        else:
            raw = remaining_frames - covered + WINDOW_OVERLAP_FRAMES
            if raw >= MAX_WINDOW_FRAMES:
                length = MAX_WINDOW_FRAMES
            else:
                length = _snap_4n1(raw)
            advance = length - WINDOW_OVERLAP_FRAMES
            if advance < 1:
                raise ValueError("window overlap does not advance")
        lengths.append(length)
        covered += advance
    return tuple(lengths)


def window_count(frames: int) -> int:
    return len(plan_windows(frames))


def estimate(
    workload: Workload | dict[str, Any],
    *args: Any,
    headroom: float = 0.25,
    quota_multiplier: float = 1.0,
    **kwargs: Any,
) -> Reservation:
    """Estimate a reservation. Extra arguments keep Gradio progress callbacks usable."""
    del args, kwargs
    work = _coerce(workload)
    frames = frame_count(work.duration_seconds, work.frame_rate)
    lengths = _lengths_for_count(frames, work.windows)
    windows = len(lengths)
    shape = _shape(work.resolution)
    steps = _whole(work.steps, "steps")
    evaluations = _whole(work.evaluations_per_step, "evaluations")
    predicted = _predict(lengths, steps, evaluations, shape)
    source = "extrapolated-from-historical-seed"
    extrapolated = True
    observed = _matching_observation(work, frames, windows, shape, steps, evaluations)
    if observed is not None:
        predicted = observed
        source = "historical-owner-observation"
        extrapolated = False
    if not math.isfinite(predicted) or predicted <= 0:
        raise ValueError("estimate must be a positive finite number")
    margin = _headroom(headroom)
    multiplier = _positive(quota_multiplier, "quota multiplier")
    reserved = math.ceil(predicted * (1.0 + margin))
    return Reservation(
        estimated_seconds=predicted,
        reservation_seconds=reserved,
        quota_seconds=reserved * multiplier,
        source=source,
        extrapolated=extrapolated,
        frames=frames,
        windows=windows,
        shape_factor=shape,
        quota_multiplier=multiplier,
    )


def gpu_duration(
    workload: Workload | dict[str, Any],
    *args: Any,
    headroom: float = 0.25,
    quota_multiplier: float = 1.0,
    **kwargs: Any,
) -> int:
    """Return seconds for ``@spaces.GPU(duration=gpu_duration)``."""
    return estimate(
        workload,
        *args,
        headroom=headroom,
        quota_multiplier=quota_multiplier,
        **kwargs,
    ).reservation_seconds


def probe_duration(
    width: int,
    height: int,
    frames: int,
    steps: int,
    evaluations: int,
    windows: int,
    *args: Any,
    **kwargs: Any,
) -> int:
    """Duration callback with the same positional inputs as the example probes."""
    del args, kwargs
    area = _whole(width, "width") * _whole(height, "height")
    reference = REFERENCE_WIDTH * REFERENCE_HEIGHT
    shape = area / reference
    lengths = _lengths_for_count(frames, windows)
    predicted = _predict(
        lengths,
        _whole(steps, "steps"),
        _whole(evaluations, "evaluations"),
        shape,
    )
    return math.ceil(predicted * 1.25)


def _matching_observation(
    work: Workload,
    frames: int,
    windows: int,
    shape: float,
    steps: int,
    evaluations: int,
) -> float | None:
    if (
        work.profile_id == "bf16-base"
        and work.resolution == "720p"
        and frames == 20
        and windows == 1
        and math.isclose(shape, 1.0)
        and evaluations == 1
        and math.isclose(work.duration_seconds, 1.0)
        and math.isclose(work.frame_rate, 20.0)
    ):
        if steps == 20:
            return OBSERVED_20_STEP_SECONDS
        if steps == 40:
            return OBSERVED_40_STEP_SECONDS
    return None


def _lengths_for_count(frames: int, windows: int | None) -> tuple[int, ...]:
    planned = plan_windows(frames)
    if windows is None:
        return planned
    supplied = _whole(windows, "windows")
    if supplied < len(planned):
        raise ValueError("windows cannot understate the frame plan")
    if supplied == len(planned):
        return planned
    return planned + (MAX_WINDOW_FRAMES,) * (supplied - len(planned))


def _predict(lengths: tuple[int, ...], steps: int, evaluations: int, shape: float) -> float:
    """Scale the historical seed by window shape. This is a heuristic outside that seed."""
    temporal = sum(lengths) / REFERENCE_SEED_FRAMES
    return (
        FIXED_OVERHEAD_SECONDS * len(lengths)
        + SECONDS_PER_EVALUATION * steps * evaluations * temporal * shape
    )


def _snap_4n1(value: int) -> int:
    snapped = ((max(value, 1) - 1 + 3) // 4) * 4 + 1
    return min(MAX_WINDOW_FRAMES, snapped)


def _shape(resolution: str) -> float:
    try:
        width, height = RESOLUTION_BUCKETS[resolution]
    except KeyError as exc:
        raise ValueError("resolution must be 480p or 720p") from exc
    return (width * height) / (REFERENCE_WIDTH * REFERENCE_HEIGHT)


def _coerce(workload: Workload | dict[str, Any]) -> Workload:
    if isinstance(workload, Workload):
        return workload
    if isinstance(workload, dict):
        required = (
            "profile_id",
            "resolution",
            "frame_rate",
            "duration_seconds",
            "steps",
            "evaluations_per_step",
        )
        missing = [key for key in required if key not in workload]
        if missing:
            raise ValueError(f"workload is missing {missing[0]}")
        return Workload(
            profile_id=str(workload["profile_id"]),
            resolution=str(workload["resolution"]),
            frame_rate=float(workload["frame_rate"]),
            duration_seconds=float(workload["duration_seconds"]),
            steps=int(workload["steps"]),
            evaluations_per_step=int(workload["evaluations_per_step"]),
            windows=None if workload.get("windows") is None else int(workload["windows"]),
        )
    raise TypeError("workload must be a Workload or a mapping")


def _positive(value: float, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a positive finite number") from exc
    if isinstance(value, bool) or not math.isfinite(number) or number <= 0:
        raise ValueError(f"{label} must be a positive finite number")
    return number


def _whole(value: int, label: str) -> int:
    number = _positive(value, label)
    if not number.is_integer():
        raise ValueError(f"{label} must be a positive integer")
    return int(number)


def _headroom(value: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("headroom must be zero or positive") from exc
    if isinstance(value, bool) or not math.isfinite(number) or number < 0:
        raise ValueError("headroom must be zero or positive")
    return number
