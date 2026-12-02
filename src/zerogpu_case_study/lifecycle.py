"""Parent-process lifecycle for an on-demand ZeroGPU worker.

The model is pure Python. It checks event order. It does not allocate a GPU.
"""

from __future__ import annotations

import re

STARTUP_EVENTS = (
    "container_startup",
    "import_spaces",
    "cpu_checkpoint_preparation",
    "module_scope_model_construction",
    "emulated_cuda_registration",
    "zerogpu_tensor_packing",
    "gradio_ready",
)
REQUEST_EVENTS = (
    "gpu_request_admission",
    "worker_restored",
    "inference",
    "cpu_media_encoding",
    "request_cleanup",
    "gpu_release",
)
_IMPORT_LINE = re.compile(r"^\s*(?:import|from)\s+([A-Za-z0-9_\.]+)")


class LifecycleError(ValueError):
    """A startup or request event broke the ZeroGPU parent/worker contract."""


def validate_lifecycle(events: list[str]) -> None:
    """Reject sequences that could not happen on a fork-based ZeroGPU Space."""
    if not events:
        raise LifecycleError("lifecycle is empty")
    phase = "startup"
    startup_index = 0
    request_index = 0
    spaces_imported = False
    torch_imported = False
    for event in events:
        if event == "import_torch":
            if not spaces_imported:
                raise LifecycleError("import torch before spaces")
            if torch_imported or phase != "startup" or startup_index != 2:
                raise LifecycleError("import torch is only valid immediately after import spaces")
            torch_imported = True
            continue
        if phase == "startup":
            expected = STARTUP_EVENTS[startup_index]
            if event != expected:
                raise LifecycleError(f"expected {expected}")
            if event == "import_spaces":
                spaces_imported = True
            startup_index += 1
            if startup_index == len(STARTUP_EVENTS):
                phase = "ready"
            continue
        if phase == "ready":
            if event != REQUEST_EVENTS[0]:
                raise LifecycleError("expected gpu_request_admission")
            phase = "request"
            request_index = 1
            continue
        if phase == "request":
            expected = REQUEST_EVENTS[request_index]
            if event != expected:
                raise LifecycleError(f"expected {expected}")
            request_index += 1
            if request_index == len(REQUEST_EVENTS):
                phase = "released"
            continue
        if event == "warm_worker_reuse":
            phase = "ready"
            continue
        raise LifecycleError("unexpected event after gpu release")
    if phase == "startup" or phase == "request":
        raise LifecycleError("lifecycle ended before the parent or the request finished")


def audit_import_order(source: str) -> None:
    """Fail when a module imports Torch before the ZeroGPU `spaces` package."""
    spaces_line = None
    torch_line = None
    for number, line in enumerate(source.splitlines(), start=1):
        code = line.split("#", 1)[0]
        match = _IMPORT_LINE.match(code)
        if match is None:
            continue
        root = match.group(1).split(".", 1)[0]
        if root == "spaces" and spaces_line is None:
            spaces_line = number
        elif root == "torch" and torch_line is None:
            torch_line = number
    if torch_line is not None and (spaces_line is None or torch_line < spaces_line):
        raise LifecycleError("import torch before spaces")
