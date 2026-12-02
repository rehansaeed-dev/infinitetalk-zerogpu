"""Lifecycle order and the example import audit."""

from __future__ import annotations

from pathlib import Path

import pytest

from zerogpu_case_study.lifecycle import LifecycleError, audit_import_order, validate_lifecycle

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "zerogpu_probe_app.py"

STARTUP = [
    "container_startup",
    "import_spaces",
    "cpu_checkpoint_preparation",
    "module_scope_model_construction",
    "emulated_cuda_registration",
    "zerogpu_tensor_packing",
    "gradio_ready",
]
REQUEST = [
    "gpu_request_admission",
    "worker_restored",
    "inference",
    "cpu_media_encoding",
    "request_cleanup",
    "gpu_release",
]


def test_valid_lifecycle_allows_a_request_and_warm_reuse() -> None:
    validate_lifecycle(STARTUP)
    with_torch = [*STARTUP[:2], "import_torch", *STARTUP[2:]]
    validate_lifecycle([*with_torch, *REQUEST, "warm_worker_reuse", *REQUEST])


def test_torch_before_spaces_is_rejected() -> None:
    with pytest.raises(LifecycleError, match="import torch before spaces"):
        validate_lifecycle(["container_startup", "import_torch", "import_spaces"])


def test_skipping_startup_or_reordering_a_request_is_rejected() -> None:
    with pytest.raises(LifecycleError):
        validate_lifecycle(["import_spaces", *STARTUP[1:]])
    with pytest.raises(LifecycleError):
        validate_lifecycle([*STARTUP, "inference"])


def test_example_imports_spaces_before_torch() -> None:
    audit_import_order(EXAMPLE.read_text(encoding="utf-8"))


def test_reversed_import_text_is_rejected() -> None:
    source = "import torch\nimport spaces\n"
    with pytest.raises(LifecycleError, match="import torch before spaces"):
        audit_import_order(source)
