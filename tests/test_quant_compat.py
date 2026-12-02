"""Quantization compatibility with fake CUDA and fake tensors."""

from __future__ import annotations

import pytest

from zerogpu_case_study.quant_compat import (
    ForkSafetyError,
    import_with_cuda_probe_suppressed,
    pack_quantized_module,
    probe_fork_safety,
)


class _Cuda:
    def __init__(self) -> None:
        self.is_available = lambda: True
        self.seen_during_import = None


def test_cuda_probe_is_suppressed_and_restored_on_success() -> None:
    cuda = _Cuda()

    def import_package():
        cuda.seen_during_import = cuda.is_available()
        return "quantizer"

    assert import_with_cuda_probe_suppressed(cuda, import_package) == "quantizer"
    assert cuda.seen_during_import is False
    assert cuda.is_available() is True


def test_cuda_probe_is_restored_after_an_import_exception() -> None:
    cuda = _Cuda()

    def import_package():
        raise ImportError("missing package")

    with pytest.raises(ImportError, match="missing package"):
        import_with_cuda_probe_suppressed(cuda, import_package)
    assert cuda.is_available() is True


class _Leaf:
    def __init__(self, value: float, device: str = "cpu") -> None:
        self.value = value
        self.device = device

    def to(self, device: str) -> _Leaf:
        return _Leaf(self.value, device)


class _Quantized:
    def __init__(self, data: _Leaf, scale: _Leaf, metadata: str) -> None:
        self._data = data
        self._scale = scale
        self._qtype = metadata

    def to(self, *_args, **_kwargs):
        raise AssertionError("quantized wrapper must not be moved with Tensor.to")

    def size(self):
        return (2, 2)

    def stride(self):
        return (2, 1)

    def __tensor_flatten__(self):
        return ["_data", "_scale"], self._qtype

    @staticmethod
    def __tensor_unflatten__(leaves, metadata, _size, _stride):
        return _Quantized(leaves["_data"], leaves["_scale"], metadata)


class _Parameter:
    def __init__(self, tensor, requires_grad: bool) -> None:
        self.tensor = tensor
        self.requires_grad = requires_grad


class _Module:
    def __init__(self, weight, scale) -> None:
        self._parameters = {"weight": weight}
        self._buffers = {"scale": scale}


def test_packing_preserves_metadata_and_shared_parameter_identity() -> None:
    weight = _Quantized(_Leaf(7), _Leaf(0.25), "metadata-kept")
    first = _Module(weight, _Leaf(1))
    second = _Module(weight, None)
    pack_quantized_module([first, second], _Parameter)
    assert first._parameters["weight"] is second._parameters["weight"]
    packed = first._parameters["weight"]
    assert packed.requires_grad is False
    assert packed.tensor._qtype == "metadata-kept"
    assert packed.tensor._data.device == "cuda"
    assert packed.tensor._data.value == 7
    assert packed.tensor._scale.device == "cuda"
    assert packed.tensor._scale.value == 0.25
    assert first._buffers["scale"].device == "cuda"


def test_fork_probe_does_not_initialize_cuda() -> None:
    state = {"initialized": False, "bad_fork": False, "init_calls": 0}

    def cuda_initialized() -> bool:
        return state["initialized"]

    def is_bad_fork() -> bool:
        if state["initialized"]:
            state["init_calls"] += 1
        return state["bad_fork"]

    assert probe_fork_safety(is_bad_fork, lambda fn: fn(), cuda_initialized) == "safe"
    assert state["init_calls"] == 0


def test_fork_probe_reports_a_bad_fork_without_initializing() -> None:
    state = {"initialized": False}

    def cuda_initialized() -> bool:
        return state["initialized"]

    with pytest.raises(ForkSafetyError, match="bad fork"):
        probe_fork_safety(lambda: True, lambda fn: fn(), cuda_initialized)
    assert state["initialized"] is False
