"""Fork-safe quantization helpers with injected CUDA and tensor objects.

Nothing in this module imports Torch or a quantization library. Tests supply
fakes. The historical motivation is narrow: one quantization release probed
CUDA while it was imported, and that probe could mark the parent process
unsafe to fork before ZeroGPU created a worker. A generic ``.to("cuda")`` on
the quantized wrapper could also drop scale and dtype metadata. Neither
behavior is claimed for every release.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, TypeVar

T = TypeVar("T")


class ForkSafetyError(RuntimeError):
    """The parent process is not in a state ZeroGPU can fork."""


def import_with_cuda_probe_suppressed(cuda: Any, import_package: Callable[[], T]) -> T:
    """Import a package while an optional CUDA-availability probe is forced off.

    The original ``is_available`` callable is restored on success and on failure,
    including ZeroGPU's emulated availability function.
    """
    original = cuda.is_available
    cuda.is_available = lambda: False
    try:
        return import_package()
    finally:
        cuda.is_available = original


def pack_quantized_module(modules: Iterable[Any], parameter_factory: Callable[..., Any]) -> list[Any]:
    """Move physical tensor leaves and keep quantized wrapper metadata.

    Shared parameters stay one object. The wrapper's own ``.to`` is never used.
    """
    relocated: dict[int, Any] = {}
    shared_parameters: dict[int, Any] = {}

    def relocate(value: Any) -> Any:
        identity = id(value)
        cached = relocated.get(identity)
        if cached is not None:
            return cached
        flatten = getattr(value, "__tensor_flatten__", None)
        unflatten = getattr(type(value), "__tensor_unflatten__", None)
        if callable(flatten) and callable(unflatten):
            names, metadata = flatten()
            leaves = {name: relocate(getattr(value, name)) for name in names}
            result = unflatten(leaves, metadata, value.size(), value.stride())
        else:
            result = value.to("cuda")
        relocated[identity] = result
        return result

    packed = list(modules)
    for module in packed:
        for name, parameter in list(module._parameters.items()):
            if parameter is None:
                continue
            key = id(parameter)
            if key not in shared_parameters:
                shared_parameters[key] = parameter_factory(relocate(parameter), requires_grad=False)
            module._parameters[name] = shared_parameters[key]
        for name, buffer in list(module._buffers.items()):
            if buffer is not None:
                module._buffers[name] = relocate(buffer)
    return packed


def probe_fork_safety(
    is_bad_fork: Callable[[], bool],
    run_in_child: Callable[[Callable[[], bool]], bool],
    cuda_initialized: Callable[[], bool],
) -> str:
    """Read a bad-fork flag from an isolated call without initializing CUDA.

    ``run_in_child`` is injected so unit tests do not create a process and do
    not touch a CUDA runtime. A real deployment would run the flag read in a
    short-lived child.
    """
    if cuda_initialized():
        raise ForkSafetyError("refusing to probe after CUDA initialization")
    state = run_in_child(is_bad_fork)
    if cuda_initialized():
        raise ForkSafetyError("fork probe initialized CUDA")
    if state:
        raise ForkSafetyError("bad fork detected")
    return "safe"
