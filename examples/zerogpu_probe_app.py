"""ZeroGPU lifecycle probe.

This module is a lifecycle demonstration, not an InfiniteTalk application.
It does not download weights and it does not run avatar inference.
Public tests read this file as text; they do not import it.
"""

import spaces
import torch
from torch import nn

from zerogpu_case_study.reservations import probe_duration


class Probe(nn.Module):
    """A one-parameter module used only to exercise module-scope registration."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))


# Constructed while the parent process is still on CPU. ZeroGPU emulates CUDA
# here and packs the parameter before a real GPU is allocated.
PROBE = Probe().to("cuda")


@spaces.GPU(duration=probe_duration, size="large")
def probe_large(
    width: int,
    height: int,
    frames: int,
    steps: int,
    evaluations: int,
    windows: int,
) -> int:
    return int(PROBE.scale.detach().cpu().numel())


@spaces.GPU(duration=probe_duration, size="xlarge")
def probe_xlarge(
    width: int,
    height: int,
    frames: int,
    steps: int,
    evaluations: int,
    windows: int,
) -> int:
    # A separate function is required. The platform caches a decorator by callable.
    return int(PROBE.scale.detach().cpu().numel())


def build_demo():
    """Optional interface. Gradio is imported here so CI never needs it."""
    import gradio as gr

    def run(width, height, frames, steps, evaluations, windows, allocation):
        if allocation == "xlarge":
            return probe_xlarge(width, height, frames, steps, evaluations, windows)
        return probe_large(width, height, frames, steps, evaluations, windows)

    return gr.Interface(
        fn=run,
        inputs=["number", "number", "number", "number", "number", "number", "text"],
        outputs="number",
        title="ZeroGPU lifecycle probe",
        description="Synthetic module only. This does not generate an avatar.",
    )


if __name__ == "__main__":
    build_demo().launch()
