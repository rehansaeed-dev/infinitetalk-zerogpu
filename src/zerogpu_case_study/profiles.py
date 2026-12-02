"""Historical deployment experiments.

These records describe how three stacks were configured. They are not
interchangeable quality claims, and they do not select hardware by themselves.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HistoricalNote:
    """An owner observation. Not a result reproduced by public CI."""

    note_id: str
    statement: str
    kind: str = "historical-owner-observation"


HISTORICAL_EVIDENCE: tuple[HistoricalNote, ...] = (
    HistoricalNote(
        "smaller-allocation-720p-vae",
        "A smaller allocation completed 720p sampling but failed during VAE decoding.",
    ),
    HistoricalNote(
        "quantized-packed-footprint",
        "The quantized stack's recorded packed footprint was approximately 29.1 GB.",
    ),
    HistoricalNote(
        "bf16-packed-footprint",
        "A dense BF16 startup log recorded approximately 52.4 GB of packed tensors.",
    ),
    HistoricalNote(
        "bf16-base-720p-20-step",
        "A one-second 720p dense BF16 base run recorded approximately 96.0 seconds at 20 steps.",
    ),
    HistoricalNote(
        "bf16-base-720p-40-step",
        "A one-second 720p dense BF16 base run recorded approximately 169.3 seconds at 40 steps.",
    ),
)


@dataclass(frozen=True)
class DeploymentProfile:
    profile_id: str
    dit_precision: str
    text_encoder_precision: str
    speed_adapter: str | None
    sampling_steps: int
    sampling_name: str
    route_480p: str
    route_720p: str
    deployment_size: str
    role: str


PROFILES: tuple[DeploymentProfile, ...] = (
    DeploymentProfile(
        profile_id="int8-lightning",
        dit_precision="int8",
        text_encoder_precision="fp8",
        speed_adapter="bf16-low-rank-residual",
        sampling_steps=4,
        sampling_name="four-step",
        route_480p="large",
        route_720p="xlarge",
        deployment_size="resolution-routed",
        role="Quantized experiment. 720p was routed to the larger allocation after a VAE decode failure.",
    ),
    DeploymentProfile(
        profile_id="bf16-lightning",
        dit_precision="bf16",
        text_encoder_precision="bf16",
        speed_adapter="bf16-low-rank-residual",
        sampling_steps=4,
        sampling_name="four-step",
        route_480p="xlarge",
        route_720p="xlarge",
        deployment_size="xlarge",
        role="Dense BF16 weights with a four-step speed adapter. Experimental, not a quality baseline.",
    ),
    DeploymentProfile(
        profile_id="bf16-base",
        dit_precision="bf16",
        text_encoder_precision="bf16",
        speed_adapter=None,
        sampling_steps=40,
        sampling_name="native-40-step",
        route_480p="xlarge",
        route_720p="xlarge",
        deployment_size="xlarge",
        role="Dense BF16 quality baseline without a speed adapter.",
    ),
)


def get_profile(profile_id: str) -> DeploymentProfile:
    for profile in PROFILES:
        if profile.profile_id == profile_id:
            return profile
    raise KeyError(f"unknown deployment profile: {profile_id}")


def route_for(profile_id: str, resolution: str) -> str:
    profile = get_profile(profile_id)
    if resolution == "480p":
        return profile.route_480p
    if resolution == "720p":
        return profile.route_720p
    raise ValueError("resolution must be 480p or 720p")
