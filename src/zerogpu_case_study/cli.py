"""Small read-only commands for the case-study package."""

from __future__ import annotations

import argparse

from zerogpu_case_study.lifecycle import REQUEST_EVENTS, STARTUP_EVENTS
from zerogpu_case_study.profiles import PROFILES


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="zerogpu_case_study",
        description=(
            "Inspect deployment profiles and the ZeroGPU lifecycle model. "
            "This package does not load InfiniteTalk."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("profiles", help="List historical deployment profile ids")
    commands.add_parser("lifecycle", help="Print the valid lifecycle event order")
    args = parser.parse_args(argv)
    if args.command == "profiles":
        for profile in PROFILES:
            print(profile.profile_id)
        return 0
    print("startup:")
    for event in STARTUP_EVENTS:
        print(f"  {event}")
    print("request:")
    for event in REQUEST_EVENTS:
        print(f"  {event}")
    print("optional after release:")
    print("  warm_worker_reuse")
    return 0
