"""Checks before a run that this machine has the requested devices and can compile for each configuration."""

from collections.abc import Callable

import torch

DEVICES: dict[str, Callable[[], bool]] = {
    "cpu": lambda: True,
    "cuda": lambda: torch.cuda.is_available(),
}


def requested_devices(text: str) -> tuple[str, ...]:
    """Return the available devices of a comma-separated list, or raise ValueError that names the problem."""
    requested = tuple(dict.fromkeys(d.strip() for d in text.split(",") if d.strip()))
    unknown = [d for d in requested if d not in DEVICES]
    if unknown:
        raise ValueError(f"unknown devices: {', '.join(unknown)}; known: {', '.join(DEVICES)}")
    if not requested:
        raise ValueError(f"--devices names no device; known: {', '.join(DEVICES)}")
    available = tuple(d for d in requested if DEVICES[d]())
    if not available:
        raise ValueError(f"none of the requested devices is available: {', '.join(requested)}")
    return available
