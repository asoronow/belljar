"""The device the registration models run on when none is named."""

from __future__ import annotations

from typing import Literal

__all__ = ["Device", "preferred_device"]

Device = Literal["mps", "cuda", "cpu"]


def preferred_device() -> Device:
    """The Apple GPU when torch can use it, then CUDA, then the CPU.

    Importing torch is the caller's cost to plan for: this imports it and
    nothing else.
    """
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
