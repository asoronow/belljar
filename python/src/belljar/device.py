"""The device the models run on when none is named."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal, TypeVar

if TYPE_CHECKING:
    from torch import nn

__all__ = ["Device", "preferred_device", "to_preferred_device"]

logger = logging.getLogger(__name__)

Device = Literal["mps", "cuda", "cpu"]
"""The devices a model can run on, by the names torch gives them."""

_Module = TypeVar("_Module", bound="nn.Module")


def preferred_device() -> Device:
    """Return the Apple GPU when torch can use it, then CUDA, then the CPU."""
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def to_preferred_device(model: _Module, name: str) -> tuple[_Module, Device]:
    """Move a model to the preferred device, or to the CPU when that device refuses it.

    Args:
        model: The model.
        name: What the model is called in the warning of a refusal.

    Returns:
        The model and the device it is on.
    """
    preferred = preferred_device()
    try:
        return model.to(preferred), preferred
    # An accelerator rejects a model in backend-specific ways (an operator or a dtype it
    # lacks, no memory left on it), none of which keeps the model from running on the CPU.
    except Exception as error:
        logger.warning(
            "%s could not be moved to %s (%s: %s); running it on the CPU",
            name,
            preferred,
            type(error).__name__,
            error,
        )
        return model.to("cpu"), "cpu"
