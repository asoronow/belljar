"""What to expect of an image of a given size: a warning for the user, never a refusal.

The numbers were taken on one section at a time on an Apple M3 Max with
36 GB, the models on its GPU, whose memory is that of the machine. Those
marked as estimated were read from what the steps hold in memory and not
measured.
"""

from __future__ import annotations

import ctypes
import os
import sys
from typing import Literal, TypedDict

__all__ = ["ImageSize", "Role", "check_image_size", "machine_memory_bytes"]

Role = Literal["alignment", "detection"]
"""What an image is used for: its section is aligned by it, or its cells are detected in it."""

GB = 2**30

# Estimated: the labels, the sides, the map, the masks and the pictures of a section, which the
# align step holds on the grid of the image.
ALIGN_BYTES_PER_PIXEL = 30
# Measured: a section of 633 pixels a side was aligned in 41 seconds and one of 1200 in 93; one
# of 2500 was not done after five and a half minutes.
SLOW_ALIGNMENT_SIDE = 1500

# Estimated: the detection model and what it is run with.
DETECT_BASELINE_BYTES = 2 * GB
# Sharpening held 27 bytes for each pixel of an 8-bit image of 26 megapixels, measured. Detection
# is estimated to hold more, in the equalised copy and the tiles cut of it.
DETECTION_BYTES_PER_PIXEL = 40
# Measured on that one image: 56 seconds to sharpen it.
SHARPEN_SECONDS_PER_PIXEL = 2.1e-6

# The share of the memory of the machine a step may need before its image is called large.
COMFORTABLE_SHARE = 0.75
SLOW_SECONDS = 600


class ImageSize(TypedDict):
    """What to expect of an image of a given size.

    Attributes:
        level: ``"ok"``, or ``"large"`` for an image the steps are slow on or
            short of memory for.
        reason: What to expect of a large image; None for one that is ok.
    """

    level: Literal["ok", "large"]
    reason: str | None


def machine_memory_bytes() -> int | None:
    """Return the memory of this machine; None where it cannot be told."""
    try:
        if sys.platform == "win32":
            kilobytes = ctypes.c_ulonglong(0)
            if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kilobytes)):
                return kilobytes.value * 1024
            return None
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None


def check_image_size(
    width: int,
    height: int,
    channels: int,
    planes: int,
    bit_depth: int | None,
    role: Role,
    memory_bytes: int | None = None,
) -> ImageSize:
    """Tell whether the steps handle an image easily on this machine.

    Args:
        width: Width in pixels.
        height: Height in pixels.
        channels: Channels of the image.
        planes: Planes of each channel.
        bit_depth: Bits per sample; 8 is taken when the format does not tell.
        role: Whether the section is aligned by the image or its cells are
            detected in it.
        memory_bytes: The memory of the machine; read from it when omitted.

    Returns:
        ``"large"`` with a reason when a step is expected to need more than
        ``COMFORTABLE_SHARE`` of the memory of the machine, an alignment
        image is longer than ``SLOW_ALIGNMENT_SIDE``, or sharpening is
        expected to take longer than ``SLOW_SECONDS`` for the section. An
        image is never refused.
    """
    if memory_bytes is None:
        memory_bytes = machine_memory_bytes()
    pixels = width * height
    # Every step reads the file whole, a stack with all its planes.
    stored = pixels * channels * planes * -(-(bit_depth or 8) // 8)
    seconds = 0.0
    if role == "alignment":
        needed = stored + pixels * ALIGN_BYTES_PER_PIXEL
    else:
        needed = DETECT_BASELINE_BYTES + stored + pixels * DETECTION_BYTES_PER_PIXEL
        seconds = pixels * SHARPEN_SECONDS_PER_PIXEL

    expect: list[str] = []
    if memory_bytes is not None and needed > COMFORTABLE_SHARE * memory_bytes:
        expect.append(
            f"Needs about {round(needed / GB)} GB of memory, and this machine has "
            f"{round(memory_bytes / GB)} GB."
        )
    if role == "alignment" and max(width, height) > SLOW_ALIGNMENT_SIDE:
        expect.append("Alignment takes several minutes per section at this size.")
    if seconds > SLOW_SECONDS:
        expect.append(f"Takes about {round(seconds / 60)} minutes to sharpen.")
    if not expect:
        return {"level": "ok", "reason": None}
    return {"level": "large", "reason": " ".join(expect)}
