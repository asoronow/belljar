"""What to tell of an atlas or a model that a run found not ready.

The sentences name no command, so that they fit a window as well as a
terminal; the command line keeps the wording of the error itself.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

from belljar.config import ADULT, AGE_RANGE_ATLASES
from belljar.io.verified_files import FileMismatchError, FileUnavailableError

__all__ = ["NotReady", "not_ready"]


@dataclass(frozen=True)
class NotReady:
    """What to tell a client of an atlas or a model that a request found not ready.

    Attributes:
        message: A sentence fit to show, which names no command.
        data: The reason, and what it concerns, for a program to act on.
    """

    message: str
    data: dict[str, Any]


def not_ready(error: BaseException) -> NotReady | None:
    """Describe an error that says an atlas or a weight file is not ready; None for any other."""
    if isinstance(error, FileUnavailableError | FileMismatchError):
        file = error.file
        missing = isinstance(error, FileUnavailableError)
        if file.kind == "atlas":
            return NotReady(
                "The atlas for adult brains is not ready on this machine."
                if missing
                else "A file of the atlas for adult brains is not the one Belljar expects.",
                {
                    "reason": "atlas_missing" if missing else "atlas_mismatch",
                    "age_range": ADULT,
                    "file": file.name,
                },
            )
        if file.kind == "weights":
            return NotReady(
                f"The model {file.title} is not ready on this machine."
                if missing
                else f"The file of the model {file.title} is not the one Belljar expects.",
                {
                    "reason": "weights_missing" if missing else "weights_mismatch",
                    "file": file.name,
                },
            )
        return None
    # The module is imported by whatever raised the error, and by nothing a light request
    # needs.
    provider = sys.modules.get("belljar.atlas.provider")
    if provider is None or not isinstance(error, provider.AtlasUnavailableError):
        return None
    atlas_name = getattr(error, "atlas_name", None)
    for age_range, atlas in AGE_RANGE_ATLASES.items():
        if atlas.atlas_name == atlas_name:
            return NotReady(
                f"The atlas for brains of {atlas.ages} is not ready on this machine.",
                {"reason": "atlas_missing", "age_range": age_range, "atlas_name": atlas_name},
            )
    return NotReady(
        f"The atlas {atlas_name} is not ready on this machine.",
        {"reason": "atlas_missing", "age_range": None, "atlas_name": atlas_name},
    )
