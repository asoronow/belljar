"""What to tell of an atlas or a model that a run found not ready.

The sentences name no command, so that they fit a window as well as a
terminal.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from belljar.config import ADULT, AGE_RANGE_ATLASES
from belljar.io.verified_files import (
    AtlasUnavailableError,
    FileMismatchError,
    FileUnavailableError,
)
from belljar.pipeline.progress import FAILED, StepError

__all__ = ["NotReady", "cannot_run", "not_ready"]

logger = logging.getLogger(__name__)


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
    if not isinstance(error, AtlasUnavailableError):
        return None
    atlas_name = error.atlas_name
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


def cannot_run(
    error: BaseException, sentence: str | None = None, reason: str = FAILED
) -> StepError:
    """Return the error of a step that what ``error`` tells of keeps from running.

    The words of ``error``, which may name a path or a command, go to the
    log.

    Args:
        error: What stood in the way.
        sentence: What to tell of it when it is no atlas or model that is
            not ready; the words of ``error`` when None.
        reason: The reason code in that case.
    """
    logger.error("%s", error)
    described = not_ready(error)
    if described is not None:
        return StepError(described.message, str(described.data["reason"]))
    return StepError(sentence or str(error), reason)
