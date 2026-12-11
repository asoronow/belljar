"""How a running step tells how far it is, and how it learns that it was asked to stop.

A step is handed one `Progress` for the length of a run. It reports
through it, and asks it at every point where stopping leaves nothing half
done whether to go on. This module imports none of the libraries the steps
compute with, so that a caller can hold a progress without loading them.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from belljar.io.verified_files import RegisteredFile

__all__ = [
    "FAILED",
    "FLAGGED",
    "INPUT_MISSING",
    "NOT_A_STACK",
    "NOT_PROJECTED",
    "NO_DETECTION_IMAGE",
    "NoProgress",
    "Progress",
    "StepCancelled",
    "StepError",
    "decode_progress",
    "download_progress",
    "may_stop",
    "stage",
    "stages_told_to",
]

_stage_listener: ContextVar[Callable[[str | None], None] | None] = ContextVar(
    "stage", default=None
)


def stage(name: str) -> None:
    """Tell which stage the work of one section has come to, in a few fixed words.

    Whoever runs the work listens through `stages_told_to`; where
    nobody does, nothing is told. A run that was cancelled stops here: the
    work of the section has written nothing yet.

    Raises:
        StepCancelled: If the run was cancelled.
    """
    listener = _stage_listener.get()
    if listener is not None:
        listener(name)


def may_stop() -> None:
    """Let a cancelled run stop inside the work of a section, where no stage begins.

    Raises:
        StepCancelled: If the run was cancelled.
    """
    listener = _stage_listener.get()
    if listener is not None:
        listener(None)


@contextlib.contextmanager
def stages_told_to(listener: Callable[[str | None], None]) -> Iterator[None]:
    """Hand the stages told inside the block to a listener; None is a point that begins none."""
    token = _stage_listener.set(listener)
    try:
        yield
    finally:
        _stage_listener.reset(token)


class StepCancelled(BaseException):
    """A run stopped because it was asked to.

    Not an ``Exception``: a step that catches ``Exception`` around one
    section, to go on with the next, must not take the end of the run for the
    failure of that section.

    Attributes:
        sections: Of a run in a project, what became of every section asked
            for, as ``StepResult.sections`` tells it.
    """

    sections: list[dict[str, Any]] | None = None


FAILED = "failed"
INPUT_MISSING = "input_missing"
FLAGGED = "flagged"
NOT_A_STACK = "not_a_stack"
NO_DETECTION_IMAGE = "no_detection_image"
NOT_PROJECTED = "not_projected"


class StepError(Exception):
    """A step cannot be run, for a section or for all of them.

    The message is the one sentence told of it, in the window and on the
    command line alike.

    Attributes:
        reason: A code for a program to act on, kept in the state of a
            section that failed for it.
        skip: Whether the section is passed over and not failed: the step
            is not for it.
    """

    def __init__(self, message: str, reason: str = FAILED, *, skip: bool = False) -> None:
        super().__init__(message)
        self.reason = reason
        self.skip = skip


class Progress(Protocol):
    """What one run of a step reports to and is cancelled through."""

    def report(
        self, current: int, total: int, message: str, *, section: str | None = None
    ) -> None:
        """Tell how far the run is.

        Args:
            current: Units of work done.
            total: Units of work in all.
            message: What is being done, for people.
            section: Name of the section about to be worked on, when the
                units are sections; ``current`` is then the number of
                sections finished.
        """
        ...

    def raise_if_cancelled(self) -> None:
        """Stop the run if it was asked to stop.

        A step calls this where stopping leaves nothing half done: before
        each section, at the stages of the work of one, and between the
        chunks of a download.

        Raises:
            StepCancelled: If the run was cancelled.
        """
        ...


class NoProgress:
    """A progress that reports to nobody and is never cancelled.

    A progress that only shows a run, and has no way to stop one, derives
    from this and reports in its own way.
    """

    def report(
        self, current: int, total: int, message: str, *, section: str | None = None
    ) -> None:
        """Take a report and tell nobody."""
        return

    def raise_if_cancelled(self) -> None:
        """Do nothing: the run is never cancelled."""
        return


def download_progress(progress: Progress) -> Callable[[RegisteredFile, int, int], None]:
    """Make the callback through which a download reports to the progress of a run.

    The callback is called before a download starts and after each of its
    chunks, with the file, the bytes received and the bytes expected. A run
    that was cancelled stops at a call that leaves bytes to come, and the
    download keeps nothing of the file it did not finish; a file whose last
    chunk has arrived is kept.
    """

    def downloading(file: RegisteredFile, received: int, expected: int) -> None:
        if received < expected:
            progress.raise_if_cancelled()
        progress.report(received, expected, f"Downloading {file.file_name}")

    return downloading


def decode_progress(progress: Progress) -> Callable[[int, int, str], None]:
    """Make the callback through which the decoding of an atlas volume reports to a run.

    The callback is called before each pass over the volume and after the
    last, with the passes done, the passes needed and a message. A run that
    was cancelled stops before a pass, and nothing of the unfinished cache is
    kept; a volume whose last pass is done is kept.
    """

    def decoding(current: int, total: int, message: str) -> None:
        if current < total:
            progress.raise_if_cancelled()
        progress.report(current, total, message)

    return decoding
