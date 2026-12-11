"""Files that are in their place whole or not at all.

A file is written beside its place, under its name followed by ``.part``, and
moved into place once it is complete. A run that is stopped or killed while
it writes leaves at most the part file, which nothing reads. The part file of
a name is always the same, so the next write goes over what an earlier one
left; two writers of one file take turns by a lock of their own.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

__all__ = [
    "PART_SUFFIX",
    "part_path",
    "write_json",
    "write_whole",
    "written_whole",
]

PART_SUFFIX = ".part"
"""What follows the name of a file while it is being written."""

_REPLACE_PAUSES = (0.005, 0.01, 0.02, 0.04)
"""Seconds waited after each refusal to move a file into place, before the last try."""


def part_path(path: Path) -> Path:
    """Return where a file is written before it is moved into its place."""
    return path.with_name(path.name + PART_SUFFIX)


@contextlib.contextmanager
def written_whole(path: Path) -> Iterator[Path]:
    """Give the part file of ``path`` to write, and move it into place when the block ends.

    When the block raises, the part file is removed and ``path`` is left as
    it was. A writer that chooses its format by the extension of the name it
    is given does not see the extension of ``path``; such a file is encoded
    in memory and written with `write_whole`.

    Args:
        path: Where the file goes; its directory exists.

    Yields:
        The part file, which the block creates.

    Raises:
        OSError: If the block left no part file, or it cannot be moved.
    """
    part = part_path(path)
    complete = False
    try:
        yield part
        _replace(part, path)
        complete = True
    finally:
        if not complete:
            with contextlib.suppress(OSError):
                part.unlink()


def write_whole(path: Path, content: bytes, *, durable: bool = False) -> None:
    """Put a file in its place whole, or leave its place as it was.

    Args:
        path: Where the file goes; its directory exists.
        content: What it holds.
        durable: Whether the content is flushed to the disk before the file
            takes its place, so that a power cut leaves the file as it was
            or as it is written, and never empty.
    """
    with written_whole(path) as part, open(part, "wb") as file:
        file.write(content)
        if durable:
            file.flush()
            os.fsync(file.fileno())


def write_json(
    path: Path,
    content: Any,
    *,
    indent: int = 2,
    default: Callable[[Any], Any] | None = None,
    allow_nan: bool = False,
) -> None:
    """Put a JSON file in its place whole: UTF-8, indented, ending in a line break.

    Args:
        path: Where the file goes; its directory exists.
        content: What it holds.
        indent: Spaces of indentation.
        default: Converts a value JSON has no form for.
        allow_nan: Whether a number that is not finite is written, as
            ``NaN`` or ``Infinity``, and not refused.

    Raises:
        ValueError: If a number is not finite and ``allow_nan`` is off.
    """
    text = json.dumps(content, indent=indent, default=default, allow_nan=allow_nan)
    write_whole(path, (text + "\n").encode())


def _replace(part: Path, path: Path) -> None:
    # Windows refuses to replace a file that a reader, a virus scanner or an indexer has open,
    # and lets go of it within moments.
    for pause in (*_REPLACE_PAUSES, None):
        try:
            os.replace(part, path)
            return
        except PermissionError:
            if pause is None:
                raise
            time.sleep(pause)
