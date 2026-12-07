"""Output files that are in their place whole or not at all.

A file is written beside its place, under its name followed by ``.part``, and
moved into place once it is complete. A run that is stopped or killed while
it writes leaves at most the part file, which no step reads: none of them
takes a name ending in ``.part`` for an image, a detection or an annotation.
The part file of a name is always the same, so the next run writes over what
an earlier one left.
"""

from __future__ import annotations

import contextlib
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

__all__ = ["PART_SUFFIX", "part_path", "written_whole"]

PART_SUFFIX = ".part"


def part_path(path: Path) -> Path:
    """Where a file is written before it is moved into its place."""
    return path.with_name(path.name + PART_SUFFIX)


@contextlib.contextmanager
def written_whole(path: Path) -> Iterator[Path]:
    """Give the part file of ``path`` to write, and move it into place when the block ends.

    When the block raises, the part file is removed and ``path`` is left as
    it was. A writer that chooses its format by the extension of the name it
    is given does not see the extension of ``path``; such a file is encoded
    in memory and its bytes written to the part file.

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
        os.replace(part, path)
        complete = True
    finally:
        if not complete:
            with contextlib.suppress(OSError):
                part.unlink()
