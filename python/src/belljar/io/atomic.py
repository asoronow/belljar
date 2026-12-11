"""Output files that are in their place whole or not at all.

A file is written beside its place, under its name followed by ``.part``, and
moved into place once it is complete. A run that is stopped or killed while
it writes leaves at most the part file, which no step reads: none of them
takes a name ending in ``.part`` for an image, a detection or an annotation.
The part file of a name is always the same, so the next run writes over what
an earlier one left.

A file that holds state, and has to outlast a power cut, is written by
:func:`write_durably` instead: under a name of its own, flushed to the disk
before and after it is moved into place.
"""

from __future__ import annotations

import contextlib
import os
import time
import uuid
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

__all__ = [
    "PART_SUFFIX",
    "FileToken",
    "file_token",
    "part_path",
    "sync_folder",
    "write_durably",
    "write_whole",
    "written_whole",
]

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
    part = part_path(path)
    try:
        with open(part, "wb") as file:
            file.write(content)
            if durable:
                file.flush()
                os.fsync(file.fileno())
        _replace(part, path)
    except BaseException:
        with contextlib.suppress(OSError):
            part.unlink()
        raise


FileToken = tuple[int, int, int]
"""What tells one written file from the next in its place: its inode, its time and its size."""


def file_token(status: os.stat_result) -> FileToken:
    """The token of a file, from what the filesystem says of it."""
    return status.st_ino, status.st_mtime_ns, status.st_size


_REPLACE_PAUSES = (0.005, 0.01, 0.02, 0.04)
"""Seconds waited after each refusal to move a file into place, before the last try."""


def write_durably(
    path: Path,
    content: bytes,
    *,
    new: bool = False,
    before_placing: Callable[[], None] | None = None,
) -> FileToken:
    """Put a file in its place whole and on the disk, or leave its place as it was.

    The content goes to a file of its own beside ``path``, under a name no
    other write has, so that two writes never share a file.

    Args:
        path: The place of the file.
        content: What it holds.
        new: Whether the place has to be free. The file then takes its place
            only if nothing is there, which the filesystem decides in one
            step.
        before_placing: Called once the content is on the disk and before it takes its
            place. When it raises, the place is left as it was.

    Returns:
        What tells the file from the next one written to its place.

    Raises:
        FileExistsError: If the place has to be free and is not.
    """
    temp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with open(temp, "xb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
            # The move keeps the inode, the time and the size, so they are read here, where
            # the file is open anyway.
            token = file_token(os.fstat(file.fileno()))
        if before_placing is not None:
            before_placing()
        if new:
            token = _place_new(temp, path, content) or token
            temp.unlink()
        else:
            _replace(temp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            temp.unlink()
        raise
    sync_folder(path.parent)
    return token


def sync_folder(folder: Path) -> None:
    """Flush the names in a folder to the disk, so that a file moved into place stays there.

    Without it a power cut can bring back the name as it was before the
    move. Windows gives no handle of a folder to flush and is passed over, as
    is a filesystem that refuses: the file is in its place either way.
    """
    if os.name == "nt":
        return
    try:
        descriptor = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _place_new(temp: Path, path: Path, content: bytes) -> FileToken | None:
    """Give a written file the name ``path`` if nothing has it.

    Returns:
        None when the file itself took the name, as a second name of it. On
        a filesystem that gives a file one name only, the content is written
        again under ``path``, and what tells that file is returned.

    Raises:
        FileExistsError: If something has the name.
    """
    try:
        os.link(temp, path)
        return None
    except FileExistsError:
        raise
    except OSError:
        pass
    with open(path, "xb") as file:
        try:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
            return file_token(os.fstat(file.fileno()))
        except BaseException:
            with contextlib.suppress(OSError):
                path.unlink()
            raise


def _replace(temp: Path, path: Path) -> None:
    # Windows refuses to replace a file that a reader, a virus scanner or an indexer has open,
    # and lets go of it within moments.
    for pause in (*_REPLACE_PAUSES, None):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if pause is None:
                raise
            time.sleep(pause)
