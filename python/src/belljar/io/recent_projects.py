"""The projects the app has opened or made, newest first.

The list is one small JSON file in the Belljar home. It is a list of folders
and of the names they had when they were last opened, not an index of what
the projects hold: nothing here reads a project or looks inside its folder,
beyond asking whether its ``project.json`` is still there.

A project is one entry however its folder is spelled: the folder is kept as
its real path, with links followed, and two spellings that name the same
folder on disk are the same project.

The list is never lost to a problem in reading it. A file that is not there
is an empty list. A file that cannot be read is left alone and nothing is
written over it. A file that is not JSON, or holds no list, is moved aside
under the name ``recent_projects.json.bad`` before a new list is written. An
entry that cannot be made sense of is passed over, and the others kept.
Fields this version does not know, in the file or in an entry, are kept as
they are, so a list written by a newer version is read and written back
whole.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from belljar.io.atomic import written_whole
from belljar.io.project import PROJECT_FILE

if TYPE_CHECKING:
    from pathlib import Path

__all__ = [
    "BAD_SUFFIX",
    "RECENT_FILE",
    "RECENT_LIMIT",
    "RecentProjectsError",
    "forget",
    "listed",
    "record",
]

logger = logging.getLogger(__name__)

RECENT_FILE = "recent_projects.json"
BAD_SUFFIX = ".bad"
RECENT_LIMIT = 50
"""The number of projects kept; the one opened longest ago is let go first."""

SCHEMA_VERSION = 1

# Held from the reading of the list to its writing, so that a project recorded by the
# worker thread and one recorded by the thread that reads the requests are both kept.
_LOCK = threading.Lock()


class RecentProjectsError(OSError):
    """The list cannot be read or written; the message is fit to show a user."""


class _Corrupt(Exception):
    """The file was read and is not a list of projects."""


def record(home_dir: Path, folder: Path, name: str) -> None:
    """Put a project at the head of the list, in place of what the list had for its folder.

    Args:
        home_dir: The Belljar home; made if it is not there.
        folder: The folder of the project, as an absolute path.
        name: The name of the project as it stands.

    Raises:
        RecentProjectsError: If the list cannot be read or written. A list
            that cannot be read is not written over.
    """
    real = os.path.realpath(folder)
    with _LOCK:
        content = _read(home_dir, set_aside=True)
        entries = [entry for entry in _entries(content) if not _same(entry["folder"], real)]
        entries.insert(0, {"folder": real, "name": name, "last_opened": _now()})
        _write(home_dir, content, entries[:RECENT_LIMIT])


def forget(home_dir: Path, folder: Path) -> bool:
    """Take a folder off the list; tell whether it was on it.

    Raises:
        RecentProjectsError: If the list cannot be read or written.
    """
    real = os.path.realpath(folder)
    with _LOCK:
        content = _read(home_dir, set_aside=True)
        entries = _entries(content)
        kept = [entry for entry in entries if not _same(entry["folder"], real)]
        if len(kept) == len(entries):
            return False
        _write(home_dir, content, kept)
        return True


def listed(home_dir: Path) -> list[dict[str, Any]]:
    """The list, newest first, each project marked ``missing`` when its file is gone.

    A project whose folder was moved, deleted or is on a volume that is not
    mounted stays on the list, so that the user sees what became of it and
    takes it off or brings it back. A file that is not a list is left where
    it is and counts as empty.

    Raises:
        RecentProjectsError: If the list is there and cannot be read.
    """
    with _LOCK:
        entries = _entries(_read(home_dir, set_aside=False))
    return [
        {
            "folder": entry["folder"],
            "name": entry["name"],
            "last_opened": entry["last_opened"],
            "missing": not _holds_a_project(entry["folder"]),
        }
        for entry in entries
    ]


def _holds_a_project(folder: str) -> bool:
    return os.path.isfile(os.path.join(folder, PROJECT_FILE))


def _same(recorded: str, real: str) -> bool:
    if os.path.normcase(recorded) == os.path.normcase(real):
        return True
    # On a disk that takes no notice of case, two spellings name one folder.
    try:
        return os.path.samefile(recorded, real)
    except OSError:
        return False


def _read(home_dir: Path, *, set_aside: bool) -> dict[str, Any]:
    """The content of the file, or an empty one when there is no list to keep.

    Args:
        home_dir: The Belljar home.
        set_aside: Whether a file that is not a list is moved out of the way,
            as it is before a new list takes its place.

    Raises:
        RecentProjectsError: If the file is there and cannot be read, or is
            not a list and cannot be moved aside.
    """
    path = home_dir / RECENT_FILE
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return {}
    except OSError as error:
        logger.warning("The list of recent projects cannot be read (%s)", error)
        raise RecentProjectsError("The list of recent projects cannot be read") from error
    try:
        return _parsed(raw)
    except _Corrupt as error:
        if not set_aside:
            logger.warning("The list of recent projects is not one (%s)", error)
            return {}
        bad = path.with_name(path.name + BAD_SUFFIX)
        logger.warning("The list of recent projects is not one and is moved to %s (%s)", bad, error)
        try:
            os.replace(path, bad)
        except OSError as moving:
            raise RecentProjectsError("The list of recent projects cannot be read") from moving
        return {}


def _parsed(raw: bytes) -> dict[str, Any]:
    try:
        content = json.loads(raw)
    except (ValueError, RecursionError) as error:
        raise _Corrupt(str(error)) from error
    if not isinstance(content, dict) or not isinstance(content.get("projects"), list):
        raise _Corrupt("no list of projects")
    return content


def _entries(content: dict[str, Any]) -> list[dict[str, Any]]:
    """The entries that name a folder, a name and a time, each with whatever else it holds."""
    entries: list[dict[str, Any]] = []
    for entry in content.get("projects", []):
        if isinstance(entry, dict) and all(
            isinstance(entry.get(field), str) for field in ("folder", "name", "last_opened")
        ):
            entries.append(entry)
        else:
            logger.warning("An entry of the recent projects is passed over: %s", repr(entry))
    return entries


def _write(home_dir: Path, content: dict[str, Any], entries: list[dict[str, Any]]) -> None:
    written = {"schema_version": SCHEMA_VERSION, **content, "projects": entries}
    try:
        home_dir.mkdir(parents=True, exist_ok=True)
        with written_whole(home_dir / RECENT_FILE) as part:
            part.write_text(json.dumps(written, indent=2) + "\n", encoding="utf-8")
    except OSError as error:
        logger.warning("The list of recent projects cannot be written (%s)", error)
        raise RecentProjectsError("The list of recent projects cannot be written") from error


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

