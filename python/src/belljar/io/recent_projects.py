"""The projects the app has opened or made, newest first.

The list is one small JSON file in the Belljar home. It is a list of folders
and of the names they had when they were last opened, not an index of what
the projects hold: nothing here reads a project or looks inside its folder,
beyond asking whether its ``project.json`` is still there.

A list that cannot be read counts as empty and is written anew by the next
project that is recorded, so a damaged file costs the list and nothing else.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, ValidationError

from belljar.io.atomic import written_whole
from belljar.io.project import PROJECT_FILE

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["RECENT_FILE", "RECENT_LIMIT", "forget", "listed", "record"]

logger = logging.getLogger(__name__)

RECENT_FILE = "recent_projects.json"
RECENT_LIMIT = 50
"""The number of projects kept; the one opened longest ago is let go first."""

# Held from the reading of the list to its writing, so that a project recorded by the
# worker thread and one recorded by the thread that reads the requests are both kept.
_LOCK = threading.Lock()


class _Entry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str
    name: str
    last_opened: str


class _RecentFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    projects: list[_Entry] = []


def record(home_dir: Path, folder: Path, name: str) -> None:
    """Put a project at the head of the list, in place of what the list had for its folder.

    Args:
        home_dir: The Belljar home; made if it is not there.
        folder: The folder of the project, as an absolute path.
        name: The name of the project as it stands.

    Raises:
        OSError: If the list cannot be written.
    """
    with _LOCK:
        entries = [entry for entry in _read(home_dir) if not _same(entry.folder, folder)]
        entries.insert(0, _Entry(folder=str(folder), name=name, last_opened=_now()))
        _write(home_dir, entries[:RECENT_LIMIT])


def forget(home_dir: Path, folder: Path) -> bool:
    """Take a folder off the list; tell whether it was on it.

    Raises:
        OSError: If the list cannot be written.
    """
    with _LOCK:
        entries = _read(home_dir)
        kept = [entry for entry in entries if not _same(entry.folder, folder)]
        if len(kept) == len(entries):
            return False
        _write(home_dir, kept)
        return True


def listed(home_dir: Path) -> list[dict[str, Any]]:
    """The list, newest first, each project marked ``missing`` when its file is gone.

    A project whose folder was moved, deleted or is on a volume that is not
    mounted stays on the list, so that the user sees what became of it and
    takes it off or brings it back.
    """
    with _LOCK:
        entries = _read(home_dir)
    return [
        {**entry.model_dump(), "missing": not _holds_a_project(entry.folder)} for entry in entries
    ]


def _holds_a_project(folder: str) -> bool:
    return os.path.isfile(os.path.join(folder, PROJECT_FILE))


def _same(recorded: str, folder: Path) -> bool:
    return os.path.normcase(os.path.normpath(recorded)) == os.path.normcase(
        os.path.normpath(folder)
    )


def _read(home_dir: Path) -> list[_Entry]:
    path = home_dir / RECENT_FILE
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return []
    except OSError as error:
        logger.warning("The list of recent projects cannot be read (%s)", error)
        return []
    try:
        return _RecentFile.model_validate(json.loads(content)).projects
    except (ValueError, ValidationError, RecursionError) as error:
        logger.warning("The list of recent projects is not one and is started anew (%s)", error)
        return []


def _write(home_dir: Path, entries: list[_Entry]) -> None:
    home_dir.mkdir(parents=True, exist_ok=True)
    content = _RecentFile(projects=entries).model_dump_json(indent=2)
    with written_whole(home_dir / RECENT_FILE) as part:
        part.write_text(content + "\n", encoding="utf-8")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
