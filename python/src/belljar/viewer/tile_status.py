"""Whether the display tiles of a section are those of its image as it stands.

The tiles are described in `belljar.viewer.tiles`, which builds them.
What is here reads their ``meta.json`` and looks files up, and imports none
of the libraries that read images, so that the state of the tiles of a whole
project can be told at once.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from belljar.io.project import Project, Section

__all__ = [
    "META_FILE",
    "TILE_SIZE",
    "VERSION",
    "SourceKind",
    "TileSource",
    "TilesState",
    "best_image",
    "detection_image",
    "is_current",
    "recorded_path",
    "tiles_status",
]

VERSION = 1
"""The version of the tile layout that ``meta.json`` records."""
TILE_SIZE = 512
"""Width and height of a tile, in pixels."""
META_FILE = "meta.json"
"""Name of the file, in the folder of the tiles of a section, that says what they are made of."""

SourceKind = Literal["max", "source"]
"""Which image of a section it is: its max projection, or the image as read."""

TilesState = Literal["none", "current", "stale", "unreadable"]
"""How the tiles of a section stand: there are none, they are of its image as it stands, they
are of another image or of the image as it was, or what they say of themselves cannot be read."""


@dataclass(frozen=True)
class TileSource:
    """The image the tiles of a section are made of.

    Attributes:
        kind: Which image of the section it is.
        path: Its file.
    """

    kind: SourceKind
    path: Path


def best_image(project: Project, section: Section) -> TileSource:
    """Find the image a section is aligned by and shown as: its max projection, else as read.

    Each is looked for by its path.

    Raises:
        FileNotFoundError: If neither is there.
    """
    candidates = (
        TileSource("max", project.output_path("max_projection", section.stem)),
        TileSource("source", Path(section.source)),
    )
    for candidate in candidates:
        if candidate.path.is_file():
            return candidate
    raise FileNotFoundError(f"no image of the section {section.stem} is there: {section.source}")


def detection_image(project: Project, section: Section) -> TileSource | None:
    """Find the image the cells of a section are detected in, when not the alignment image.

    Its max projection, else the image as it was read; None for a section
    that has no detection image.

    Raises:
        FileNotFoundError: If the section has one and neither is there.
    """
    if section.detection is None:
        return None
    flat = project.detection_max(section.stem)
    if flat is not None:
        return TileSource("max", flat)
    source = Path(section.detection.source)
    if source.is_file():
        return TileSource("source", source)
    raise FileNotFoundError(
        f"the detection image of the section {section.stem} is not there: "
        f"{section.detection.source}"
    )


def is_current(folder: Path, source: TileSource) -> bool:
    """Tell whether the tiles in ``folder`` were made of ``source`` as its file stands now.

    They were when ``meta.json`` says so and the first tile of every channel
    is there, each looked up by its path.
    """
    meta = _read_meta(folder)
    return isinstance(meta, dict) and _made_of(meta, folder, source)


def tiles_status(
    project: Project, stems: Sequence[str] | None
) -> dict[str, tuple[TilesState, TilesState | None]]:
    """Tell how the tiles of the sections of a project stand, as a build would judge them.

    Tiles that are current are those `belljar.viewer.tiles.build_tiles`
    would leave as they are. Only ``meta.json`` is read; images and tiles
    are looked up by their paths and none is opened.

    Args:
        project: The project.
        stems: The sections to tell of, or None for all of them, in the
            order of the project.

    Returns:
        For each section, in the order asked for, the state of the tiles of
        its alignment image and of its detection image, None for a section
        without a detection image. Tiles whose image is not there are stale.

    Raises:
        ProjectError: If the project has no section of a stem given.
    """
    status: dict[str, tuple[TilesState, TilesState | None]] = {}
    for section in project.sections_named(stems):
        stem = section.stem
        status[stem] = (
            _state(project.tiles_folder(stem), lambda s=section: best_image(project, s)),
            None
            if section.detection is None
            else _state(
                project.detection_tiles_folder(stem),
                lambda s=section: detection_image(project, s),
            ),
        )
    return status


def _state(folder: Path, find_source: Callable[[], TileSource | None]) -> TilesState:
    meta = _read_meta(folder)
    if not isinstance(meta, dict):
        return meta
    try:
        source = find_source()
    except FileNotFoundError:
        return "stale"
    return "current" if source is not None and _made_of(meta, folder, source) else "stale"


def recorded_path(path: Path, folder: Path) -> str:
    """Return the name the ``meta.json`` of the tiles in ``folder`` gives the source at ``path``.

    A path inside the project folder is written from that folder, with
    forward slashes, so that the tiles of a project that is moved stay those
    of its images; any other is written whole.
    """
    project_folder = folder.parent.parent
    try:
        return path.relative_to(project_folder).as_posix()
    except ValueError:
        return str(path)


def _read_meta(folder: Path) -> dict[str, Any] | Literal["none", "unreadable"]:
    """What the ``meta.json`` of the tiles in ``folder`` holds, when it holds what a meta does."""
    try:
        text = (folder / META_FILE).read_text(encoding="utf-8")
    except (FileNotFoundError, NotADirectoryError):
        return "none"
    except (OSError, ValueError):
        return "unreadable"
    try:
        meta = json.loads(text)
        made_of = meta["source"]
        stated = (
            meta["version"],
            meta["tile_size"],
            made_of["kind"],
            made_of["path"],
            made_of["size_bytes"],
            made_of["mtime_ns"],
        )
        channels = meta["channels"]
    except (ValueError, KeyError, TypeError, RecursionError):
        return "unreadable"
    if None in stated or type(channels) is not int or channels < 1:
        return "unreadable"
    return meta


def _made_of(meta: dict[str, Any], folder: Path, source: TileSource) -> bool:
    """Whether a meta that was read is of ``source`` as it stands, with its first tiles there."""
    made_of = meta["source"]
    try:
        stat = source.path.stat()
        return (
            meta["version"] == VERSION
            and meta["tile_size"] == TILE_SIZE
            and made_of["kind"] == source.kind
            and made_of["path"] == recorded_path(source.path, folder)
            and made_of["size_bytes"] == stat.st_size
            and made_of["mtime_ns"] == stat.st_mtime_ns
            and all(
                (folder / str(channel) / "0" / "0_0.png").is_file()
                for channel in range(meta["channels"])
            )
        )
    except OSError:
        return False
