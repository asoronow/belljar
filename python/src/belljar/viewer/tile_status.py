"""Whether the display tiles of a section are those of its image as it stands.

The tiles are described in :mod:`belljar.viewer.tiles`, which builds them.
What is here reads their ``meta.json`` and looks files up, and imports none
of the libraries that read images, so that the state of the tiles of a whole
project can be told at once.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from belljar.io.project import ProjectError

if TYPE_CHECKING:
    from collections.abc import Sequence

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
    "detection_tiles_status",
    "is_current",
    "recorded_path",
    "tiles_status",
]

VERSION = 1
TILE_SIZE = 512
META_FILE = "meta.json"

SourceKind = Literal["sharpened", "max", "source"]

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
    """The image of a section there is most to see in: sharpened, else projected, else as read.

    Each is looked for by its path.

    Raises:
        FileNotFoundError: If none of the three is there.
    """
    candidates = (
        TileSource("sharpened", project.output_path("sharpen", section.stem)),
        TileSource("max", project.output_path("max_projection", section.stem)),
        TileSource("source", Path(section.source)),
    )
    for candidate in candidates:
        if candidate.path.is_file():
            return candidate
    raise FileNotFoundError(f"no image of the section {section.stem} is there: {section.source}")


def detection_image(project: Project, section: Section) -> TileSource | None:
    """The image the cells of a section are detected in, when it is not the alignment image.

    Its max projection, else the image as it was read; None for a section
    that has no detection image.

    Raises:
        FileNotFoundError: If the section has one and neither is there.
    """
    if section.detection is None:
        return None
    candidates = (
        TileSource("max", project.detection_max_path(section.stem)),
        TileSource("source", Path(section.detection.source)),
    )
    for candidate in candidates:
        if candidate.path.is_file():
            return candidate
    raise FileNotFoundError(
        f"the detection image of the section {section.stem} is not there: "
        f"{section.detection.source}"
    )


def detection_tiles_status(
    project: Project, stems: Sequence[str] | None
) -> dict[str, TilesState | None]:
    """How the tiles of the detection images stand, as :func:`tiles_status` tells of the others.

    Returns:
        The state for each section, None for one without a detection image.

    Raises:
        ProjectError: If the project has no section of a stem given.
    """
    by_stem = {section.stem: section for section in project.state.sections}
    if stems is None:
        stems = list(by_stem)
    unknown = [stem for stem in stems if stem not in by_stem]
    if unknown:
        raise ProjectError(f"the project has no section {unknown[0]!r}")
    status: dict[str, TilesState | None] = {}
    for stem in stems:
        if by_stem[stem].detection is None:
            status[stem] = None
            continue
        folder = project.detection_tiles_folder(stem)
        meta = _read_meta(folder)
        if not isinstance(meta, dict):
            status[stem] = meta
            continue
        try:
            source = detection_image(project, by_stem[stem])
        except FileNotFoundError:
            source = None
        made = source is not None and _made_of(meta, folder, source)
        status[stem] = "current" if made else "stale"
    return status


def is_current(folder: Path, source: TileSource) -> bool:
    """Whether the tiles in ``folder`` were made of ``source`` as its file stands now.

    They were when ``meta.json`` says so and the first tile of every channel
    is there, each looked up by its path.
    """
    meta = _read_meta(folder)
    return isinstance(meta, dict) and _made_of(meta, folder, source)


def tiles_status(project: Project, stems: Sequence[str] | None) -> dict[str, TilesState]:
    """How the tiles of the sections of a project stand, by the rule a build passes a section over.

    A section whose tiles are current is one :func:`belljar.viewer.tiles.build_tiles`
    would leave as it is. For each section one ``meta.json`` is read, and
    for one that has tiles a handful of files are looked up: its images, to
    find the best there is, and the first tile of every channel. No image
    and no tile is opened.

    Args:
        project: The project.
        stems: The sections to tell of, or None for all of them, in the
            order of the project.

    Returns:
        The state of the tiles of each section, in the order asked for.
        Tiles whose section has no image left are stale.

    Raises:
        ProjectError: If the project has no section of a stem given.
    """
    by_stem = {section.stem: section for section in project.state.sections}
    if stems is None:
        stems = list(by_stem)
    unknown = [stem for stem in stems if stem not in by_stem]
    if unknown:
        raise ProjectError(f"the project has no section {unknown[0]!r}")

    status: dict[str, TilesState] = {}
    for stem in stems:
        folder = project.tiles_folder(stem)
        meta = _read_meta(folder)
        if not isinstance(meta, dict):
            status[stem] = meta
            continue
        try:
            source = best_image(project, by_stem[stem])
        except FileNotFoundError:
            status[stem] = "stale"
            continue
        status[stem] = "current" if _made_of(meta, folder, source) else "stale"
    return status


def recorded_path(path: Path, folder: Path) -> str:
    """How the ``meta.json`` of the tiles in ``folder`` names the source at ``path``."""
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
