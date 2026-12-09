"""Display tiles: what the window shows of a section, cut into small 8-bit images.

The tiles of a section are a folder of its own, found by the stem of the
section and by nothing else::

    tiles/<stem>/meta.json
    tiles/<stem>/<channel>/<level>/<column>_<row>.png

Every channel of the image has its own tiles, in grey, so that the window
can tint a channel and switch it off. Level 0 is the image at full size and
each level after it is half the one before, rounded up, down to the first
that fits one tile. A tile is 512 pixels wide and high, less at the right
and bottom edges of its level, and ``<column>_<row>`` counts tiles from the
top left corner.

The grey levels of a channel are its values between two bounds, the display
range, spread over 0 to 255: the 0.5 and the 99.8 percentile of the pixels
that are not zero, taken on a thinned copy of the channel. In an image of
floating point values, the pixels that are not numbers or are infinite count
for nothing in the range and are shown as 0.

``meta.json`` says what the tiles were made of::

    {"version": 1,
     "source": {"kind": "sharpened" | "max" | "source", "path": str,
                "size_bytes": int, "mtime_ns": int},
     "width": int, "height": int, "channels": int, "dtype": str,
     "tile_size": 512,
     "levels": [{"width": int, "height": int}, ...],
     "display_range": [[low, high], ...]}

with one entry of ``levels`` per level, level 0 first, and one of
``display_range`` per channel. The path of a source inside the project
folder is written from that folder, with forward slashes, so that the tiles
of a project that is moved stay those of its images; any other is written
whole.

The folder of a section appears whole: it is built beside it as
``.<stem>.building`` and renamed when the last file is written, the tiles it
replaces having been renamed to ``.<stem>.replaced`` and removed after. A
build that is cancelled or fails removes what it wrote and leaves the tiles
that were there before it. What a build that was killed left under those two
names is removed by the next build of the section; no folder is listed for
it.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np
import tifffile

from belljar.io.formats import is_tiff
from belljar.io.project import ProjectError
from belljar.pipeline.max_projection import KNOWN_AXES, UNLABELED_AXES

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from belljar.io.project import Project, Section
    from belljar.pipeline.progress import Progress

__all__ = [
    "META_FILE",
    "TILE_SIZE",
    "TileSource",
    "best_image",
    "build_section",
    "build_tiles",
    "is_current",
    "level_sizes",
    "read_channels",
]

logger = logging.getLogger(__name__)

VERSION = 1
TILE_SIZE = 512
META_FILE = "meta.json"

SourceKind = Literal["sharpened", "max", "source"]

_RANGE_PERCENTILES = (0.5, 99.8)
_RANGE_SAMPLE_SIDE = 2048
# Rows converted to grey levels at a time: what the conversion holds beside the image and the
# level stays within a few tens of megabytes however large the section is.
_STRIP_ROWS = 256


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


def level_sizes(width: int, height: int) -> list[tuple[int, int]]:
    """The width and height of every level of an image, level 0 first."""
    sizes = [(width, height)]
    while max(sizes[-1]) > TILE_SIZE:
        last_width, last_height = sizes[-1]
        sizes.append((math.ceil(last_width / 2), math.ceil(last_height / 2)))
    return sizes


def read_channels(path: Path) -> list[NDArray[Any]]:
    """Read an image as its channels, each a plane of the values the file stores.

    A TIFF is read by its axes. Its channels are the C axis, or the samples
    of a pixel when it has none; every other axis but Y and X is projected
    away by its maximum, as the max projection step does. Without axes, a
    plane is one channel and a stack of planes, the smallest dimension
    first, is projected into one. A TIFF that stores white as zero is turned
    over, so that a larger value is a brighter pixel.

    Any other image has the channels of its colour, red first, and no alpha.

    Raises:
        ValueError: If the file cannot be decoded, its layout cannot be told
            from its axes or its shape, or it is a TIFF with a time axis or
            with an alpha sample: neither is read as planes or as a channel.
    """
    image = _read_tiff(path) if is_tiff(path) else _read_colour(path)
    if image.dtype == np.bool_:
        image = image.astype(np.uint8)
    return list(image)


def _read_tiff(path: Path) -> NDArray[Any]:
    """The channels of a TIFF, as an array with the channels along its first axis."""
    with tifffile.TiffFile(path) as file:
        series = file.series[0]
        axes = series.axes
        page = file.pages.first
        if not set(axes) <= KNOWN_AXES | UNLABELED_AXES:
            raise ValueError(
                f"{path.name} has the axes {axes!r}; beside Y and X, only planes (Z), channels "
                "(C) and the samples of a pixel (S) are read"
            )
        if getattr(page, "extrasamples", ()):
            raise ValueError(
                f"{path.name} has an alpha or another extra sample in its pixels, which is not "
                "a channel of the image"
            )
        image = series.asarray()
        min_is_white = getattr(getattr(page, "photometric", None), "name", "") == "MINISWHITE"

    if set(axes) <= KNOWN_AXES and "Y" in axes and "X" in axes:
        channel_axis = "C" if "C" in axes else "S" if "S" in axes else None
        stack = tuple(
            index for index, axis in enumerate(axes) if axis not in ("Y", "X", channel_axis)
        )
        if stack:
            image = image.max(axis=stack)
        kept = [axis for axis in axes if axis in ("Y", "X", channel_axis)]
        order = [kept.index(axis) for axis in (channel_axis, "Y", "X") if axis is not None]
        image = image.transpose(order)
        if channel_axis is None:
            image = image[None]
    elif image.ndim == 2:
        image = image[None]
    elif image.ndim == 3 and image.shape[0] == min(image.shape):
        image = image.max(axis=0)[None]
    else:
        raise ValueError(
            f"{path.name} has the shape {image.shape} and no axes; a stack has its planes along "
            "its first and smallest dimension"
        )

    if min_is_white and np.issubdtype(image.dtype, np.unsignedinteger):
        image = np.iinfo(image.dtype).max - image
    return image


def _read_colour(path: Path) -> NDArray[Any]:
    # The file is read here and decoded from memory: OpenCV opens no path with a letter outside
    # the code page on Windows.
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"{path.name} could not be decoded")
    if image.ndim == 2:
        return image[None]
    # OpenCV decodes colour as blue, green, red, and a fourth or a second sample is the alpha.
    colour = image[:, :, 2::-1] if image.shape[2] >= 3 else image[:, :, :1]
    return colour.transpose(2, 0, 1)


def display_range(channel: NDArray[Any]) -> tuple[float, float]:
    """The values of a channel shown as black and as white.

    Returns:
        The 0.5 and the 99.8 percentile of the pixels that are not zero, of
        every ``n``-th pixel along both axes where the channel is large. A
        channel of one value has it shown as white, and one of zeros alone
        is black. Pixels that are not numbers, or are infinite, are left out.
    """
    step = max(1, math.ceil(max(channel.shape) / _RANGE_SAMPLE_SIDE))
    sample = channel[::step, ::step]
    lit = sample[sample != 0]
    if np.issubdtype(channel.dtype, np.floating):
        lit = lit[np.isfinite(lit)]
    if lit.size == 0:
        return (0.0, 1.0)
    low, high = (float(bound) for bound in np.percentile(lit, _RANGE_PERCENTILES))
    if high <= low:
        low = min(low, 0.0)
    if high <= low:
        high = low + 1.0
    return (low, high)


def to_display(channel: NDArray[Any], low: float, high: float) -> NDArray[np.uint8]:
    """Spread the values of a channel between two bounds over the grey levels 0 to 255.

    A pixel that is not a number, or is infinite, is shown as 0.
    """
    scale = 255.0 / (high - low)
    table: NDArray[np.uint8] | None = None
    if channel.dtype in (np.uint8, np.uint16):
        values = np.arange(np.iinfo(channel.dtype).max + 1, dtype=np.float64)
        table = np.clip(np.rint((values - low) * scale), 0, 255).astype(np.uint8)

    shown = np.empty(channel.shape, dtype=np.uint8)
    for top in range(0, channel.shape[0], _STRIP_ROWS):
        strip = channel[top : top + _STRIP_ROWS]
        if table is not None:
            shown[top : top + _STRIP_ROWS] = table[strip]
        else:
            levels = (strip.astype(np.float64) - low) * scale
            levels[~np.isfinite(levels)] = 0.0
            shown[top : top + _STRIP_ROWS] = np.clip(np.rint(levels), 0, 255)
    return shown


def is_current(folder: Path, source: TileSource) -> bool:
    """Whether the tiles in ``folder`` were made of ``source`` as its file stands now.

    They were when ``meta.json`` says so and the first tile of every channel
    is there, each looked up by its path.
    """
    try:
        meta = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
        made_of = meta["source"]
        stat = source.path.stat()
        return (
            meta["version"] == VERSION
            and meta["tile_size"] == TILE_SIZE
            and made_of["kind"] == source.kind
            and made_of["path"] == _recorded_path(source.path, folder)
            and made_of["size_bytes"] == stat.st_size
            and made_of["mtime_ns"] == stat.st_mtime_ns
            and all(
                (folder / str(channel) / "0" / "0_0.png").is_file()
                for channel in range(meta["channels"])
            )
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _recorded_path(path: Path, folder: Path) -> str:
    """How the ``meta.json`` of the tiles in ``folder`` names the source at ``path``."""
    project_folder = folder.parent.parent
    try:
        return path.relative_to(project_folder).as_posix()
    except ValueError:
        return str(path)


def build_section(folder: Path, source: TileSource, progress: Progress) -> dict[str, Any]:
    """Build the tiles of one section and put them in place whole.

    Args:
        folder: Where the tiles of the section go, ``tiles/<stem>`` in the
            folder of its project; its parent is made when it is not there.
            Tiles already there are replaced once the new ones are complete.
        source: The image to cut.
        progress: Asked, between the levels of a channel, whether the build
            was cancelled.

    Returns:
        What ``meta.json`` holds.

    Raises:
        StepCancelled: If the build was cancelled; nothing of it is left.
        ValueError: If the image cannot be read.
        OSError: If a file cannot be read or written.
    """
    folder.parent.mkdir(parents=True, exist_ok=True)
    building = _building(folder)
    for leftover in (building, _replaced(folder)):
        shutil.rmtree(leftover, ignore_errors=True)
    try:
        building.mkdir()
        meta = _write_pyramid(building, source, _recorded_path(source.path, folder), progress)
        _put_in_place(building, folder)
    except BaseException:
        shutil.rmtree(building, ignore_errors=True)
        raise
    return meta


def build_tiles(
    project: Project, stems: Sequence[str] | None, progress: Progress
) -> dict[str, Any]:
    """Build the tiles of the sections of a project that have none, or stale ones.

    The sections are worked through one at a time, each from the best image
    it has. A section whose tiles were made of that image as it stands is
    passed over. One that cannot be built is reported and the others are
    still built.

    Args:
        project: The project.
        stems: The sections to build, or None for all of them, in the order
            of the project.
        progress: Told the section about to be built, and asked before each
            whether the build was cancelled.

    Returns:
        ``{"built": [stem], "current": [stem], "failed": [{"section": stem,
        "error": str}]}``.

    Raises:
        ProjectError: If the project has no section of a stem given.
        StepCancelled: If the build was cancelled; the sections built before
            keep their tiles and the one under way has none of this build.
    """
    by_stem = {section.stem: section for section in project.state.sections}
    if stems is None:
        stems = list(by_stem)
    unknown = [stem for stem in stems if stem not in by_stem]
    if unknown:
        raise ProjectError(f"the project has no section {unknown[0]!r}")

    built: list[str] = []
    current: list[str] = []
    failed: list[dict[str, str]] = []
    total = len(stems)
    for index, stem in enumerate(stems):
        progress.raise_if_cancelled()
        progress.report(index, total, f"Building the tiles of {stem}", section=stem)
        folder = project.tiles_folder(stem)
        try:
            source = best_image(project, by_stem[stem])
            if is_current(folder, source):
                current.append(stem)
                continue
            build_section(folder, source, progress)
        except Exception as error:
            logger.exception("The tiles of %s could not be built", stem)
            failed.append({"section": stem, "error": str(error) or type(error).__name__})
            continue
        built.append(stem)
    progress.report(total, total, "Done")
    return {"built": built, "current": current, "failed": failed}


def _write_pyramid(
    building: Path, source: TileSource, recorded_path: str, progress: Progress
) -> dict[str, Any]:
    # Taken before the image is read: a file that changes meanwhile leaves tiles that are stale
    # by their own record.
    stat = source.path.stat()
    channels = read_channels(source.path)
    height, width = channels[0].shape
    sizes = level_sizes(width, height)
    ranges: list[tuple[float, float]] = []
    for number, channel in enumerate(channels):
        low, high = display_range(channel)
        ranges.append((low, high))
        level = to_display(channel, low, high)
        for depth, (level_width, level_height) in enumerate(sizes):
            progress.raise_if_cancelled()
            if depth:
                halved = cv2.resize(
                    level, (level_width, level_height), interpolation=cv2.INTER_AREA
                )
                level = np.asarray(halved, dtype=np.uint8)
            _write_level(building / str(number) / str(depth), level)

    meta = {
        "version": VERSION,
        "source": {
            "kind": source.kind,
            "path": recorded_path,
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        },
        "width": width,
        "height": height,
        "channels": len(channels),
        "dtype": str(channels[0].dtype),
        "tile_size": TILE_SIZE,
        "levels": [{"width": w, "height": h} for w, h in sizes],
        "display_range": [list(bounds) for bounds in ranges],
    }
    # Written last and flushed to the disk: tiles with a ``meta.json`` are complete, after a
    # power cut too.
    with open(building / META_FILE, "w", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(meta, indent=1) + "\n")
        file.flush()
        os.fsync(file.fileno())
    return meta


def _write_level(folder: Path, level: NDArray[np.uint8]) -> None:
    folder.mkdir(parents=True)
    for row, top in enumerate(range(0, level.shape[0], TILE_SIZE)):
        for column, left in enumerate(range(0, level.shape[1], TILE_SIZE)):
            tile = level[top : top + TILE_SIZE, left : left + TILE_SIZE]
            done, encoded = cv2.imencode(".png", tile)
            if not done:
                raise ValueError(f"the tile {column}_{row} of {folder} could not be encoded")
            (folder / f"{column}_{row}.png").write_bytes(encoded.tobytes())


def _building(folder: Path) -> Path:
    # A stem holds no dot, so no section has a folder of such a name.
    return folder.parent / f".{folder.name}.building"


def _replaced(folder: Path) -> Path:
    return folder.parent / f".{folder.name}.replaced"


def _put_in_place(building: Path, folder: Path) -> None:
    """Rename a finished build to its folder, taking the tiles that were there out of the way.

    Between the two renames of a replacement the folder is not there: for
    that moment a reader finds no ``meta.json`` and no tile, and reads again.
    """
    replaced = _replaced(folder)
    try:
        os.rename(folder, replaced)
    except FileNotFoundError:
        os.rename(building, folder)
        return
    try:
        os.rename(building, folder)
    except BaseException:
        os.rename(replaced, folder)
        raise
    shutil.rmtree(replaced, ignore_errors=True)
