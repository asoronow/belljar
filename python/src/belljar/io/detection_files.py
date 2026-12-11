"""The cells detected in a section as a file: JSON, one object per image.

``<section>.json`` holds:

```
{"format": "belljar-detections", "schema": 1,
 "channels": [
   {"channel_index": 0, "image_width": 12000, "image_height": 9000,
    "model_name": "", "confidence_threshold": 0.25,
    "eccentricity_filter_version": 1,
    "boxes": [[x1, y1, x2, y2], ...], "scores": [0.91, ...]}]}
```

There is one entry of ``channels`` for every channel of the image the
detector ran on, in the order of the channels, also for a channel without a
cell: the count step takes the size of the image from it. ``boxes`` holds
one box per cell, its left, top, right and bottom edge in pixels of the
image, and ``scores`` the confidence of each, in the same order. The other
keys say what the detector was and how it was set. ``schema`` is raised when
a key changes its meaning or goes away.

**What a file may hold.** The width and the height of the image are whole numbers from 1 to
1,000,000. A box has its right edge at or beyond its left one and its bottom
edge at or beyond its top one: a box stated the other way round is refused,
not turned over, since nothing the detector writes is one. A box may lie
partly or wholly outside the image; it is kept as it is, and the count step
counts a cell whose centre is off the image as outside every region. A file
is at most 512 MiB, of at most 64 channels and 5,000,000 cells in each, and
the name of a model is text of at most 200 characters.

Every value is held to the type its key states: a number is a number and no
text or truth value, and a whole number has no fraction.
"""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING, Annotated

import numpy as np
from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    TypeAdapter,
    ValidationError,
    model_validator,
)

from belljar.io.restricted_pickle import load_restricted
from belljar.types import DetectionResult

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

__all__ = [
    "DETECTIONS_EXTENSION",
    "DETECTIONS_FORMAT",
    "DETECTIONS_SCHEMA",
    "detection_pictures",
    "detection_pictures_of_the_other_layout",
    "encode_detections",
    "read_desktop_detection_pickle",
    "read_detections",
]

DETECTIONS_FORMAT = "belljar-detections"
"""What a detections file states under ``format``."""
DETECTIONS_SCHEMA = 1
"""The schema of the detections files that are written, and the only one read."""
DETECTIONS_EXTENSION = "json"
"""Extension of a detections file, without its dot."""

_MAX_FILE_BYTES = 512 * 1024 * 1024
_MAX_CHANNELS = 64
_MAX_CELLS = 5_000_000
_MAX_SIDE = 1_000_000
_MAX_NAME = 200


def detection_pictures(folder: Path, stem: str, channels: int) -> list[Path]:
    """Return where the pictures of the detections of a section are, one per channel.

    ``BBoxes_<stem>.png`` for an image of one channel, and
    ``BBoxes_<stem>_<channel>.png`` for each channel of an image of several,
    the channels counted from 0.
    """
    if channels == 1:
        return [folder / f"BBoxes_{stem}.png"]
    return [folder / f"BBoxes_{stem}_{channel}.png" for channel in range(channels)]


def detection_pictures_of_the_other_layout(folder: Path, stem: str, channels: int) -> list[Path]:
    """Return the pictures an earlier run left of a section that `detection_pictures` does not name.

    For an image of one channel these are the pictures of its channels,
    counted up from 0 for as long as there is one. For an image of several
    they are the one picture of the whole image and the pictures of the
    channels beyond its last.
    """
    left = [folder / f"BBoxes_{stem}.png"] if channels > 1 else []
    channel = 0 if channels == 1 else channels
    while (picture := folder / f"BBoxes_{stem}_{channel}.png").is_file():
        left.append(picture)
        channel += 1
    return left


def _plain(value: object) -> object:
    """A numpy number as the Python number it holds; anything else as it is."""
    return value.item() if isinstance(value, (np.integer, np.floating)) else value


# Strict: text and truth values are no numbers, and a whole number has no fraction.
_Number = Annotated[float, BeforeValidator(_plain), Field(strict=True, allow_inf_nan=False)]
_Whole = Annotated[int, BeforeValidator(_plain), Field(strict=True)]
_Side = Annotated[int, BeforeValidator(_plain), Field(strict=True, ge=1, le=_MAX_SIDE)]
_SIDES: TypeAdapter[list[int]] = TypeAdapter(list[_Side])


class _Channel(BaseModel):
    """What a detections file may hold of one channel."""

    boxes: list[Annotated[list[_Number], Field(min_length=4, max_length=4)]] = Field(
        max_length=_MAX_CELLS
    )
    scores: list[_Number]
    image_width: _Side
    image_height: _Side
    channel_index: _Whole
    model_name: str = Field(strict=True, max_length=_MAX_NAME)
    confidence_threshold: _Number
    eccentricity_filter_version: _Whole

    @model_validator(mode="after")
    def _every_box_is_scored_and_the_right_way_round(self) -> _Channel:
        if len(self.boxes) != len(self.scores):
            raise ValueError(f"{len(self.boxes)} boxes and {len(self.scores)} scores")
        for left, top, right, bottom in self.boxes:
            if right < left or bottom < top:
                raise ValueError(
                    f"the box [{left}, {top}, {right}, {bottom}] has its edges the wrong way round"
                )
        return self


def encode_detections(channels: Sequence[DetectionResult]) -> bytes:
    """Return the bytes of the detections file of an image.

    Raises:
        ValueError: If the channels are not what a detections file may hold.
    """
    stated = [
        {field.name: getattr(channel, field.name) for field in dataclasses.fields(channel)}
        for channel in channels
    ]
    checked = _all_checked(stated, "the detections")
    entries = [_entry(channel) for channel in checked]
    stated = {"format": DETECTIONS_FORMAT, "schema": DETECTIONS_SCHEMA, "channels": entries}
    return (json.dumps(stated, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")


def read_detections(path: Path) -> list[DetectionResult]:
    """Read the cells of each channel of an image from its ``.json`` file.

    Raises:
        ValueError: If the file is not a detections file of a schema this
            code reads, or what it holds does not fit one.
        OSError: If the file cannot be read.
    """
    _check_size(path)
    try:
        stated = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as error:
        raise ValueError(
            f"{path.name} could not be read as JSON: {type(error).__name__}: {error}"
        ) from error
    if not isinstance(stated, dict) or stated.get("format") != DETECTIONS_FORMAT:
        raise ValueError(f"{path.name} is not a detections file: it does not state its format")
    if stated.get("schema") != DETECTIONS_SCHEMA:
        raise ValueError(
            f"{path.name} is a detections file of schema {stated.get('schema')!r}; this "
            f"version reads schema {DETECTIONS_SCHEMA}"
        )
    channels = stated.get("channels")
    if not isinstance(channels, list):
        raise ValueError(f"{path.name} holds no list of channels")
    if not all(isinstance(entry, dict) for entry in channels[: _MAX_CHANNELS + 1]):
        raise ValueError(f"{path.name} holds a channel that is no object")
    return _all_checked(channels, path.name)


class _DesktopDetections:
    """What the desktop app pickled the cells of a channel as; it takes any attribute."""


_DESKTOP_PICKLED_AS: dict[tuple[str, str], type] = {
    ("__main__", "DetectionResult"): _DesktopDetections
}


def read_desktop_detection_pickle(path: Path, image_size: tuple[int, int]) -> list[DetectionResult]:
    """Read the cells of each channel of an image from a ``Predictions_`` file of the desktop app.

    Such a file states the two sides of the image in either order, so the
    image the file is of has to be known.

    Args:
        path: The file.
        image_size: Width and height of the image of the section.

    Raises:
        belljar.io.restricted_pickle.ForbiddenPickle: If the file names
            anything but the class the desktop app kept detections in and
            what numpy rebuilds its values with. Nothing it names has been run.
        ValueError: If what it holds is not the detections of that image.
        OSError: If the file cannot be read.
    """
    _check_size(path)
    held = load_restricted(path, _DESKTOP_PICKLED_AS)
    if not isinstance(held, list) or not all(isinstance(item, _DesktopDetections) for item in held):
        raise ValueError(f"{path.name} does not hold the detections of an image")
    width, height = image_size
    channels: list[dict[str, object]] = []
    for index, item in enumerate(held[: _MAX_CHANNELS + 1]):
        stated = vars(item)
        sides = stated.get("image_dimensions")
        if not isinstance(sides, (list, tuple)) or len(sides) != 2:
            raise ValueError(f"{path.name} does not state the size of its image")
        if sorted(_SIDES.validate_python(list(sides))) != sorted(image_size):
            raise ValueError(
                f"{path.name} holds the cells of an image of {_shown(sides[0])} by "
                f"{_shown(sides[1])}, and the image of the section is {width} by {height}"
            )
        channels.append(
            {
                "boxes": stated.get("boxes"),
                "scores": stated.get("scores"),
                "image_width": width,
                "image_height": height,
                "channel_index": index,
                "model_name": "",
                "confidence_threshold": 0.0,
                "eccentricity_filter_version": 0,
            }
        )
    return _all_checked(channels, path.name)


def _entry(channel: DetectionResult) -> dict[str, object]:
    return {
        "channel_index": channel.channel_index,
        "image_width": channel.image_width,
        "image_height": channel.image_height,
        "model_name": channel.model_name,
        "confidence_threshold": channel.confidence_threshold,
        "eccentricity_filter_version": channel.eccentricity_filter_version,
        "boxes": channel.boxes,
        "scores": channel.scores,
    }


def _check_size(path: Path) -> None:
    size = path.stat().st_size
    if size > _MAX_FILE_BYTES:
        raise ValueError(
            f"{path.name} is {size} bytes; a detections file is at most {_MAX_FILE_BYTES}"
        )


def _all_checked(channels: Sequence[Mapping[str, object]], name: str) -> list[DetectionResult]:
    if len(channels) > _MAX_CHANNELS:
        raise ValueError(f"{name} holds more than {_MAX_CHANNELS} channels")
    return [_checked(channel, name) for channel in channels]


def _checked(stated: Mapping[str, object], name: str) -> DetectionResult:
    """The channel a record states, with every value of the plain type its field states.

    Raises:
        ValueError: If a value is missing or does not fit its field.
    """
    try:
        channel = _Channel.model_validate(stated)
    except ValidationError as error:
        problems = "; ".join(
            ".".join(map(str, problem["loc"])) + ": " + problem["msg"]
            if problem["loc"]
            else problem["msg"]
            for problem in error.errors()
        )
        raise ValueError(
            f"{name} holds a channel that is not the detections of an image: {problems}"
        ) from error
    return DetectionResult(**channel.model_dump())


def _shown(value: object) -> str:
    """A value for an error, without laying out what a list or a table holds."""
    if isinstance(value, (str, bytes)):
        return repr(value[:40])
    if isinstance(value, (int, float, np.number)):
        return repr(value)
    return f"a {type(value).__name__}"
