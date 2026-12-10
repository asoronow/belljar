"""The cells detected in a section as a file: JSON, one object per image.

File
----
``<section>.json`` holds::

    {"format": "belljar-detections", "schema": 1,
     "channels": [
       {"channel_index": 0, "image_width": 12000, "image_height": 9000,
        "model_name": "", "confidence_threshold": 0.25,
        "eccentricity_filter_version": 1,
        "boxes": [[x1, y1, x2, y2], ...], "scores": [0.91, ...]}]}

There is one entry of ``channels`` for every channel of the image the
detector ran on, in the order of the channels, also for a channel without a
cell: the count step takes the size of the image from it. ``boxes`` holds
one box per cell, its left, top, right and bottom edge in pixels of the
image, and ``scores`` the confidence of each, in the same order. The other
keys say what the detector was and how it was set. ``schema`` is raised when
a key changes its meaning or goes away.

What a file may hold
--------------------
The width and the height of the image are whole numbers from 1 to
1,000,000. A box has its right edge at or beyond its left one and its bottom
edge at or beyond its top one: a box stated the other way round is refused,
not turned over, since nothing the detector writes is one. A box may lie
partly or wholly outside the image; it is kept as it is, and the count step
counts a cell whose centre is off the image as outside every region. A file
is at most 512 MiB, of at most 64 channels and 5,000,000 cells in each, and
the name of a model is text of at most 200 characters.

Every value is held to the type its key states before it is used: a number
is a number and no text or truth value, a whole number has no fraction, and
nothing is converted to text.

JSON is chosen over a table of one row per cell because a channel without a
cell still has to state the size of its image and the settings of its run,
which a table of cells has no row for.

Earlier versions wrote ``<section>.pkl``, a pickle of the same values. Such
a file is read by :func:`read_detection_pickle` alone, which resolves no
name in it but that of the class the values were kept in, so a file that
carries anything else is refused before any of it runs.
"""

from __future__ import annotations

import dataclasses
import json
import math
from typing import TYPE_CHECKING

import numpy as np

from belljar.io.restricted_pickle import load_restricted
from belljar.types import DetectionResult

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

__all__ = [
    "DETECTIONS_EXTENSION",
    "DETECTIONS_FORMAT",
    "DETECTIONS_SCHEMA",
    "encode_detections",
    "read_desktop_detection_pickle",
    "read_detection_pickle",
    "read_detections",
]

DETECTIONS_FORMAT = "belljar-detections"
DETECTIONS_SCHEMA = 1
DETECTIONS_EXTENSION = "json"

_MAX_FILE_BYTES = 512 * 1024 * 1024
_MAX_CHANNELS = 64
_MAX_CELLS = 5_000_000
_MAX_SIDE = 1_000_000
_MAX_NAME = 200

_PICKLED_AS = {("belljar.types", "DetectionResult"): DetectionResult}


def encode_detections(channels: Sequence[DetectionResult]) -> bytes:
    """The bytes of the detections file of an image.

    Raises:
        ValueError: If the channels are not what a detections file may hold.
    """
    checked = _all_checked([_stated(channel) for channel in channels], "the detections")
    entries = [_entry(channel) for channel in checked]
    stated = {"format": DETECTIONS_FORMAT, "schema": DETECTIONS_SCHEMA, "channels": entries}
    return (json.dumps(stated, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")


def read_detections(path: Path) -> list[DetectionResult]:
    """The cells of each channel of an image, from its ``.json`` file.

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


def read_detection_pickle(path: Path) -> list[DetectionResult]:
    """The cells of each channel of an image, from the ``.pkl`` file an earlier version wrote.

    Raises:
        belljar.io.restricted_pickle.ForbiddenPickle: If the file names
            anything but the class the detections were kept in and what
            numpy rebuilds its values with. Nothing it names has been run.
        ValueError: If what it holds is not the detections of an image.
        OSError: If the file cannot be read.
    """
    _check_size(path)
    held = load_restricted(path, _PICKLED_AS)
    if not isinstance(held, list) or not all(isinstance(item, DetectionResult) for item in held):
        raise ValueError(f"{path.name} does not hold the detections of an image")
    return _all_checked([_stated(item) for item in held], path.name)


class _DesktopDetections:
    """What the desktop app pickled the cells of a channel as; it takes any attribute."""


_DESKTOP_PICKLED_AS: dict[tuple[str, str], type] = {
    ("__main__", "DetectionResult"): _DesktopDetections
}


def read_desktop_detection_pickle(path: Path, image_size: tuple[int, int]) -> list[DetectionResult]:
    """The cells of each channel of an image, from a ``Predictions_`` file of the desktop app.

    The desktop app kept the two sides of the image in either order, so the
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
        if sorted(_side(side) for side in sides) != sorted(image_size):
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


def _stated(channel: DetectionResult) -> dict[str, object]:
    """The values of a channel by field, a field the record lacks at the default of the class.

    A record unpickled from a version that had fewer fields holds no value
    for the later ones.
    """
    return {
        field.name: getattr(channel, field.name)
        for field in dataclasses.fields(DetectionResult)
        if hasattr(channel, field.name)
    }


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

    The shape of what the record holds is checked before any number in it
    is converted, so a record that is no channel costs nothing to refuse.

    Args:
        stated: The values of a channel by the names of its fields, as a
            file holds them.
        name: What to call the file in an error.

    Raises:
        ValueError: If a value is missing or does not fit its field.
    """
    try:
        held_boxes, held_scores = stated["boxes"], stated["scores"]
        if not isinstance(held_boxes, list) or not isinstance(held_scores, list):
            raise TypeError("the boxes or the scores are no list")
        if len(held_boxes) > _MAX_CELLS:
            raise ValueError(f"{len(held_boxes)} boxes, where at most {_MAX_CELLS} are read")
        if len(held_boxes) != len(held_scores):
            raise ValueError(f"{len(held_boxes)} boxes and {len(held_scores)} scores")
        if not all(isinstance(box, (list, tuple)) and len(box) == 4 for box in held_boxes):
            raise ValueError("a box does not have four edges")
        width = _side(stated["image_width"])
        height = _side(stated["image_height"])
        model_name = stated["model_name"]
        if not isinstance(model_name, str) or len(model_name) > _MAX_NAME:
            raise TypeError(f"the name of the model is no text of at most {_MAX_NAME} characters")
        boxes = [[_number(edge) for edge in box] for box in held_boxes]
        scores = [_number(score) for score in held_scores]
        for left, top, right, bottom in boxes:
            if right < left or bottom < top:
                raise ValueError(
                    f"the box [{left}, {top}, {right}, {bottom}] has its edges the wrong way round"
                )
        return DetectionResult(
            boxes=boxes,
            scores=scores,
            image_width=width,
            image_height=height,
            channel_index=_whole(stated["channel_index"]),
            model_name=model_name,
            confidence_threshold=_number(stated["confidence_threshold"]),
            eccentricity_filter_version=_whole(stated["eccentricity_filter_version"]),
        )
    except KeyError as error:
        raise ValueError(f"{name} holds a channel without {error}") from error
    except (TypeError, ValueError, OverflowError, RecursionError) as error:
        raise ValueError(
            f"{name} holds a channel that is not the detections of an image: "
            f"{type(error).__name__}: {error}"
        ) from error


def _side(value: object) -> int:
    side = _whole(value)
    if not 1 <= side <= _MAX_SIDE:
        raise ValueError(f"an image {side} pixels wide or high, where 1 to {_MAX_SIDE} is read")
    return side


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{_shown(value)} is no number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{number!r} is not a finite number")
    return number


def _whole(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{_shown(value)} is no whole number")
    return int(value)


def _shown(value: object) -> str:
    """A value for an error, without laying out what a list or a table holds."""
    if isinstance(value, (str, bytes)):
        return repr(value[:40])
    if isinstance(value, (int, float, np.number)):
        return repr(value)
    return f"a {type(value).__name__}"
