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

JSON is chosen over a table of one row per cell because a channel without a
cell still has to state the size of its image and the settings of its run,
which a table of cells has no row for.

Earlier versions wrote ``<section>.pkl``, a pickle of the same values. Such
a file is read by :func:`read_detection_pickle` alone, which resolves no
name in it but that of the class the values were kept in, so a file that
carries anything else is refused before any of it runs.
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

from belljar.io.restricted_pickle import load_restricted
from belljar.types import DetectionResult

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

__all__ = [
    "DETECTIONS_EXTENSION",
    "DETECTIONS_FORMAT",
    "DETECTIONS_SCHEMA",
    "encode_detections",
    "read_detection_pickle",
    "read_detections",
]

DETECTIONS_FORMAT = "belljar-detections"
DETECTIONS_SCHEMA = 1
DETECTIONS_EXTENSION = "json"

_PICKLED_AS = {("belljar.types", "DetectionResult"): DetectionResult}


def encode_detections(channels: Sequence[DetectionResult]) -> bytes:
    """The bytes of the detections file of an image.

    Raises:
        ValueError: If a channel has another number of scores than of
            boxes, a box without four edges, or a number that is not finite.
    """
    entries = [_entry(_checked(channel, "the detections")) for channel in channels]
    stated = {"format": DETECTIONS_FORMAT, "schema": DETECTIONS_SCHEMA, "channels": entries}
    return (json.dumps(stated, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")


def read_detections(path: Path) -> list[DetectionResult]:
    """The cells of each channel of an image, from its ``.json`` file.

    Raises:
        ValueError: If the file is not a detections file of a schema this
            code reads, or what it holds does not fit one.
        OSError: If the file cannot be read.
    """
    try:
        stated = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"{path.name} could not be read as JSON: {error}") from error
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
    results: list[DetectionResult] = []
    for entry in channels:
        if not isinstance(entry, dict):
            raise ValueError(f"{path.name} holds a channel that is no object")
        try:
            result = DetectionResult(
                boxes=entry["boxes"],
                scores=entry["scores"],
                image_width=entry["image_width"],
                image_height=entry["image_height"],
                channel_index=entry["channel_index"],
                model_name=entry["model_name"],
                confidence_threshold=entry["confidence_threshold"],
                eccentricity_filter_version=entry["eccentricity_filter_version"],
            )
        except KeyError as error:
            raise ValueError(f"{path.name} holds a channel without {error}") from error
        results.append(_checked(result, path.name))
    return results


def read_detection_pickle(path: Path) -> list[DetectionResult]:
    """The cells of each channel of an image, from the ``.pkl`` file an earlier version wrote.

    Raises:
        belljar.io.restricted_pickle.ForbiddenPickle: If the file names
            anything but the class the detections were kept in and what
            numpy rebuilds its values with. Nothing it names has been run.
        ValueError: If what it holds is not the detections of an image.
        OSError: If the file cannot be read.
    """
    held = load_restricted(path, _PICKLED_AS)
    if not isinstance(held, list) or not all(isinstance(item, DetectionResult) for item in held):
        raise ValueError(f"{path.name} does not hold the detections of an image")
    return [_checked(item, path.name) for item in held]


def _entry(channel: DetectionResult) -> dict[str, Any]:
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


def _checked(channel: DetectionResult, name: str) -> DetectionResult:
    """The channel with every value of the plain type its field states.

    Raises:
        ValueError: If a value does not fit its field.
    """
    try:
        stated = vars(channel)
        boxes = [[_number(edge) for edge in box] for box in stated["boxes"]]
        scores = [_number(score) for score in stated["scores"]]
        if any(len(box) != 4 for box in boxes):
            raise ValueError("a box does not have four edges")
        if len(boxes) != len(scores):
            raise ValueError(f"{len(boxes)} boxes and {len(scores)} scores")
        return DetectionResult(
            boxes=boxes,
            scores=scores,
            image_width=_whole(stated["image_width"]),
            image_height=_whole(stated["image_height"]),
            channel_index=_whole(stated.get("channel_index", 0)),
            model_name=str(stated.get("model_name", "")),
            confidence_threshold=_number(stated.get("confidence_threshold", 0.0)),
            eccentricity_filter_version=_whole(stated.get("eccentricity_filter_version", 0)),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"{name} holds a channel that is not the detections of an image: "
            f"{type(error).__name__}: {error}"
        ) from error


def _number(value: Any) -> float:
    if isinstance(value, (bool, str, bytes)):
        raise TypeError(f"{value!r} is no number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{value!r} is not a finite number")
    return number


def _whole(value: Any) -> int:
    if isinstance(value, (bool, str, bytes, float)):
        raise TypeError(f"{value!r} is no whole number")
    return int(value)
