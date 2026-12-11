"""The part of its atlas slice a person painted out for a section, before the section is aligned.

The mask of a section is kept at a fixed path of the project,
``review/masks/<stem>.json``:

```
{"version": 1,
 "strokes": [{"radius_um": 60.0, "points": [[x, y], ...]}]}
```

A stroke is the path of a round brush. Its points and its radius are in
micrometres, the points counted from the top left corner of the atlas slice
of the section, so that a mask is the same whatever size the slice was shown
at when it was painted. A section with no file has no mask.

`painted_pixels` is what the align step and the slice on screen both
read, so that what is shown erased is what is erased.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from belljar.io.atomic import write_json
from belljar.io.project import ProjectError, project_lock

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import numpy as np
    from numpy.typing import NDArray

    from belljar.io.project import Project

__all__ = [
    "POINTS_LIMIT",
    "STROKES_LIMIT",
    "Stroke",
    "painted_mask_path",
    "painted_pixels",
    "read_painted_mask",
    "set_painted_mask",
]

STROKES_LIMIT = 200
"""The most strokes a mask may have."""
POINTS_LIMIT = 2000
"""The most points a stroke may have."""
_VERSION = 1

_CLOSED_UM = 100.0
"""How far painted pixels reach towards each other to close what lies between them."""

_Point = Annotated[list[float], Field(min_length=2, max_length=2)]


class Stroke(BaseModel):
    """One path of the brush over the atlas slice of a section.

    Attributes:
        radius_um: Radius of the round brush, in micrometres.
        points: Where the centre of the brush went, as ``[x, y]`` in
            micrometres from the top left corner of the slice. The brush
            covers the straight line between one point and the next.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    radius_um: float = Field(gt=0)
    points: list[_Point] = Field(min_length=1, max_length=POINTS_LIMIT)


def painted_mask_path(project: Project, stem: str) -> Path:
    """Return where the painted mask of a section is kept."""
    return project.folder / "review" / "masks" / f"{stem}.json"


def read_painted_mask(project: Project, stem: str) -> list[Stroke]:
    """Read the strokes of the painted mask of a section; none without a file.

    Raises:
        ProjectError: If the file is there and cannot be read as a mask.
    """
    path = painted_mask_path(project, stem)
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as error:
        raise ProjectError(f"{path} cannot be read: {error}") from error
    strokes = content.get("strokes") if isinstance(content, dict) else None
    if not isinstance(strokes, list) or len(strokes) > STROKES_LIMIT:
        raise ProjectError(f"{path} does not hold the painted mask of a section")
    try:
        return [Stroke.model_validate(stroke) for stroke in strokes]
    except ValidationError as error:
        raise ProjectError(
            f"{path} does not hold the painted mask of a section: {error}"
        ) from error


def set_painted_mask(project: Project, stem: str, strokes: Sequence[Stroke]) -> None:
    """Replace the painted mask of a section; no strokes take the mask away.

    The file is written whole, or removed, and the history of the project
    gets one line.

    Raises:
        ProjectError: If the project has no section of that stem.
        ValueError: If there are more strokes than a mask may have.
    """
    project.sections_named([stem])
    if len(strokes) > STROKES_LIMIT:
        raise ValueError(f"a mask has at most {STROKES_LIMIT} strokes")
    with project_lock(project.folder):
        path = painted_mask_path(project, stem)
        if strokes:
            path.parent.mkdir(parents=True, exist_ok=True)
            content = {"version": _VERSION, "strokes": [stroke.model_dump() for stroke in strokes]}
            write_json(path, content, indent=1)
        else:
            path.unlink(missing_ok=True)
        project.record("review", of="mask", section=stem, strokes=len(strokes))


def painted_pixels(
    strokes: Sequence[Stroke], shape: tuple[int, int], pixel_um: float
) -> NDArray[np.bool_]:
    """Return the pixels of an atlas slice that a mask paints out.

    Gaps and holes between painted pixels are closed where they are up to
    200 micrometres wide, so that an area painted with a loose hand is erased
    whole.

    Args:
        strokes: The strokes of the mask.
        shape: Height and width of the slice, in pixels.
        pixel_um: Size of a pixel of the slice, in micrometres.

    Returns:
        A mask of that shape, set where the slice is painted out.
    """
    # Imported here: the server reads this module to answer methods that open no image.
    import cv2
    import numpy as np

    painted = np.zeros(shape, dtype=np.uint8)
    for stroke in strokes:
        radius = max(1, round(stroke.radius_um / pixel_um))
        centres = [(int(x // pixel_um), int(y // pixel_um)) for x, y in stroke.points]
        for start, end in zip(centres, centres[1:], strict=False):
            cv2.line(painted, start, end, (1,), thickness=2 * radius + 1)
        for centre in centres:
            cv2.circle(painted, centre, radius, (1,), thickness=cv2.FILLED)
    reach = round(_CLOSED_UM / pixel_um)
    if reach > 0:
        kernel = np.ones((2 * reach + 1, 2 * reach + 1), dtype=np.uint8)
        painted = cv2.morphologyEx(painted, cv2.MORPH_CLOSE, kernel)
    return painted.astype(np.bool_)
