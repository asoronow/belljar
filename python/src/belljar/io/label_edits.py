"""What a person changed of the labels of a section after it was aligned.

The labels the align step writes are never rewritten. The changes are kept
beside them, per section, at a fixed path of the project,
``review/labels/<stem>.json``:

```
{"version": 1,
 "edits": [{"kind": "erase", "polygon": [[x, y], ...]},
           {"kind": "repaint", "region": 315, "polygon": [[x, y], ...]},
           {"kind": "layers_to_parents"}]}
```

A polygon is given in pixels of the label map of the section, which are the
pixels of the image it was aligned from. The edits are applied in the order
they are listed: the pixels inside an erased polygon count as outside the
brain, those inside a repainted one as the region it names, and
``layers_to_parents`` gives every pixel of a layer, over the whole section,
to the region directly above that layer in the atlas. A section with no file
has no edits.

`effective_labels` is what the count step and the review screen read,
so that what is shown is what is counted.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from belljar.io.atomic import write_json
from belljar.io.project import ProjectError, project_lock

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    from belljar.io.project import Project

__all__ = [
    "EDITS_LIMIT",
    "VERTICES_LIMIT",
    "LabelEdit",
    "apply_label_edits",
    "effective_label_pages",
    "effective_labels",
    "label_edits_path",
    "read_label_edits",
    "set_label_edits",
]

EDITS_LIMIT = 200
"""The most edits a section may have."""
VERTICES_LIMIT = 500
"""The most corners a polygon may have."""
_VERSION = 1

_Point = Annotated[list[float], Field(min_length=2, max_length=2)]


class LabelEdit(BaseModel):
    """One change to the labels of a section.

    Attributes:
        kind: ``"erase"`` puts the pixels of the polygon outside the brain;
            ``"repaint"`` gives them to a region; ``"layers_to_parents"``
            gives the pixels of every layer of the section to the region
            directly above the layer.
        polygon: The corners of the area, as ``[x, y]`` in pixels of the
            label map; None for ``"layers_to_parents"``, which takes the
            whole section.
        region: The structure id a repainted area is given; None for any
            other edit.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    kind: Literal["erase", "repaint", "layers_to_parents"]
    polygon: list[_Point] | None = Field(default=None, min_length=3, max_length=VERTICES_LIMIT)
    region: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _fields_go_with_kind(self) -> LabelEdit:
        if (self.kind == "repaint") != (self.region is not None):
            raise ValueError("a repainted area names a region, and no other edit names one")
        if (self.kind == "layers_to_parents") != (self.polygon is None):
            raise ValueError(
                "an erased or repainted area has a polygon, and layers_to_parents has none"
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        """Return the edit as the file and the server state it, without what it has not."""
        described: dict[str, Any] = {"kind": self.kind}
        if self.polygon is not None:
            described["polygon"] = self.polygon
        if self.region is not None:
            described["region"] = self.region
        return described


def label_edits_path(project: Project, stem: str) -> Path:
    """Return where the edits of the labels of a section are kept."""
    return project.folder / "review" / "labels" / f"{stem}.json"


def read_label_edits(project: Project, stem: str) -> list[LabelEdit]:
    """Read the edits of the labels of a section, in the order they apply; none without a file.

    Raises:
        ProjectError: If the file is there and cannot be read as edits.
    """
    path = label_edits_path(project, stem)
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as error:
        raise ProjectError(f"{path} cannot be read: {error}") from error
    edits = content.get("edits") if isinstance(content, dict) else None
    if not isinstance(edits, list) or len(edits) > EDITS_LIMIT:
        raise ProjectError(f"{path} does not hold the edits of a section")
    try:
        return [LabelEdit.model_validate(edit) for edit in edits]
    except ValidationError as error:
        raise ProjectError(f"{path} does not hold the edits of a section: {error}") from error


def set_label_edits(
    project: Project,
    stem: str,
    edits: Sequence[LabelEdit],
    *,
    shape: tuple[int, int],
    regions: Collection[int],
) -> None:
    """Replace the edits of the labels of a section.

    The file is written whole, and the history of the project gets one line.

    Args:
        project: The project.
        stem: The section.
        edits: The edits, in the order they apply.
        shape: Height and width of the label map of the section.
        regions: The structure ids of the atlas of the project.

    Raises:
        ValueError: If there are more edits than a section may have, a corner
            lies outside the label map, or a region is not one of the atlas.
    """
    if len(edits) > EDITS_LIMIT:
        raise ValueError(f"a section has at most {EDITS_LIMIT} edits")
    height, width = shape
    for index, edit in enumerate(edits):
        if any(not (0 <= x <= width and 0 <= y <= height) for x, y in edit.polygon or ()):
            raise ValueError(
                f"edit {index} has a corner outside the labels, which are "
                f"{width} by {height} pixels"
            )
        if edit.region is not None and edit.region not in regions:
            raise ValueError(
                f"edit {index} names the region {edit.region}, which the atlas has not"
            )
    with project_lock(project.folder):
        path = label_edits_path(project, stem)
        path.parent.mkdir(parents=True, exist_ok=True)
        content = {"version": _VERSION, "edits": [edit.to_dict() for edit in edits]}
        write_json(path, content, indent=1)
        project.record("review", of="labels", section=stem, edits=len(edits))


def apply_label_edits(
    labels: NDArray[Any],
    edits: Sequence[LabelEdit],
    sides: NDArray[Any] | None = None,
    *,
    layer_parents: Callable[[], Mapping[int, int]],
) -> tuple[NDArray[Any], NDArray[Any] | None]:
    """Return the labels, and their sides if any, with the edits applied in order.

    An erased pixel has no side; a repainted one, and one of a layer given
    to the region above it, keeps the side of where it is. The arrays given
    are left as they are.

    Args:
        labels: The label map of a section.
        edits: The edits, in the order they apply.
        sides: The side of each pixel, if the labels state sides.
        layer_parents: Gives, for each layer of the atlas, the region
            directly above it, as `belljar.atlas.hierarchy.layer_parents`
            does. Called only when an edit is ``"layers_to_parents"``.
    """
    if not edits:
        return labels, sides
    # Imported here: the server reads this module to answer methods that open no image.
    import numpy as np
    from PIL import Image, ImageDraw

    from belljar.io.label_files import UNKNOWN_SIDE

    edited = labels.copy()
    sided = None if sides is None else sides.copy()
    height, width = edited.shape[:2]
    for edit in edits:
        if edit.polygon is None:
            parents = layer_parents()
            present, inverse = np.unique(edited, return_inverse=True)
            above = np.array(
                [parents.get(int(label), int(label)) for label in present], dtype=edited.dtype
            )
            edited = above[inverse].reshape(edited.shape)
            continue
        mask = Image.new("1", (width, height), 0)
        ImageDraw.Draw(mask).polygon([(x, y) for x, y in edit.polygon], fill=1, outline=1)
        inside = np.asarray(mask, dtype=bool)
        edited[inside] = edit.region or 0
        if sided is not None and edit.region is None:
            sided[inside] = UNKNOWN_SIDE
    return edited, sided


def effective_label_pages(
    project: Project, stem: str, *, layer_parents: Callable[[], Mapping[int, int]]
) -> tuple[NDArray[Any], NDArray[Any] | None]:
    """Read the labels of a section and their sides as they are counted.

    They are those of the align step with the edits of the section applied.
    The sides are None for labels that state none.

    Args:
        project: The project.
        stem: The section.
        layer_parents: As `apply_label_edits` takes it.

    Raises:
        ProjectError: If the edits of the section cannot be read.
        OSError: If the labels cannot be read.
        ValueError: If the file of the labels does not hold what a label file does.
    """
    from belljar.pipeline.count import load_annotation, load_sides

    path = project.output_path("align", stem)
    return apply_label_edits(
        load_annotation(path),
        read_label_edits(project, stem),
        load_sides(path),
        layer_parents=layer_parents,
    )


def effective_labels(
    project: Project, stem: str, *, layer_parents: Callable[[], Mapping[int, int]]
) -> NDArray[Any]:
    """Read the labels of a section as they are counted and shown; see `effective_label_pages`."""
    return effective_label_pages(project, stem, layer_parents=layer_parents)[0]
