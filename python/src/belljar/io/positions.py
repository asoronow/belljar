"""Where the sections of a project lie in the atlas, as estimated and as corrected by hand.

The positions are those of the file the estimate step writes and the align
step reads, ``estimates/estimates.json``. A correction is written into the
same file, so that the next alignment uses it, and the file then says under
``review`` which sections were corrected and when the positions were last
saved from a review.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from belljar.io.atomic import written_whole
from belljar.io.project import Project, ProjectError
from belljar.types import ADULT_POSITION_ATLAS, PositionAtlas, SliceAlignment

ANGLE_LIMIT_DEGREES = 30.0
"""How far a cut may be tilted either way about either axis in a review."""

_ALIGNMENTS = TypeAdapter(list[SliceAlignment])
_POSITION_ATLAS = TypeAdapter(PositionAtlas)


class SectionPosition(BaseModel):
    """The position of one section as a review states it."""

    model_config = ConfigDict(extra="forbid")

    section: str
    ap: float = Field(allow_inf_nan=False)
    angle_x: float = Field(allow_inf_nan=False)
    angle_y: float = Field(allow_inf_nan=False)
    angles_linked: bool


def _read(project: Project) -> tuple[dict[str, Any], list[SliceAlignment], PositionAtlas]:
    path = project.output_path("estimate", "")
    try:
        with open(path) as file:
            data = json.load(file)
    except FileNotFoundError as error:
        raise ProjectError("The positions of this project have not been estimated") from error
    except (OSError, ValueError) as error:
        raise ProjectError(f"Could not read {path}: {error}") from error
    if not isinstance(data, dict):
        raise ProjectError(f"{path} is not a file of estimates")
    try:
        alignments = _ALIGNMENTS.validate_python(data.get("alignments"))
        named = data.get("positions_atlas")
        atlas = ADULT_POSITION_ATLAS if named is None else _POSITION_ATLAS.validate_python(named)
    except (ValidationError, ValueError) as error:
        raise ProjectError(f"{path} is not a file of estimates: {error}") from error
    return data, alignments, atlas


def _edited(data: dict[str, Any]) -> set[str]:
    review = data.get("review")
    edited = review.get("edited") if isinstance(review, dict) else None
    return {stem for stem in edited if isinstance(stem, str)} if isinstance(edited, list) else set()


def _answer(
    project: Project, data: dict[str, Any], alignments: list[SliceAlignment], atlas: PositionAtlas
) -> dict[str, Any]:
    edited = _edited(data)
    by_stem = {alignment.section_name: alignment for alignment in alignments}
    return {
        "sections": [
            {
                "section": stem,
                "ap": alignment.ap_position,
                "angle_x": alignment.x_angle,
                "angle_y": alignment.y_angle,
                "angles_linked": alignment.linked,
                "hemisphere": alignment.hemisphere,
                "tilt_model": alignment.tilt_model,
                "source": "edited" if stem in edited else "estimated",
            }
            for stem in (section.stem for section in project.state.sections)
            if (alignment := by_stem.get(stem)) is not None
        ],
        "ap_range": [atlas.first_plane, atlas.last_plane],
        "angle_range": [-ANGLE_LIMIT_DEGREES, ANGLE_LIMIT_DEGREES],
        "reviewed": isinstance(data.get("review"), dict),
    }


def get_positions(project: Project) -> dict[str, Any]:
    """The position of every section that has one, in the order of the project.

    Returns:
        ``sections``, each with its plane ``ap``, its angles in degrees,
        whether its angles are those of all sections, the hemisphere and
        tilt model its position is stated in, and whether it was
        ``"estimated"`` or ``"edited"``; ``ap_range``, the first and last
        plane of the atlas the positions count that hold the brain;
        ``angle_range``; and ``reviewed``, whether positions were ever saved
        from a review.

    Raises:
        ProjectError: If there are no estimates, or they cannot be read.
    """
    return _answer(project, *_read(project))


def set_positions(project: Project, positions: list[SectionPosition]) -> dict[str, Any]:
    """Write corrected positions and mark the estimates as reviewed.

    Sections not named keep their position. A section whose position or
    angles change is marked as edited and loses what the estimator said of
    its own prediction, which no longer describes it. The file is replaced
    whole, and one line is added to the history of the project.

    Raises:
        ProjectError: If a section is named twice or has no estimate, or a
            position or an angle is out of range; nothing is written then.
    """
    data, alignments, atlas = _read(project)
    by_stem = {alignment.section_name: alignment for alignment in alignments}
    seen: set[str] = set()
    for position in positions:
        if position.section in seen:
            raise ProjectError(f"{position.section} is named twice")
        seen.add(position.section)
        if position.section not in by_stem:
            raise ProjectError(f"{position.section} has no estimated position")
        if not atlas.first_plane <= position.ap <= atlas.last_plane:
            raise ProjectError(
                f"{position.section}: the position {position.ap:g} is outside the brain, "
                f"which lies from plane {atlas.first_plane} to plane {atlas.last_plane}"
            )
        for angle in (position.angle_x, position.angle_y):
            if abs(angle) > ANGLE_LIMIT_DEGREES:
                raise ProjectError(
                    f"{position.section}: an angle of {angle:g} degrees is beyond "
                    f"{ANGLE_LIMIT_DEGREES:g}"
                )
    edited = _edited(data)
    for position in positions:
        alignment = by_stem[position.section]
        stated = (position.ap, position.angle_x, position.angle_y)
        held = (alignment.ap_position, alignment.x_angle, alignment.y_angle)
        if not all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(stated, held, strict=True)):
            alignment.ap_position, alignment.x_angle, alignment.y_angle = stated
            alignment.anchoring_vectors = None
            alignment.uncertainty = None
            edited.add(position.section)
        alignment.linked = position.angles_linked
    data["alignments"] = [asdict(alignment) for alignment in alignments]
    data["review"] = {
        "edited": sorted(edited),
        "time": datetime.now(timezone.utc).isoformat(),
    }
    path = project.output_path("estimate", "")
    with written_whole(path) as part, open(part, "w") as file:
        json.dump(data, file, indent=2, allow_nan=False)
    project.note("positions", sections=len(positions), edited=len(edited))
    return _answer(project, data, alignments, atlas)
