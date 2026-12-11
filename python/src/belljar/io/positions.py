"""Where the sections of a project lie in the atlas, as estimated and as corrected by hand.

The positions are those of the files the estimate step writes for a project
and the align step reads: one ``estimates/<stem>.json`` for each section,
holding its ``alignment`` and the ``positions_atlas`` its plane counts. A
correction is written into the file of its section, so that the next
alignment of that section uses it, and ``estimates/estimates.json``, the
table of all of them, is written again from the same positions.
``estimates/review.json`` says which sections were corrected, which were
accepted, corrected or as estimated, and when the positions were last saved
from a review.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from belljar.io.atomic import written_whole
from belljar.io.project import Project, ProjectError
from belljar.pipeline.project_run import estimate_file
from belljar.types import ADULT_POSITION_ATLAS, PositionAtlas, SliceAlignment

if TYPE_CHECKING:
    from pathlib import Path

ANGLE_LIMIT_DEGREES = 30.0
"""How far a cut may be tilted either way about either axis in a review."""

_ALIGNMENT = TypeAdapter(SliceAlignment)
_POSITION_ATLAS = TypeAdapter(PositionAtlas)


class SectionPosition(BaseModel):
    """The position of one section as a review states it."""

    model_config = ConfigDict(extra="forbid")

    section: str
    ap: float = Field(allow_inf_nan=False)
    angle_x: float = Field(allow_inf_nan=False)
    angle_y: float = Field(allow_inf_nan=False)
    angles_linked: bool
    region: Literal["A", "C", "NC"]


def _table_file(project: Project) -> Path:
    return project.folder / "estimates" / "estimates.json"


def _review_file(project: Project) -> Path:
    return project.folder / "estimates" / "review.json"


def _json(path: Path) -> Any:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def _write(path: Path, content: Any) -> None:
    with written_whole(path) as part, open(part, "w", encoding="utf-8") as file:
        json.dump(content, file, indent=2, allow_nan=False)


def _read(
    project: Project,
) -> tuple[dict[str, dict[str, Any]], list[SliceAlignment], PositionAtlas]:
    """The file of each estimated section, the alignments in project order, and their atlas."""
    files: dict[str, dict[str, Any]] = {}
    alignments: list[SliceAlignment] = []
    atlas: PositionAtlas | None = None
    for section in project.state.sections:
        path = estimate_file(project, section.stem)
        try:
            data = _json(path)
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as error:
            raise ProjectError(f"Could not read {path}: {error}") from error
        try:
            if not isinstance(data, dict):
                raise ValueError("it holds no alignment")
            alignment = _ALIGNMENT.validate_python(data.get("alignment"))
            named = data.get("positions_atlas")
            of_file = (
                ADULT_POSITION_ATLAS if named is None else _POSITION_ATLAS.validate_python(named)
            )
        except (ValidationError, ValueError) as error:
            raise ProjectError(f"{path} is not a file of estimates: {error}") from error
        if alignment.section_name != section.stem:
            raise ProjectError(
                f"{path} is not a file of estimates: it is of {alignment.section_name}"
            )
        if atlas is not None and of_file != atlas:
            raise ProjectError(
                f"{path} counts its planes in another atlas than the sections before it"
            )
        atlas = of_file
        files[section.stem] = data
        alignments.append(alignment)
    if atlas is None:
        raise ProjectError("The positions of this project have not been estimated")
    return files, alignments, atlas


def _review(project: Project) -> dict[str, Any] | None:
    try:
        review = _json(_review_file(project))
    except (OSError, ValueError):
        return None
    return review if isinstance(review, dict) else None


def _named(review: dict[str, Any] | None, mark: str) -> set[str]:
    stems = review.get(mark) if review is not None else None
    return {stem for stem in stems if isinstance(stem, str)} if isinstance(stems, list) else set()


def _answer(
    alignments: list[SliceAlignment], atlas: PositionAtlas, review: dict[str, Any] | None
) -> dict[str, Any]:
    edited = _named(review, "edited")
    accepted = _named(review, "accepted") | edited
    return {
        "sections": [
            {
                "section": alignment.section_name,
                "ap": alignment.ap_position,
                "angle_x": alignment.x_angle,
                "angle_y": alignment.y_angle,
                "angles_linked": alignment.linked,
                "region": alignment.region,
                "hemisphere": alignment.hemisphere,
                "tilt_model": alignment.tilt_model,
                "source": "edited" if alignment.section_name in edited else "estimated",
                "accepted": alignment.section_name in accepted,
            }
            for alignment in alignments
        ],
        "ap_range": [atlas.first_plane, atlas.last_plane],
        "angle_range": [-ANGLE_LIMIT_DEGREES, ANGLE_LIMIT_DEGREES],
        "reviewed": review is not None,
    }


def accepted_positions(project: Project) -> list[str]:
    """The sections whose position a review accepted, by the marks alone."""
    review = _review(project)
    accepted = _named(review, "accepted") | _named(review, "edited")
    return [
        section.stem
        for section in project.state.sections
        if section.stem in accepted
        and (state := section.steps.get("estimate")) is not None
        and state.status == "done"
    ]


def partial_regions(project: Project) -> dict[str, str]:
    """The region of each estimated section that shows less than its whole slice."""
    regions: dict[str, str] = {}
    for section in project.state.sections:
        try:
            region = _json(estimate_file(project, section.stem))["alignment"]["region"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if region in ("C", "NC"):
            regions[section.stem] = region
    return regions


def get_positions(project: Project) -> dict[str, Any]:
    """The position of every section that has one, in the order of the project.

    Returns:
        ``sections``, each with its plane ``ap``, its angles in degrees,
        whether its angles are those of all sections, the ``region`` of the
        slice it shows (``"A"`` all of it, ``"C"`` the cerebrum, ``"NC"`` all
        but the cerebrum), the hemisphere and
        tilt model its position is stated in, and whether it was
        ``"estimated"`` or ``"edited"`` and whether a review ``accepted``
        it; ``ap_range``, the first and last
        plane of the atlas the positions count that hold the brain;
        ``angle_range``; and ``reviewed``, whether positions were ever saved
        from a review.

    Raises:
        ProjectError: If there are no estimates, or they cannot be read.
    """
    _files, alignments, atlas = _read(project)
    return _answer(alignments, atlas, _review(project))


def set_positions(project: Project, positions: list[SectionPosition]) -> dict[str, Any]:
    """Write corrected positions and mark the estimates as reviewed.

    Sections not named keep their position. Every section named is marked
    as accepted, moved or not. A section whose position or
    angles change is marked as edited and loses what the estimator said of
    its own prediction, which no longer describes it. A section whose region
    alone changes keeps both. Only the files of the
    sections that change are written, each replaced whole, then the table
    of all positions; one line is added to the history of the project.

    Raises:
        ProjectError: If a section is named twice or has no estimate, or a
            position or an angle is out of range; nothing is written then.
    """
    files, alignments, atlas = _read(project)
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
    held_review = _review(project)
    edited = _named(held_review, "edited")
    accepted = _named(held_review, "accepted") | {position.section for position in positions}
    changed: list[SliceAlignment] = []
    for position in positions:
        alignment = by_stem[position.section]
        stated = (position.ap, position.angle_x, position.angle_y)
        held = (alignment.ap_position, alignment.x_angle, alignment.y_angle)
        moved = not all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(stated, held, strict=True))
        if moved:
            alignment.ap_position, alignment.x_angle, alignment.y_angle = stated
            alignment.anchoring_vectors = None
            alignment.uncertainty = None
            edited.add(position.section)
        stated_apart = (position.angles_linked, position.region)
        if moved or (alignment.linked, alignment.region) != stated_apart:
            alignment.linked, alignment.region = stated_apart
            changed.append(alignment)
    for alignment in changed:
        stem = alignment.section_name
        _write(estimate_file(project, stem), {**files[stem], "alignment": asdict(alignment)})
    try:
        table = _json(_table_file(project))
    except (OSError, ValueError):
        table = None
    if not isinstance(table, dict):
        table = {"positions_atlas": asdict(atlas)}
    _write(
        _table_file(project),
        {**table, "alignments": [asdict(alignment) for alignment in alignments]},
    )
    review = {
        "edited": sorted(edited),
        "accepted": sorted(accepted),
        "time": datetime.now(timezone.utc).isoformat(),
    }
    _write(_review_file(project), review)
    project.record("positions", sections=len(positions), edited=len(edited))
    return _answer(alignments, atlas, review)
