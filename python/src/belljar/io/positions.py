"""Where the sections of a project lie in the atlas, as estimated and as corrected by hand.

This module owns the ``estimates`` folder of a project. It holds one
``<stem>.json`` for each section, with its ``alignment`` and the
``positions_atlas`` its plane counts, which the align step reads;
``estimates.json``, the table of all of them; and ``review.json``, which
says which sections a review corrected and which it accepted, and when the
positions were last saved from one. A correction is written into the file
of its section, so that the next alignment of that section uses it, and so
is a position predicted again from the accepted ones.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from belljar.io.atomic import write_json
from belljar.io.painted_masks import painted_mask_path
from belljar.io.project import Project, ProjectError
from belljar.types import ADULT_POSITION_ATLAS, PositionAtlas, SliceAlignment

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence
    from pathlib import Path

ANGLE_LIMIT_DEGREES = 30.0
"""How far a cut may be tilted either way about either axis in a review."""

_ALIGNMENT = TypeAdapter(SliceAlignment)
_POSITION_ATLAS = TypeAdapter(PositionAtlas)


class SectionPosition(BaseModel):
    """The position of one section as a review states it.

    Attributes:
        section: Name of the section.
        ap: Position from front to back, in coronal planes of the atlas the
            positions of the project count.
        angle_x: Tilt of the cut about the x axis, in degrees.
        angle_y: Tilt of the cut about the y axis, in degrees.
        angles_linked: Whether the angles of the section are those of all
            sections.
        region: The part of the slice the section shows: ``"A"`` all of it,
            ``"C"`` the cerebrum, ``"NC"`` all but the cerebrum.
    """

    model_config = ConfigDict(extra="forbid")

    section: str
    ap: float = Field(allow_inf_nan=False)
    angle_x: float = Field(allow_inf_nan=False)
    angle_y: float = Field(allow_inf_nan=False)
    angles_linked: bool
    region: Literal["A", "C", "NC"]


def estimate_file(project: Project, stem: str) -> Path:
    """Return where the position of one section is kept."""
    return project.folder / "estimates" / f"{stem}.json"


def _table_file(project: Project) -> Path:
    return project.folder / "estimates" / "estimates.json"


def _review_file(project: Project) -> Path:
    return project.folder / "estimates" / "review.json"


def _json(path: Path) -> Any:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def _read(project: Project) -> tuple[list[SliceAlignment], PositionAtlas]:
    """Read the alignments of the estimated sections, in project order, and their atlas."""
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
        alignments.append(alignment)
    if atlas is None:
        raise ProjectError("The positions of this project have not been estimated")
    return alignments, atlas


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
    project: Project,
    alignments: list[SliceAlignment],
    atlas: PositionAtlas,
    review: dict[str, Any] | None,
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
                "masked": painted_mask_path(project, alignment.section_name).is_file(),
            }
            for alignment in alignments
        ],
        "ap_range": [atlas.first_plane, atlas.last_plane],
        "angle_range": [-ANGLE_LIMIT_DEGREES, ANGLE_LIMIT_DEGREES],
        "reviewed": review is not None,
    }


def edited_alignments(project: Project) -> dict[str, dict[str, Any]]:
    """Return the alignment of each section a review corrected or accepted, as its file holds it."""
    review = _review(project)
    held: dict[str, dict[str, Any]] = {}
    for stem in sorted(_named(review, "edited") | _named(review, "accepted")):
        try:
            alignment = _json(estimate_file(project, stem))["alignment"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if isinstance(alignment, dict):
            held[stem] = alignment
    return held


def write_estimates(
    project: Project,
    alignments: Sequence[Mapping[str, Any]],
    atlas: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
    *,
    only: Collection[str] | None = None,
    default: Callable[[Any], Any] | None = None,
) -> Path:
    """Write the file of each section and the table of all of them.

    A position that is not a number is written as NaN and read back as one.

    Args:
        project: The project.
        alignments: The alignment of every section that has one, as the
            fields of `belljar.types.SliceAlignment`.
        atlas: The atlas whose planes the positions count, as the fields of
            `belljar.types.PositionAtlas`.
        metadata: What the table says of how the positions were made; what
            the table in place says when None.
        only: The sections whose own file is written; all of them when
            None. The align step takes a section up again when its file
            changes, so a file that would hold what it holds is left alone.
        default: Converts a value JSON has no form for.

    Returns:
        The path of the table.
    """
    table_file = _table_file(project)
    if metadata is None:
        try:
            metadata = _json(table_file).get("metadata")
        except (OSError, ValueError, AttributeError):
            metadata = None
    for alignment in alignments:
        stem = alignment["section_name"]
        if only is None or stem in only:
            write_json(
                estimate_file(project, stem),
                {"alignment": alignment, "positions_atlas": atlas},
                default=default,
                allow_nan=True,
            )
    return write_estimates_table(table_file, alignments, atlas, metadata, default=default)


def write_estimates_table(
    table_file: Path,
    alignments: Sequence[Mapping[str, Any]],
    atlas: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
    *,
    default: Callable[[Any], Any] | None = None,
) -> Path:
    """Write the table of the positions of a set of sections, as ``estimates.json`` holds it.

    A position that is not a number is written as NaN and read back as one.

    Args:
        table_file: Where the table goes; its directory is made when it is
            not there.
        alignments: The alignment of every section that has one, as the
            fields of `belljar.types.SliceAlignment`.
        atlas: The atlas whose planes the positions count, as the fields of
            `belljar.types.PositionAtlas`.
        metadata: What the table says of how the positions were made; left
            out when None.
        default: Converts a value JSON has no form for.

    Returns:
        ``table_file``.
    """
    table_file.parent.mkdir(parents=True, exist_ok=True)
    table = {"alignments": list(alignments), "positions_atlas": atlas}
    if metadata is not None:
        table["metadata"] = metadata
    write_json(table_file, table, default=default, allow_nan=True)
    return table_file


def accepted_positions(project: Project) -> list[str]:
    """Return the sections whose position a review accepted, by the marks alone."""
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
    """Return the region of each estimated section that shows less than its whole slice."""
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
    """Return the position of every section that has one, in the order of the project.

    Returns:
        ``sections``, each with its plane ``ap``, its angles in degrees,
        whether its angles are those of all sections, the ``region`` of the
        slice it shows (``"A"`` all of it, ``"C"`` the cerebrum, ``"NC"`` all
        but the cerebrum), the hemisphere and
        tilt model its position is stated in, and whether it was
        ``"estimated"`` or ``"edited"``, whether a review ``accepted``
        it and whether it is ``masked``, a painted mask being saved for it;
        ``ap_range``, the first and last
        plane of the atlas the positions count that hold the brain;
        ``angle_range``; and ``reviewed``, whether positions were ever saved
        from a review.

    Raises:
        ProjectError: If there are no estimates, or they cannot be read.
    """
    alignments, atlas = _read(project)
    return _answer(project, alignments, atlas, _review(project))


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
    alignments, atlas = _read(project)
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
    write_estimates(
        project,
        [asdict(alignment) for alignment in alignments],
        asdict(atlas),
        only={alignment.section_name for alignment in changed},
    )
    review = {
        "edited": sorted(edited),
        "accepted": sorted(accepted),
        "time": datetime.now(timezone.utc).isoformat(),
    }
    write_json(_review_file(project), review)
    project.record("positions", sections=len(positions), edited=len(edited))
    return _answer(project, alignments, atlas, review)


def repredict_positions(project: Project) -> dict[str, Any]:
    """Move the sections no review accepted onto the trend of those one did.

    The trend is that of `belljar.estimation.position_trend.positions_on_trend`
    over the accepted sections, each at its place among the estimated
    sections in the order of the project. A section that is not accepted
    takes the position the trend gives its place, no less than a tenth of
    the section spacing of the project when one is set, and within the
    planes that hold the brain. Its angles, its region and its marks stay,
    and it loses what the estimator said of its own prediction. Accepted
    sections are left as they are, and nothing changes while fewer than two
    sections are accepted. Only the files of the sections that move are
    written, then the table of all positions; one line is added to the
    history of the project when a section moved.

    Returns:
        What `get_positions` returns, and ``repredicted``, the sections that
        moved, in the order of the project.

    Raises:
        ProjectError: If there are no estimates, or they cannot be read.
    """
    from belljar.estimation.position_trend import positions_on_trend

    alignments, atlas = _read(project)
    review = _review(project)
    accepted = _named(review, "accepted") | _named(review, "edited")
    known = [place for place, held in enumerate(alignments) if held.section_name in accepted]
    wanted = [place for place in range(len(alignments)) if place not in known]
    moved: list[SliceAlignment] = []
    if len(known) >= 2:
        spacing = project.state.settings.section_spacing_um
        least = atlas.first_plane if spacing is None else max(atlas.first_plane, spacing // 10)
        predicted = positions_on_trend(
            known, [alignments[place].ap_position for place in known], wanted
        )
        for place, position in zip(wanted, predicted, strict=True):
            alignment = alignments[place]
            position = min(max(position, least), atlas.last_plane)
            if not math.isclose(position, alignment.ap_position, abs_tol=1e-9):
                alignment.ap_position = position
                alignment.anchoring_vectors = None
                alignment.uncertainty = None
                moved.append(alignment)
    if moved:
        write_estimates(
            project,
            [asdict(alignment) for alignment in alignments],
            asdict(atlas),
            only={alignment.section_name for alignment in moved},
        )
        project.record("positions", repredicted=len(moved))
    return {
        **_answer(project, alignments, atlas, review),
        "repredicted": [alignment.section_name for alignment in moved],
    }
