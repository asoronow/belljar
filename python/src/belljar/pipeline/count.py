"""Cell counting pipeline step.

Reads the cells the detect step found in each section and the labels the
align step warped onto it, and writes two tables that
`belljar.io.count_tables` describes: ``count_results.csv``, the cells
and the area of every region of every section, and ``colocalization.csv``,
the cells that two channels of a section share. `count_section` tells how a
section is counted, and `check_one_image` which labels and cells go together.

The cells of a section are read from ``<section>.json``, which
`belljar.io.detection_files` describes, and its labels from
``Annotation_<section>.tif``, which `belljar.io.label_files` describes, as a
person edited them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from belljar.atlas.hierarchy import RegionHierarchy, layer_parents
from belljar.atlas.source import LOST_IN_WARP_ID
from belljar.detection.colocalization import as_boxes, colocalized
from belljar.io.atomic import written_whole
from belljar.io.count_tables import (
    OUTSIDE_ACRONYM,
    OUTSIDE_ID,
    OUTSIDE_NAME,
    ColocalizationRow,
    CountRow,
    write_colocalization_table,
    write_count_table,
)
from belljar.io.detection_files import read_detections
from belljar.io.formats import section_stem
from belljar.io.label_edits import effective_label_pages
from belljar.io.label_files import (
    LEFT_SIDE,
    RIGHT_SIDE,
    UNKNOWN_SIDE,
    read_label_description,
    read_labels,
    read_sides,
)
from belljar.io.restricted_pickle import load_restricted
from belljar.pipeline.base import PipelineStep
from belljar.pipeline.params import CountParams
from belljar.pipeline.progress import StepError
from belljar.pipeline.project_run import detection_pixel_size
from belljar.pipeline.step_settings import count_options
from belljar.registration.preprocessing import nearest_index

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    from belljar.pipeline.params import ColocalizationMethod
    from belljar.pipeline.progress import Progress
    from belljar.pipeline.project_run import ProjectRun
    from belljar.types import DetectionResult, StepResult

logger = logging.getLogger(__name__)

COUNT_RESULTS_NAME = "count_results.csv"
COLOCALIZATION_NAME = "colocalization.csv"

# The prefixes the detection and alignment scripts of v1 give their output files.
_SECTION_PREFIXES = ("Predictions_", "Annotation_")

_LABELS_LISTED = 10

_SIDES = 4
_SIDE_NAMES = {UNKNOWN_SIDE: "unknown", LEFT_SIDE: "left", RIGHT_SIDE: "right"}
_SIDE_ORDER = (LEFT_SIDE, RIGHT_SIDE, UNKNOWN_SIDE)

_MIN_LABEL_SIDE = 16
# Pixels of the labels gone through at once where their areas are counted.
_BAND_PIXELS = 1 << 22


def output_stem(path: Path) -> str:
    """Return the section an output file is of: its name without the prefix, as a section stem.

    The v1 detector names output from the first dot of the image name while
    the v1 aligner names from the last, so the first-dot stem is the only key
    on which both agree.
    """
    name = path.name
    for prefix in _SECTION_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    return section_stem(path.with_name(name))


def load_annotation(path: Path) -> NDArray:
    """Read the labels of a section from its annotation file.

    A ``.pkl`` file is read through `belljar.io.restricted_pickle`, which
    runs nothing the file names and refuses a file that names anything but
    arrays.

    Args:
        path: ``Annotation_<section>.tif`` as the align step writes it,
            ``Annotation_<section>.npy`` as an earlier version did, or
            ``Annotation_<section>.pkl`` as the desktop app does.

    Returns:
        One atlas structure id per pixel.

    Raises:
        belljar.io.restricted_pickle.ForbiddenPickle: If a ``.pkl`` file
            names anything but an array; nothing it names has been run.
        ValueError: If the file does not hold an array.
        OSError: If the file cannot be read.
    """
    suffix = path.suffix.lower()
    if suffix == ".tif":
        return read_labels(path)
    if suffix == ".npy":
        return np.load(str(path), allow_pickle=False)
    held = load_restricted(path)
    if not isinstance(held, np.ndarray) or held.dtype == object:
        raise ValueError(f"{path.name} does not hold an array of structure ids")
    return held


def load_sides(path: Path) -> NDArray[np.uint8] | None:
    """Return the side of the atlas each pixel of the labels of a section maps to.

    Args:
        path: The file the labels are read from.

    Returns:
        The sides, or None for a file that states none: an array file, and
        a label file of the structure ids alone.

    Raises:
        ValueError: If a label file does not hold what one holds.
    """
    return read_sides(path) if path.suffix.lower() == ".tif" else None


def check_one_image(
    predictions: Path,
    detections: Sequence[DetectionResult],
    annotations: Path,
    annotation: NDArray,
) -> None:
    """Check that the labels and the cells of a section are of one image.

    The size of the image of the cells is held against the one a label file
    states for the image it was made for, and the labels themselves against
    that stated size; labels whose file states none, as the files of
    earlier versions do not, are held against the image of the cells. Two
    sizes are of one image as `one_image` tells it.

    Args:
        predictions: The file the cells were read from.
        detections: The cells of each channel.
        annotations: The file the labels were read from.
        annotation: The labels.

    Raises:
        ValueError: If the labels are no image of at least 16 pixels a
            side, or the labels, the image a label file states and the
            image of the cells are not of one image. Channels that do not
            state one image size are left to `count_section`.
    """
    if annotation.ndim != 2 or min(annotation.shape) < _MIN_LABEL_SIDE:
        raise ValueError(
            f"{annotations.name} holds an array of shape {annotation.shape}, where the labels "
            f"of a section, at least {_MIN_LABEL_SIDE} pixels a side, are expected"
        )
    sizes = {(detection.image_width, detection.image_height) for detection in detections}
    if len(sizes) != 1:
        return
    image = next(iter(sizes))
    rows, columns = annotation.shape
    described = (
        read_label_description(annotations) if annotations.suffix.lower() == ".tif" else None
    )
    if described is None:
        made_for = (columns, rows)
        of_labels = f"is {columns} by {rows} pixels"
    else:
        made_for = (described.source_width, described.source_height)
        of_labels = f"was made for an image of {made_for[0]} by {made_for[1]} pixels"
        if not one_image((columns, rows), made_for):
            raise ValueError(
                f"{annotations.name} holds labels of {columns} by {rows} pixels and {of_labels}, "
                "which is of another shape"
            )
    if not one_image(made_for, image):
        raise ValueError(
            f"{annotations.name} {of_labels} and {predictions.name} holds the cells of an "
            f"image of {image[0]} by {image[1]}, which is of another shape: they are not of the "
            "same image"
        )


def one_image(one: tuple[int, int], other: tuple[int, int]) -> bool:
    """Tell whether two sizes, each a width and a height, are one image at two scales.

    The smaller is the larger at a scale ``f`` when each of its sides is
    less than a pixel from the scaled side, as rounding or cutting off the
    fraction leaves it: ``|w - W * f| < 1`` and
    ``|h - H * f| < 1`` for one ``f``, which holds when the ranges of ``f``
    the two sides allow overlap.
    """
    (w, h), (W, H) = sorted((one, other), key=lambda size: size[0] * size[1])  # noqa: N806
    return (w - 1) * H < (h + 1) * W and (h - 1) * W < (w + 1) * H


@dataclass
class _Tally:
    """Pixels or cells per region, each region holding those of the regions below it.

    Attributes:
        regions: Region id -> number, for the regions of the hierarchy.
        outside: Number on label 0.
        unnamed: Label -> number, for the labels the atlas does not name.
    """

    regions: dict[int, int] = field(default_factory=dict)
    outside: int = 0
    unnamed: dict[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class SectionCounts:
    """What was counted in one section.

    Attributes:
        rows: The rows of the section for ``count_results.csv``: the regions
            from the root down, each with a row per hemisphere and channel,
            then the cells outside the tissue.
        colocalization: The rows of the section for ``colocalization.csv``.
        assigned: Cells that count for a region, over all channels.
        outside: Cells outside the tissue, over all channels.
        unnamed_labels: Labels of the section that the atlas does not name.
        unnamed_cells: Cells on those labels, which count for no region.
        unnamed_pixels: Pixels of those labels, which are in no area.
    """

    rows: tuple[CountRow, ...]
    colocalization: tuple[ColocalizationRow, ...]
    assigned: int
    outside: int
    unnamed_labels: tuple[int, ...]
    unnamed_cells: int
    unnamed_pixels: int


def count_section(
    section: str,
    detections: Sequence[DetectionResult],
    annotation: NDArray,
    hierarchy: RegionHierarchy,
    pixel_size_um: float,
    colocalization_method: ColocalizationMethod,
    colocalization_threshold: float | None,
    sides: NDArray[np.uint8] | None = None,
) -> SectionCounts:
    """Count the cells of every channel of a section in the regions of its labels.

    **Regions.** A cell belongs to the label under the centre of its box:
    the pixel whose column and row are the coordinates of the centre rounded
    down. The cell, like a pixel of that label, counts for the region of the
    label and for every region above it in the atlas, so the count of a
    region is that of the regions below it plus the cells on pixels labelled
    with the region itself. A section has a row for every region with at
    least one pixel or one cell in it.

    A cell on label 0 is outside the tissue: it counts for no region and is
    reported in a row of its own. So is a cell whose centre is not on the
    image. A centre that rounds down onto the last column or row is on the
    image; one at the right or bottom edge or past it, or left of or above
    the first pixel, is not.

    **Grid.** Areas are counted in pixels of the image the cells were
    detected on. The labels may be made on a smaller copy of that image, so
    a pixel of the image has the label of the pixel of the labels its centre
    falls in: with a pixel ``i`` reaching from ``i`` to ``i + 1`` and its
    centre at ``i + 0.5``, column ``i`` of an image ``W`` wide reads column
    ``floor((i + 0.5) * w / W)`` of labels ``w`` wide, and rows likewise.
    The cell is looked up by the pixel its centre is on, and the area of a
    label is the number of image pixels that read it; the labels are never
    laid out at the size of the image.

    **Hemispheres.** With ``sides``, the cells and the area of a region are
    counted for each side apart, a pixel of the image reading the side as it
    reads the label, and the sides of a region add up to what the region
    holds. Labels that state no sides, as the files of earlier versions do
    not, and a cell that is not on the image, are of the side ``unknown``.

    Args:
        section: Name of the section.
        detections: The cells of each channel, in the order the prediction
            file lists the channels.
        annotation: One atlas structure id per pixel, on a grid that covers
            the image the cells were detected on.
        hierarchy: The regions to report, and the region of each label.
        pixel_size_um: Size of a pixel of the detection image in micrometres.
        colocalization_method: The rule by which cells of two channels are
            the same cell.
        colocalization_threshold: The threshold of that rule; None for a
            rule without one.
        sides: The side of the atlas each pixel of ``annotation`` maps to,
            as `belljar.io.label_files` names the sides; None for
            labels that state none.

    Returns:
        The rows of the section and what was left out of them.

    Raises:
        ValueError: If there is no channel, the channels state images of
            different sizes, or the labels or the sides are not what the
            arguments tell.
    """
    sizes = {(detection.image_width, detection.image_height) for detection in detections}
    if len(sizes) != 1:
        stated = ", ".join(f"{width}x{height}" for width, height in sorted(sizes)) or "none"
        raise ValueError(f"the channels do not state one image size: {stated}")
    if annotation.ndim != 2 or annotation.dtype.kind not in "ui":
        raise ValueError(
            f"the labels are an array of {annotation.dtype} with shape {annotation.shape}, "
            "where one whole number per pixel is expected"
        )
    if sides is not None and (sides.shape != annotation.shape or sides.dtype != np.uint8):
        raise ValueError(
            f"the sides are an array of {sides.dtype} with shape {sides.shape}, where one "
            f"unsigned byte for each of the {annotation.shape} labels is expected"
        )
    width, height = next(iter(sizes))
    row_read = nearest_index(height, annotation.shape[0])
    column_read = nearest_index(width, annotation.shape[1])

    area = {
        side: _rolled_up(per_label, hierarchy)
        for side, per_label in _pixels_per_label(annotation, sides, row_read, column_read).items()
    }
    boxes = [as_boxes(detection.boxes) for detection in detections]
    cells = [
        {
            side: _rolled_up(per_label, hierarchy)
            for side, per_label in _cells_per_label(
                channel, annotation, sides, row_read, column_read
            ).items()
        }
        for channel in boxes
    ]
    tallies = [*area.values(), *(tally for channel in cells for tally in channel.values())]
    always = () if sides is None else (LEFT_SIDE, RIGHT_SIDE)
    nothing = _Tally()

    def sides_of(holds: Callable[[_Tally], bool]) -> list[int]:
        """Return the sides a region has rows of: both of the atlas, and any other it holds."""
        found = {side for side, tally in area.items() if holds(tally)}
        for channel in cells:
            found.update(side for side, tally in channel.items() if holds(tally))
        if sides is None:
            found.add(UNKNOWN_SIDE)
        return sorted(found.union(always), key=_SIDE_ORDER.index)

    square_um = pixel_size_um**2
    rows = [
        CountRow(
            section=section,
            region_id=region.region_id,
            acronym=region.acronym,
            name=region.name,
            parent_acronym=region.parent_acronym,
            depth=region.depth,
            is_leaf=region.is_leaf,
            hemisphere=_SIDE_NAMES[side],
            channel=channel,
            count=tally.get(side, nothing).regions.get(region.region_id, 0),
            area_px=area.get(side, nothing).regions.get(region.region_id, 0),
            area_um2=area.get(side, nothing).regions.get(region.region_id, 0) * square_um,
        )
        for region in hierarchy.regions.values()
        if any(region.region_id in tally.regions for tally in tallies)
        for side in sides_of(lambda tally, region=region: bool(tally.regions.get(region.region_id)))
        for channel, tally in enumerate(cells)
    ]
    rows += [
        CountRow(
            section=section,
            region_id=OUTSIDE_ID,
            acronym=OUTSIDE_ACRONYM,
            name=OUTSIDE_NAME,
            parent_acronym="",
            depth=None,
            is_leaf=None,
            hemisphere=_SIDE_NAMES[side],
            channel=channel,
            count=tally.get(side, nothing).outside,
            area_px=area.get(side, nothing).outside,
            area_um2=area.get(side, nothing).outside * square_um,
        )
        for side in sides_of(lambda tally: bool(tally.outside))
        for channel, tally in enumerate(cells)
    ]
    shared = [
        ColocalizationRow(
            section=section,
            channel_a=a,
            channel_b=b,
            method=colocalization_method,
            threshold=colocalization_threshold,
            count_a=len(boxes[a]),
            count_b=len(boxes[b]),
            colocalized=int(
                colocalized(
                    boxes[a],
                    boxes[b],
                    colocalization_method,
                    colocalization_threshold,
                    pixel_size_um,
                ).sum()
            ),
        )
        for a in range(len(boxes))
        for b in range(len(boxes))
        if a != b
    ]
    of_cells = [tally for channel in cells for tally in channel.values()]
    unnamed_cells = sum(sum(tally.unnamed.values()) for tally in of_cells)
    outside = sum(tally.outside for tally in of_cells)
    return SectionCounts(
        rows=tuple(rows),
        colocalization=tuple(shared),
        assigned=sum(len(channel) for channel in boxes) - outside - unnamed_cells,
        outside=outside,
        unnamed_labels=tuple(sorted(set().union(*(tally.unnamed for tally in tallies)))),
        unnamed_cells=unnamed_cells,
        unnamed_pixels=sum(sum(tally.unnamed.values()) for tally in area.values()),
    )


def _pixels_per_label(
    labels: NDArray,
    sides: NDArray[np.uint8] | None,
    row_read: NDArray[np.intp],
    column_read: NDArray[np.intp],
) -> dict[int, dict[int, int]]:
    """Count the pixels of the image that read each label, by side.

    A pixel of the labels is read by as many pixels of the image as rows of
    the image read its row times columns that read its column. The labels
    are gone through a band of rows at a time, so that nothing of the size
    of the image, and little beside the labels themselves, is held.
    """
    row_reads = np.bincount(row_read, minlength=labels.shape[0])
    column_reads = np.bincount(column_read, minlength=labels.shape[1]).astype(np.float64)
    per_side: dict[int, dict[int, int]] = {}
    band = max(1, _BAND_PIXELS // labels.shape[1])
    for top in range(0, labels.shape[0], band):
        placed = _with_sides(
            labels[top : top + band], None if sides is None else sides[top : top + band]
        )
        present, position = np.unique(placed, return_inverse=True)
        reads = np.outer(row_reads[top : top + band], column_reads)
        # Sums of whole numbers below 2**53, which a float holds exactly.
        pixels = np.bincount(position.ravel(), weights=reads.ravel(), minlength=len(present))
        for key, number in zip(present.tolist(), pixels.tolist(), strict=True):
            if number:
                per_label = per_side.setdefault(key % _SIDES, {})
                per_label[key // _SIDES] = per_label.get(key // _SIDES, 0) + int(number)
    return per_side


def _with_sides(labels: NDArray, sides: NDArray[np.uint8] | None) -> NDArray[np.int64]:
    """Return each label and its side as one number: the label times ``_SIDES``, plus the side."""
    placed = labels.astype(np.int64) * _SIDES
    return placed if sides is None else placed + sides


def _cells_per_label(
    boxes: NDArray[np.float64],
    labels: NDArray,
    sides: NDArray[np.uint8] | None,
    row_read: NDArray[np.intp],
    column_read: NDArray[np.intp],
) -> dict[int, dict[int, int]]:
    """Count the cells whose centre is on each label, by side.

    A centre that is not on the image, as `count_section` tells it, is on label 0
    and of no known side.
    """
    centres = np.floor((boxes[:, :2] + boxes[:, 2:]) / 2.0)
    columns, rows = centres[:, 0], centres[:, 1]
    on_image = (columns >= 0) & (columns < len(column_read)) & (rows >= 0) & (rows < len(row_read))
    at = (
        row_read[rows[on_image].astype(np.intp)],
        column_read[columns[on_image].astype(np.intp)],
    )
    present, cells = np.unique(
        _with_sides(labels[at], None if sides is None else sides[at]), return_counts=True
    )
    per_side: dict[int, dict[int, int]] = {}
    for key, number in zip(present.tolist(), cells.tolist(), strict=True):
        per_side.setdefault(key % _SIDES, {})[key // _SIDES] = number
    off_image = int(len(boxes) - on_image.sum())
    if off_image:
        unknown = per_side.setdefault(UNKNOWN_SIDE, {})
        unknown[LOST_IN_WARP_ID] = unknown.get(LOST_IN_WARP_ID, 0) + off_image
    return per_side


def _rolled_up(per_label: Mapping[int, int], hierarchy: RegionHierarchy) -> _Tally:
    """Add the number of each label to its region and to every region above it."""
    tally = _Tally()
    for label, number in per_label.items():
        region = hierarchy.region_of_label(label)
        if label == LOST_IN_WARP_ID:
            tally.outside += number
        elif region is None:
            tally.unnamed[label] = number
        else:
            for region_id in region.path:
                tally.regions[region_id] = tally.regions.get(region_id, 0) + number
    return tally


def unnamed_warning(section: str, counts: SectionCounts) -> str:
    """Say how much of a section is on labels the atlas does not name."""
    listed = ", ".join(str(label) for label in counts.unnamed_labels[:_LABELS_LISTED])
    more = len(counts.unnamed_labels) - _LABELS_LISTED
    return (
        f"{section}: {counts.unnamed_cells} cells and {counts.unnamed_pixels} pixels are on "
        f"labels the atlas does not name and count for no region: {listed}"
        + (f" and {more} more" if more > 0 else "")
    )


def write_count_tables(output_dir: Path, counted: Sequence[SectionCounts]) -> Path:
    """Write ``count_results.csv`` and ``colocalization.csv`` of counted sections, both or neither.

    Args:
        output_dir: Where the tables are written; it exists.
        counted: The counts of the sections, in the order of their rows.

    Returns:
        The path of ``count_results.csv``.
    """
    csv_path = output_dir / COUNT_RESULTS_NAME
    with (
        written_whole(csv_path) as count_part,
        written_whole(output_dir / COLOCALIZATION_NAME) as colocalization_part,
    ):
        write_count_table(count_part, (row for counts in counted for row in counts.rows))
        write_colocalization_table(
            colocalization_part, (row for counts in counted for row in counts.colocalization)
        )
    return csv_path


class CountStep(PipelineStep[CountParams]):
    """Count detected cells per brain region."""

    def run_sections(self, progress: Progress, params: CountParams, run: ProjectRun) -> StepResult:
        """Count the planned sections and write the two tables of all of them together.

        The labels of a section are read as a person edited them. A section
        that cannot be counted, or whose labels and cells are not of one
        image, is marked failed and named in a warning, and the others go
        on.

        Raises:
            StepError: If the project states no pixel size for a section.
        """
        by_stem = {section.stem: section for section in run.project.state.sections}
        sizes = {
            planned.stem: detection_pixel_size(
                run.project, by_stem[planned.stem], params.pixel_size_um
            )
            for planned in run.planned
        }
        pixel_sizes = {stem: size for stem, size in sizes.items() if size is not None}
        if len(pixel_sizes) < len(sizes):
            raise StepError(
                "The project states no pixel size, and cells cannot be counted without.",
                "pixel_size_missing",
            )
        options = count_options(run.project, params)
        hierarchy = RegionHierarchy(self.atlas_provider.structure_map, options.include_layers)
        parents_of_layers = partial(layer_parents, self.atlas_provider.structure_map)
        warnings: list[str] = []
        failures: dict[str, str] = {}
        counted: dict[str, SectionCounts] = {}

        total = len(run.planned)
        for index, planned in enumerate(run.planned):
            progress.raise_if_cancelled()
            progress.report(index, total, f"Counting {planned.stem}", section=planned.stem)
            try:
                predictions = read_detections(planned.inputs["detections"])
                annotation, sides = effective_label_pages(
                    run.project, planned.stem, layer_parents=parents_of_layers
                )
                check_one_image(
                    planned.inputs["detections"],
                    predictions,
                    planned.inputs["annotation"],
                    annotation,
                )
                counts = count_section(
                    planned.stem,
                    predictions,
                    annotation,
                    hierarchy,
                    pixel_sizes[planned.stem],
                    options.colocalization_method,
                    options.colocalization_threshold_in_use,
                    sides,
                )
            except Exception as e:
                failures[planned.stem] = f"The section could not be counted: {e}"
                warnings.append(f"Failed to count {planned.stem}: {e}")
                logger.exception("Counting failed for %s", planned.stem)
                continue
            counted[planned.stem] = counts
            if counts.unnamed_labels:
                warnings.append(unnamed_warning(planned.stem, counts))

        if not counted:
            run.finish_together({}, failures)
            return run.result(
                success=False, errors=["No section could be counted."], warnings=warnings
            )

        progress.raise_if_cancelled()
        progress.report(total, total, "Writing output")
        output_dir = run.project.folder / "counts"
        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = write_count_tables(output_dir, list(counted.values()))
        run.finish_together(
            {
                stem: {"assigned": counts.assigned, "outside": counts.outside}
                for stem, counts in counted.items()
            },
            failures,
        )
        progress.report(total, total, "Done")
        return run.result(output_path=csv_path, warnings=warnings)
