"""Cell counting pipeline step.

Reads the cells the detect step found in each section and the labels the
align step warped onto it, and writes two tables that
:mod:`belljar.io.count_tables` describes: ``count_results.csv``, the cells
and the area of every region of every section, and ``colocalization.csv``,
the cells that two channels of a section share.

Regions
-------
A cell belongs to the label under the centre of its box: the pixel whose
column and row are the coordinates of the centre rounded down. The cell, like
a pixel of that label, counts for the region of the label and for every
region above it in the atlas, so the count of a region is that of the regions
below it plus the cells on pixels labelled with the region itself. A section
has a row for every region with at least one pixel or one cell in it.

A cell on label 0 is outside the tissue: it counts for no region and is
reported in a row of its own. So is a cell whose centre is not on the image.
A centre that rounds down onto the last column or row is on the image; one at
the right or bottom edge or past it, or left of or above the first pixel, is
not.

Grid
----
Areas are counted in pixels of the image the cells were detected on. The
labels are brought to the width and height the prediction file states by
nearest-neighbour resampling before anything is counted.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from belljar.atlas.hierarchy import RegionHierarchy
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
from belljar.io.formats import section_stem
from belljar.pipeline.base import PipelineStep
from belljar.pipeline.params import CountParams, CountProjectParams, expect
from belljar.registration.preprocessing import resize_nearest_neighbor
from belljar.types import DetectionResult, StepResult

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    from belljar.pipeline.params import ColocalizationMethod, ProjectStepParams
    from belljar.pipeline.progress import Progress
    from belljar.pipeline.project_run import ProjectRun

logger = logging.getLogger(__name__)

COUNT_RESULTS_NAME = "count_results.csv"
COLOCALIZATION_NAME = "colocalization.csv"

# Output prefixes written by the v1 detection and alignment scripts.
_SECTION_PREFIXES = ("Predictions_", "Annotation_")

_LABELS_LISTED = 10
_FAILURES_LISTED = 3


class SectionPairingError(ValueError):
    """A prediction or annotation file has no partner with the same stem."""


def _section_stem(path: Path) -> str:
    """Section key: prefix removed, then the stem every step names a section by.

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


def _files_by_stem(directory: Path, suffixes: tuple[str, ...], label: str) -> dict[str, Path]:
    by_stem: dict[str, Path] = {}
    for path in directory.iterdir():
        if path.suffix.lower() not in suffixes:
            continue
        stem = _section_stem(path)
        existing = by_stem.get(stem)
        if existing is not None:
            raise SectionPairingError(
                f"Duplicate {label} files for section '{stem}': {existing.name} and {path.name}"
            )
        by_stem[stem] = path
    return by_stem


def pair_section_files(
    predictions_dir: Path, annotations_dir: Path
) -> list[tuple[str, Path, Path]]:
    """Match prediction pickles to annotation files by section stem.

    Returns (stem, prediction_path, annotation_path) tuples sorted by stem.

    Raises:
        SectionPairingError: if any file on either side has no partner; the
            message names every unmatched stem.
    """
    predictions = _files_by_stem(predictions_dir, (".pkl",), "prediction")
    annotations = _files_by_stem(annotations_dir, (".pkl", ".npy"), "annotation")

    only_predictions = sorted(set(predictions) - set(annotations))
    only_annotations = sorted(set(annotations) - set(predictions))
    if only_predictions or only_annotations:
        lines = ["Could not pair every section file:"]
        if only_predictions:
            lines.append(
                "  prediction files with no annotation: " + ", ".join(only_predictions)
            )
        if only_annotations:
            lines.append(
                "  annotation files with no prediction: " + ", ".join(only_annotations)
            )
        raise SectionPairingError("\n".join(lines))

    return [(stem, predictions[stem], annotations[stem]) for stem in sorted(predictions)]


def load_annotation(path: Path) -> NDArray:
    """Read the labels of a section from its annotation file.

    Args:
        path: ``Annotation_<section>.npy`` as the align step writes it, or
            ``Annotation_<section>.pkl`` as the desktop app does. A pickle
            runs code when it is read, so only a file the app wrote belongs
            here.

    Returns:
        One atlas structure id per pixel.
    """
    if path.suffix.lower() == ".npy":
        return np.load(str(path))
    with open(path, "rb") as f:
        return pickle.load(f)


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
            from the root down, each with a row per channel, then the cells
            outside the tissue.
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
) -> SectionCounts:
    """Count the cells of every channel of a section in the regions of its labels.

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

    Returns:
        The rows of the section and what was left out of them.

    Raises:
        ValueError: If there is no channel, or the channels state images of
            different sizes.
    """
    sizes = {(detection.image_width, detection.image_height) for detection in detections}
    if len(sizes) != 1:
        stated = ", ".join(f"{width}x{height}" for width, height in sorted(sizes)) or "none"
        raise ValueError(f"the channels do not state one image size: {stated}")
    labels = resize_nearest_neighbor(annotation, next(iter(sizes)))

    present, pixels = np.unique(labels, return_counts=True)
    area = _rolled_up(dict(zip(present.tolist(), pixels.tolist(), strict=True)), hierarchy)
    boxes = [as_boxes(detection.boxes) for detection in detections]
    cells = [_rolled_up(_cells_per_label(channel, labels), hierarchy) for channel in boxes]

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
            channel=channel,
            count=tally.regions.get(region.region_id, 0),
            area_px=area.regions.get(region.region_id, 0),
            area_um2=area.regions.get(region.region_id, 0) * square_um,
        )
        for region in hierarchy.regions.values()
        if region.region_id in area.regions
        or any(region.region_id in tally.regions for tally in cells)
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
            channel=channel,
            count=tally.outside,
            area_px=area.outside,
            area_um2=area.outside * square_um,
        )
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
    unnamed_cells = sum(sum(tally.unnamed.values()) for tally in cells)
    outside = sum(tally.outside for tally in cells)
    return SectionCounts(
        rows=tuple(rows),
        colocalization=tuple(shared),
        assigned=sum(len(channel) for channel in boxes) - outside - unnamed_cells,
        outside=outside,
        unnamed_labels=tuple(sorted(set(area.unnamed).union(*(tally.unnamed for tally in cells)))),
        unnamed_cells=unnamed_cells,
        unnamed_pixels=sum(area.unnamed.values()),
    )


def _cells_per_label(boxes: NDArray[np.float64], labels: NDArray) -> dict[int, int]:
    """Label under the centre of each box -> cells.

    A centre that is not on the image, as the module tells it, is on label 0.
    """
    centres = np.floor((boxes[:, :2] + boxes[:, 2:]) / 2.0)
    columns, rows = centres[:, 0], centres[:, 1]
    on_image = (columns >= 0) & (columns < labels.shape[1]) & (rows >= 0) & (rows < labels.shape[0])
    under = labels[rows[on_image].astype(np.intp), columns[on_image].astype(np.intp)]
    present, cells = np.unique(under, return_counts=True)
    per_label = dict(zip(present.tolist(), cells.tolist(), strict=True))
    off_image = int(len(boxes) - on_image.sum())
    if off_image:
        per_label[LOST_IN_WARP_ID] = per_label.get(LOST_IN_WARP_ID, 0) + off_image
    return per_label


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


def _unnamed_warning(section: str, counts: SectionCounts) -> str:
    listed = ", ".join(str(label) for label in counts.unnamed_labels[:_LABELS_LISTED])
    more = len(counts.unnamed_labels) - _LABELS_LISTED
    return (
        f"{section}: {counts.unnamed_cells} cells and {counts.unnamed_pixels} pixels are on "
        f"labels the atlas does not name and count for no region: {listed}"
        + (f" and {more} more" if more > 0 else "")
    )


class CountStep(PipelineStep[CountParams]):
    """Count detected cells per brain region."""

    @property
    def name(self) -> str:
        return "Count"

    def run(self, progress: Progress, params: CountParams) -> StepResult:
        output_dir = params.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            section_pairs = pair_section_files(params.predictions_dir, params.annotations_dir)
        except SectionPairingError as e:
            return StepResult(success=False, errors=[str(e)])

        if not section_pairs:
            return StepResult(success=False, errors=["No prediction files found"])

        hierarchy = RegionHierarchy(self.atlas_provider.structure_map, params.include_layers)
        warnings: list[str] = []
        failures: list[str] = []
        counted: list[SectionCounts] = []

        total = len(section_pairs)
        for i, (section_name, pred_path, ann_path) in enumerate(section_pairs):
            progress.raise_if_cancelled()
            progress.report(i, total, f"Counting {section_name}", section=section_name)

            try:
                with open(pred_path, "rb") as f:
                    predictions: list[DetectionResult] = pickle.load(f)
                counts = count_section(
                    section_name,
                    predictions,
                    load_annotation(ann_path),
                    hierarchy,
                    params.pixel_size_um,
                    params.colocalization_method,
                    params.colocalization_threshold_in_use,
                )
            except Exception as e:
                failures.append(f"{section_name}: {e}")
                warnings.append(f"Failed to count {section_name}: {e}")
                logger.exception("Counting failed for %s", section_name)
                continue
            counted.append(counts)
            if counts.unnamed_labels:
                warnings.append(_unnamed_warning(section_name, counts))

        if not counted:
            more = len(failures) - _FAILURES_LISTED
            return StepResult(
                success=False,
                errors=[
                    "No section could be counted. "
                    + "; ".join(failures[:_FAILURES_LISTED])
                    + (f"; and {more} more" if more > 0 else "")
                ],
                warnings=warnings,
            )

        progress.raise_if_cancelled()
        progress.report(total, total, "Writing output")
        csv_path = output_dir / COUNT_RESULTS_NAME
        with (
            written_whole(csv_path) as count_part,
            written_whole(output_dir / COLOCALIZATION_NAME) as colocalization_part,
        ):
            write_count_table(count_part, (row for counts in counted for row in counts.rows))
            write_colocalization_table(
                colocalization_part, (row for counts in counted for row in counts.colocalization)
            )

        progress.report(total, total, "Done")

        return StepResult(
            success=True,
            output_path=str(csv_path),
            metrics={
                "sections_counted": len(counted),
                "total_detections_assigned": sum(counts.assigned for counts in counted),
                "detections_outside_tissue": sum(counts.outside for counts in counted),
            },
            warnings=warnings,
        )

    def run_in_project(
        self, progress: Progress, params: ProjectStepParams, run: ProjectRun
    ) -> StepResult:
        asked = expect(params, CountProjectParams)
        pixel_size_um = asked.pixel_size_um or run.project.state.settings.pixel_size_um
        if pixel_size_um is None:
            return run.cannot_run(
                None,
                "The project states no pixel size, and cells cannot be counted without.",
                "pixel_size_missing",
            )
        hierarchy = RegionHierarchy(self.atlas_provider.structure_map, asked.include_layers)
        warnings: list[str] = []
        failures: dict[str, str] = {}
        counted: dict[str, SectionCounts] = {}

        total = len(run.planned)
        for index, planned in enumerate(run.planned):
            progress.raise_if_cancelled()
            progress.report(index, total, f"Counting {planned.stem}", section=planned.stem)
            try:
                with open(planned.inputs["detections"], "rb") as f:
                    predictions: list[DetectionResult] = pickle.load(f)
                counts = count_section(
                    planned.stem,
                    predictions,
                    load_annotation(planned.inputs["annotation"]),
                    hierarchy,
                    pixel_size_um,
                    asked.colocalization_method,
                    asked.colocalization_threshold_in_use,
                )
            except Exception as e:
                failures[planned.stem] = f"The section could not be counted: {e}"
                warnings.append(f"Failed to count {planned.stem}: {e}")
                logger.exception("Counting failed for %s", planned.stem)
                continue
            counted[planned.stem] = counts
            if counts.unnamed_labels:
                warnings.append(_unnamed_warning(planned.stem, counts))

        if not counted:
            run.finish_together({}, failures)
            return run.result(
                success=False, errors=["No section could be counted."], warnings=warnings
            )

        progress.raise_if_cancelled()
        progress.report(total, total, "Writing output")
        output_dir = run.project.folder / "counts"
        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / COUNT_RESULTS_NAME
        with (
            written_whole(csv_path) as count_part,
            written_whole(output_dir / COLOCALIZATION_NAME) as colocalization_part,
        ):
            write_count_table(
                count_part, (row for counts in counted.values() for row in counts.rows)
            )
            write_colocalization_table(
                colocalization_part,
                (row for counts in counted.values() for row in counts.colocalization),
            )
        run.finish_together(
            {
                stem: {"assigned": counts.assigned, "outside": counts.outside}
                for stem, counts in counted.items()
            },
            failures,
        )
        progress.report(total, total, "Done")
        return run.result(output_path=csv_path, warnings=warnings)
