"""Scores of an align run: every section of an output directory, and the run as a whole.

An align run is a directory of the files the align step writes for each of
its sections, which :mod:`belljar.pipeline.section_alignment` describes, or a
directory the desktop app wrote, which holds ``Annotation_<section>.pkl`` and
no report. :func:`evaluate_align` scores every section the directory holds
labels of and summarises the run, :func:`write_evaluation` writes the result
out, and :func:`format_evaluation` lays it out for a terminal.

Where the numbers of a section come from
----------------------------------------
The label-free measures are read from the report of the section when it has
one of the current layout, whose measures were taken inside the tissue
thresholded from the image. They are computed from the image and the labels
otherwise: for a run of the desktop app, for a report of an earlier layout,
when the caller asks for it, and whenever tissue masks are handed in, since
the measures of a report were taken inside another mask. The method, the
candidate, the seconds and whether the registration folds are known from a
report alone and are empty without one. Whether the position wants checking
follows from the measures of the row, wherever those came from.

Labels the desktop app wrote on another grid than the image are resampled
onto the image, as the count step resamples them, and the row says so under
``labels_resampled``: resampling moves boundaries by up to a pixel of the
coarser grid and empties the last rows and columns, which biases the measures
taken on boundaries. Labels the align step wrote are on the grid of the
image, and are refused when they are not.

Against hand-drawn labels
-------------------------
With a directory of hand-drawn labels, a section that has a file there is
scored against it as well: Dice and the 95th-percentile Hausdorff distance of
each structure in ``SCORED_STRUCTURES``, the distance between the layer
boundaries, the layer accuracy, and the jaggedness and waviness of the
registered boundaries. A section without a file there keeps its row with
those values empty and is named in the summary.

Files
-----
``sections.csv``
    One row per section scored, in the order of the names, with the columns
    of :attr:`AlignEvaluation.columns`. A value that could not be computed is
    an empty cell, and a boolean is ``true`` or ``false``.
``summary.json``
    :attr:`AlignEvaluation.summary`, as strict JSON.
``sections_compared.csv``
    The rows of the run compared with, when there is one.

Summary
-------
``schema``
    Version of this layout, ``SUMMARY_SCHEMA``.
``belljar_version``
    Version of the package that wrote the summary.
``align_dir``
    The directory scored.
``scored_against``
    ``images_dir``, ``ground_truth_dir`` and ``tissue_masks_dir`` as they
    were given, ``pixel_size_um``, ``recompute``, and ``measures_mask``: the
    mask the label-free measures of every row were taken inside,
    ``"tissue_reference_mask"`` or ``"tissue_masks"``.
``sections``
    ``scored``, the number of rows; ``measures_from_report`` and
    ``measures_from_pixels``, how many of them took their label-free
    measures from each; ``labels_resampled``, the names of those whose
    labels were resampled; ``with_ground_truth`` and ``without_ground_truth``,
    the number scored against hand-drawn labels and the names of those that
    had none, both null when no hand-drawn labels were given; and
    ``skipped``, the name of every section that could not be scored with the
    reason.
``flagged``
    The number of sections with ``check_folding``, with ``check_position``,
    and with either, as ``any``; and ``check_folding_unknown``, the number
    whose folding nothing states, which are not among the unflagged: a
    section without a report, and one the classical registration aligned.
``methods``
    The number of sections per registration method; a section without a
    report counts under ``"unknown"``.
``measures``
    Per numeric column other than those of single structures: ``n``, the
    number of sections that have the value, and their ``mean`` and
    ``median``.
``structures``
    Per structure, the same three numbers for ``dice``, ``hausdorff95_px``
    and ``hausdorff95_um``; null when no hand-drawn labels were given.
``comparison``
    Null unless the run was compared with another. Otherwise ``a``, the
    directory scored, and ``b``, the one compared with; ``sections_in_both``
    with their number ``n_in_both``; ``only_in_a`` and ``only_in_b``, the
    sections scored in one run alone; ``skipped_in_b``, the sections of
    ``b`` that could not be scored, with the reason; and ``measures``, per
    measure the outcome of
    :func:`belljar.evaluation.metrics.compare_paired` over the sections in
    both: ``n``, ``mean_a``, ``mean_b``, ``a_wins``, the sections on which
    the directory scored is the better of the two, ``p_value``, and
    ``difference_low`` and ``difference_high``, the bootstrap interval of
    the mean of ``a`` less ``b``; with ``higher_is_better``. The layer 4
    offset is compared by its distance from zero, as ``abs_l4_offset``.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import tifffile

import belljar
from belljar.evaluation.measures import SectionMeasures, section_measures, tissue_reference_mask
from belljar.evaluation.metrics import (
    BRAIN_OUTLINE,
    compare_paired,
    dice_per_structure,
    hausdorff95_per_structure,
    jaggedness,
    layer_accuracy,
    layer_boundary_distances,
    mean_dice,
    mean_layer_dice,
    waviness,
)
from belljar.evaluation.structures import DICE_GROUP_ROOTS, LAYER_NAMES
from belljar.io.formats import is_tiff, list_images
from belljar.io.strict_json import strict
from belljar.pipeline.count import load_annotation
from belljar.pipeline.section_alignment import (
    MEASURES_MASK,
    REPORT_SCHEMA,
    SectionFiles,
    position_wants_checking,
    prepare_tissue,
    section_summary,
)
from belljar.registration.preprocessing import resize_nearest_neighbor

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    from belljar.evaluation.structures import StructureGroups
    from belljar.imaging.polarity import Polarity

    BoolImage = NDArray[np.bool_]
    LabelImage = NDArray[np.integer]

__all__ = [
    "GROUND_TRUTH_COLUMNS",
    "LABEL_FREE_MEASURES",
    "SCORED_STRUCTURES",
    "SECTION_COLUMNS",
    "SUMMARY_SCHEMA",
    "TISSUE_MASK_FILES",
    "AlignEvaluation",
    "evaluate_align",
    "format_evaluation",
    "structure_column",
    "write_evaluation",
]

SUMMARY_SCHEMA = 1
TISSUE_MASK_FILES = "tissue_masks"

LABEL_FREE_MEASURES: tuple[str, ...] = tuple(field.name for field in fields(SectionMeasures))
SCORED_STRUCTURES: tuple[str, ...] = (*DICE_GROUP_ROOTS, *LAYER_NAMES, BRAIN_OUTLINE)

_NOT_NUMBERS = (
    "section",
    "measures_from",
    "measures_mask",
    "labels_resampled",
    "method",
    "candidate",
    "check_folding",
    "check_position",
)
SECTION_COLUMNS: tuple[str, ...] = (*_NOT_NUMBERS, "seconds", *LABEL_FREE_MEASURES)

_PER_STRUCTURE = ("dice", "hausdorff95_px", "hausdorff95_um")
_ANNOTATION_PREFIX = "Annotation_"
# The one the align step writes first: of the files of a section, the first listed is scored.
_ANNOTATION_SUFFIXES = (".tif", ".npy", ".pkl")
_GROUND_TRUTH_SUFFIXES = (".npy", ".tif", ".tiff")
_TISSUE_MASK_SUFFIXES = (".npy", ".png", ".tif", ".tiff")


def structure_column(measure: str, structure: str) -> str:
    """Name of the column that holds a measure of one structure.

    Args:
        measure: ``"dice"``, ``"hausdorff95_px"`` or ``"hausdorff95_um"``.
        structure: Display name of the structure, one of ``SCORED_STRUCTURES``.

    Returns:
        The measure followed by the name in lower case, with every run of
        other characters than letters and digits as one underscore and
        apostrophes dropped: ``dice_ammons_horn``, ``dice_ctx_layer_2_3``.
    """
    words = "".join(
        character if character.isalnum() else " "
        for character in structure.lower().replace("'", "")
    )
    return "_".join([measure, *words.split()])


GROUND_TRUTH_COLUMNS: tuple[str, ...] = (
    "mean_dice",
    "mean_layer_dice",
    "layer_accuracy",
    "layer_boundary_median_px",
    "layer_boundary_median_um",
    "layer_boundary_within_50um",
    "jaggedness_px",
    "waviness_px",
    *(
        structure_column(measure, structure)
        for measure in _PER_STRUCTURE
        for structure in SCORED_STRUCTURES
    ),
)

_STRUCTURE_COLUMNS = frozenset(
    structure_column(measure, structure)
    for measure in _PER_STRUCTURE
    for structure in SCORED_STRUCTURES
)
_LOWER_IS_BETTER = frozenset(
    {
        "seconds",
        "layer_boundary_median_px",
        "layer_boundary_median_um",
        "jaggedness_px",
        "waviness_px",
    }
)


@dataclass(frozen=True, eq=False)
class AlignEvaluation:
    """The scores of an align run.

    Attributes:
        align_dir: The directory scored.
        columns: Names of the values of a row, in the order ``sections.csv``
            holds them: ``SECTION_COLUMNS``, followed by
            ``GROUND_TRUTH_COLUMNS`` when hand-drawn labels were given.
        rows: One per section scored, in the order of the names. A row has
            every column, with None for a value that could not be computed.
        skipped: Name of every section that could not be scored, with the
            reason.
        summary: The run as a whole, as the module describes it, of values
            strict JSON can hold.
        compared: The scores of the run this one was compared with, whose
            own ``summary`` holds no comparison; None when there is none.
    """

    align_dir: Path
    columns: tuple[str, ...]
    rows: list[dict[str, Any]]
    skipped: dict[str, str]
    summary: dict[str, Any]
    compared: AlignEvaluation | None = None


@dataclass(frozen=True, eq=False)
class _Against:
    """What the sections of a run are scored against, with the files of each directory listed."""

    groups: StructureGroups
    images_dir: Path | None
    ground_truth_dir: Path | None
    tissue_masks_dir: Path | None
    images: dict[str, Path]
    ground_truth: dict[str, list[Path]]
    tissue_masks: dict[str, list[Path]]
    pixel_size_um: float | None
    recompute: bool
    polarity: Polarity | str | None
    read_pickles: bool
    sections: frozenset[str] | None

    @property
    def columns(self) -> tuple[str, ...]:
        if self.ground_truth_dir is None:
            return SECTION_COLUMNS
        return (*SECTION_COLUMNS, *GROUND_TRUTH_COLUMNS)


def evaluate_align(
    align_dir: Path,
    groups: StructureGroups,
    *,
    images_dir: Path | None = None,
    ground_truth_dir: Path | None = None,
    tissue_masks_dir: Path | None = None,
    pixel_size_um: float | None = None,
    recompute: bool = False,
    polarity: Polarity | str | None = None,
    compare_dir: Path | None = None,
    read_pickles: bool = True,
    sections: Collection[str] | None = None,
) -> AlignEvaluation:
    """Score every section of an align run and summarise the run.

    A section that cannot be scored is left out of the rows and named among
    the skipped with the reason; the others are still scored.

    Args:
        align_dir: Output directory of an align run, or of the desktop app.
        groups: Structure id groups of the atlas the sections were aligned
            to.
        images_dir: Directory of the section images the run was given. It is
            read only for a section whose measures have to be computed, as
            the module tells; such a section is skipped without it.
        ground_truth_dir: Directory of hand-drawn labels, one file per
            section named ``<section>.npy``, ``.tif`` or ``.tiff``: integer
            structure ids on the grid of the section. A file of another
            shape, or one that holds no integer image, has its section
            skipped.
        tissue_masks_dir: Directory of tissue masks, one file per section
            named ``<section>.npy``, ``.png``, ``.tif`` or ``.tiff``, in
            which every pixel that is not zero is tissue. The label-free
            measures of every section are then computed inside its mask; a
            section without one, or with one of another shape, is skipped.
        pixel_size_um: Size of a pixel of the section images in micrometres.
            With it, the distances are given in micrometres beside pixels.
        recompute: Compute the label-free measures of every section from its
            image and labels, whatever its report holds.
        polarity: Polarity of the image of a section whose report states
            none, where the image has to be read; decided from the image
            when omitted. A section whose report states its polarity is read
            in that one.
        compare_dir: Another run of the same sections, scored against the
            same inputs and compared with this one measure by measure.
        read_pickles: Whether the ``.pkl`` annotation files of the desktop
            app are read. Such a file is read as an array and nothing else,
            through :mod:`belljar.io.restricted_pickle`, and one that names
            anything a pickle could run is skipped with that reason. A
            caller that scores a directory it expects no pickle in turns
            this off: no ``.pkl`` file of either directory is then opened,
            and a section that has only such a file is skipped with that
            reason.
        sections: Names of the sections to score. The other sections either
            directory holds are left out of the rows, the skipped and the
            summary, and none of their files is opened. Every section when
            omitted.

    Returns:
        The scores of the run, with those of ``compare_dir`` under
        ``compared``.

    Raises:
        NotADirectoryError: If one of the directories given is not there.
        ValueError: If ``align_dir`` or ``compare_dir`` holds the labels of
            no section, or of none of ``sections``, or ``pixel_size_um`` is
            not a finite number above zero.
    """
    if pixel_size_um is not None and not (math.isfinite(pixel_size_um) and pixel_size_um > 0):
        raise ValueError(
            f"the pixel size has to be a finite number above zero, got {pixel_size_um}"
        )
    for directory in (align_dir, images_dir, ground_truth_dir, tissue_masks_dir, compare_dir):
        if directory is not None and not directory.is_dir():
            raise NotADirectoryError(f"not a directory: {directory}")
    against = _Against(
        groups=groups,
        images_dir=images_dir,
        ground_truth_dir=ground_truth_dir,
        tissue_masks_dir=tissue_masks_dir,
        images=_images_by_section(images_dir),
        ground_truth=_files_by_section(ground_truth_dir, _GROUND_TRUTH_SUFFIXES),
        tissue_masks=_files_by_section(tissue_masks_dir, _TISSUE_MASK_SUFFIXES),
        pixel_size_um=pixel_size_um,
        recompute=recompute,
        polarity=polarity,
        read_pickles=read_pickles,
        sections=None if sections is None else frozenset(sections),
    )
    rows, skipped = _score_run(align_dir, against)
    summary = _summary(align_dir, rows, skipped, against)
    compared = None
    if compare_dir is not None:
        other_rows, other_skipped = _score_run(compare_dir, against)
        compared = AlignEvaluation(
            align_dir=compare_dir,
            columns=against.columns,
            rows=other_rows,
            skipped=other_skipped,
            summary=_summary(compare_dir, other_rows, other_skipped, against),
        )
        summary["comparison"] = _comparison(align_dir, rows, compared, against)
    return AlignEvaluation(
        align_dir=align_dir,
        columns=against.columns,
        rows=rows,
        skipped=skipped,
        summary=summary,
        compared=compared,
    )


def write_evaluation(evaluation: AlignEvaluation, output_dir: Path) -> list[Path]:
    """Write the scores of a run into a directory, which is made when it is not there.

    Args:
        evaluation: The scores.
        output_dir: Directory the files the module describes are written
            into.

    Returns:
        The files written: ``sections.csv``, ``summary.json`` and, for a run
        that was compared with another, ``sections_compared.csv``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    written = [output_dir / "sections.csv", output_dir / "summary.json"]
    _write_rows(written[0], evaluation.columns, evaluation.rows)
    written[1].write_text(
        json.dumps(evaluation.summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if evaluation.compared is not None:
        written.append(output_dir / "sections_compared.csv")
        _write_rows(written[2], evaluation.compared.columns, evaluation.compared.rows)
    return written


def format_evaluation(evaluation: AlignEvaluation) -> str:
    """Lay the scores of a run out for a terminal.

    Returns:
        A table with a line per section, the means of the run, the sections
        that want checking and those skipped, and for a run that was
        compared with another a line per measure both runs have a value of,
        those of single structures aside.
    """
    summary = evaluation.summary
    with_ground_truth = "mean_dice" in evaluation.columns
    shown = ["section", "method", "candidate", "outline", "coverage", "step", "l4_offset"]
    if with_ground_truth:
        shown += ["mean_dice", "layer_accuracy", "layer_boundary_median_px", "jaggedness_px"]
    shown += ["seconds"]
    table = [[*shown[:-1], "check", shown[-1]]]
    for row in evaluation.rows:
        checks = [name[6:] for name in ("check_folding", "check_position") if row[name]]
        cells = [_cell(row[column]) for column in shown]
        table.append([*cells[:-1], "+".join(checks) or "-", cells[-1]])
    lines = _aligned(table)

    sections = summary["sections"]
    lines.append("")
    lines.append(
        f"{sections['scored']} sections scored inside {summary['scored_against']['measures_mask']}"
        f": {sections['measures_from_report']} from their reports, "
        f"{sections['measures_from_pixels']} from their pixels"
    )
    means = [
        f"{column} {_cell(summary['measures'][column]['mean'])}"
        for column in shown
        if column in summary["measures"] and summary["measures"][column]["n"]
    ]
    if means:
        lines.append("means: " + ", ".join(means))
    flagged = summary["flagged"]
    lines.append(
        f"to check: {flagged['any']} ({flagged['check_folding']} for folding, "
        f"{flagged['check_position']} for position); folding not known for "
        f"{flagged['check_folding_unknown']}"
    )
    if sections["labels_resampled"]:
        lines.append(
            "labels resampled from another grid, which biases the measures on their "
            "boundaries: " + ", ".join(sections["labels_resampled"])
        )
    if sections["without_ground_truth"]:
        lines.append("no hand-drawn labels for: " + ", ".join(sections["without_ground_truth"]))
    for name, reason in evaluation.skipped.items():
        lines.append(f"skipped {name}: {reason}")

    comparison = summary["comparison"]
    if comparison is not None:
        lines.append("")
        lines.append(
            f"compared with {comparison['b']} on {comparison['n_in_both']} sections in both"
        )
        for side, directory in (("only_in_a", comparison["a"]), ("only_in_b", comparison["b"])):
            if comparison[side]:
                lines.append(f"only in {directory}: " + ", ".join(comparison[side]))
        for name, reason in comparison["skipped_in_b"].items():
            lines.append(f"skipped there {name}: {reason}")
        measured = [
            ["measure", "n", "mean", "mean compared", "better here", "p", "difference, 95%"]
        ]
        for name, outcome in comparison["measures"].items():
            if outcome["n"] and name not in _STRUCTURE_COLUMNS:
                interval = "-"
                if outcome["difference_low"] is not None:
                    low, high = _cell(outcome["difference_low"]), _cell(outcome["difference_high"])
                    interval = f"{low} to {high}"
                measured.append(
                    [
                        name,
                        str(outcome["n"]),
                        _cell(outcome["mean_a"]),
                        _cell(outcome["mean_b"]),
                        f"{outcome['a_wins']} of {outcome['n']}",
                        _cell(outcome["p_value"]),
                        interval,
                    ]
                )
        lines += _aligned(measured)
        if with_ground_truth:
            lines.append("the summary holds the comparison of every structure")
    return "\n".join(lines)


def _score_run(align_dir: Path, against: _Against) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Score the sections of one directory.

    Raises:
        ValueError: If the directory holds the labels of no section.
    """
    annotations: dict[str, list[Path]] = {}
    for path in sorted(align_dir.iterdir()):
        named = path.name.startswith(_ANNOTATION_PREFIX)
        if named and path.suffix.lower() in _ANNOTATION_SUFFIXES and path.is_file():
            annotations.setdefault(path.stem[len(_ANNOTATION_PREFIX) :], []).append(path)
    if not annotations:
        raise ValueError(
            f"{align_dir} holds the labels of no section: no file named "
            f"{_ANNOTATION_PREFIX}<section>.tif, .npy or .pkl"
        )
    if against.sections is not None:
        annotations = {name: annotations[name] for name in annotations if name in against.sections}
        if not annotations:
            raise ValueError(f"{align_dir} holds the labels of none of the sections asked for")
    rows: list[dict[str, Any]] = []
    skipped: dict[str, str] = {}
    for name in sorted(annotations):
        files = annotations[name]
        if not against.read_pickles:
            pickles = [path.name for path in files if path.suffix.lower() == ".pkl"]
            files = [path for path in files if path.name not in pickles]
            if not files:
                skipped[name] = f"{', '.join(pickles)} is a pickle, and pickles are not read here"
                continue
        files = _preferred(files)
        # Whatever is wrong with the files of one section, the others are still scored.
        try:
            rows.append(_score_section(name, files, align_dir, against))
        except (OSError, ValueError) as error:
            skipped[name] = str(error)
        except Exception as error:
            skipped[name] = f"{type(error).__name__}: {error}"
    return rows, skipped


def _score_section(
    name: str, annotations: list[Path], align_dir: Path, against: _Against
) -> dict[str, Any]:
    annotation = _only(annotations, "annotation file")
    row: dict[str, Any] = dict.fromkeys(against.columns)
    row["section"] = name

    report = _read_report(SectionFiles(align_dir, name).paths["Report"])
    if report is not None:
        known = section_summary(report)
        for column in ("method", "candidate", "check_folding", "check_position", "seconds"):
            row[column] = known[column]

    labels: LabelImage | None = None
    mask_file = None
    if against.tissue_masks_dir is not None:
        mask_file = _only(against.tissue_masks.get(name, []), "tissue mask")
    if report is not None and _is_current(report) and not against.recompute and mask_file is None:
        row["measures_from"] = "report"
        row["measures_mask"] = report["measures_mask"]
        row["labels_resampled"] = False
        for measure in LABEL_FREE_MEASURES:
            row[measure] = report["measures"][measure]
    else:
        stated = None if report is None else report.get("polarity", {}).get("polarity")
        polarity = stated or against.polarity
        tissue = prepare_tissue(_image_of(name, against), polarity).image
        labels, row["labels_resampled"] = _labels_on(annotation, tissue.shape)
        if mask_file is None:
            mask = tissue_reference_mask(tissue)
        else:
            mask = _tissue_mask(mask_file, tissue.shape)
        measures = section_measures(tissue, labels, mask, against.groups)
        row["measures_from"] = "pixels"
        row["measures_mask"] = MEASURES_MASK if mask_file is None else TISSUE_MASK_FILES
        row["check_position"] = position_wants_checking(measures)
        row.update(measures.to_dict())

    hand_drawn = against.ground_truth.get(name, [])
    if hand_drawn:
        if labels is None:
            labels = _label_image(load_annotation(annotation), annotation)
        reference = _hand_labels(_only(hand_drawn, "file of hand-drawn labels"), labels.shape)
        row.update(_against_hand_labels(labels, reference, against))
    return row


def _against_hand_labels(
    labels: LabelImage, reference: LabelImage, against: _Against
) -> dict[str, Any]:
    """The values of the ``GROUND_TRUTH_COLUMNS`` that can be computed for one section."""
    groups, pixel_size_um = against.groups, against.pixel_size_um
    dice = dice_per_structure(labels, reference, groups)
    distances = hausdorff95_per_structure(labels, reference, groups)
    scores: dict[str, Any] = {
        "mean_dice": mean_dice(dice),
        "mean_layer_dice": mean_layer_dice(dice),
        "layer_accuracy": layer_accuracy(labels, reference, groups),
        "jaggedness_px": jaggedness(labels, groups),
        "waviness_px": waviness(labels, groups),
    }
    # The distances are measured once, in micrometres when the pixel size is known, since the
    # share within 50 um is of single distances; a median scales with the pixel size.
    boundaries = layer_boundary_distances(labels, reference, groups, pixel_size_um).pooled
    if boundaries is not None:
        if pixel_size_um is None:
            scores["layer_boundary_median_px"] = boundaries.median
        else:
            scores["layer_boundary_median_px"] = boundaries.median / pixel_size_um
            scores["layer_boundary_median_um"] = boundaries.median
            scores["layer_boundary_within_50um"] = boundaries.within_50um
    for structure in SCORED_STRUCTURES:
        distance = distances[structure]
        scores[structure_column("dice", structure)] = dice[structure]
        scores[structure_column("hausdorff95_px", structure)] = distance
        if distance is not None and pixel_size_um is not None:
            scores[structure_column("hausdorff95_um", structure)] = distance * pixel_size_um
    return scores


def _summary(
    align_dir: Path, rows: list[dict[str, Any]], skipped: dict[str, str], against: _Against
) -> dict[str, Any]:
    with_ground_truth = against.ground_truth_dir is not None
    without_labels = [row["section"] for row in rows if row["section"] not in against.ground_truth]
    methods: dict[str, int] = {}
    for row in rows:
        method = row["method"] or "unknown"
        methods[method] = methods.get(method, 0) + 1
    numeric = [
        column
        for column in against.columns
        if column not in _NOT_NUMBERS and column not in _STRUCTURE_COLUMNS
    ]
    structures = None
    if with_ground_truth:
        structures = {
            structure: {
                measure: _stats([row[structure_column(measure, structure)] for row in rows])
                for measure in _PER_STRUCTURE
            }
            for structure in SCORED_STRUCTURES
        }
    return strict(
        {
            "schema": SUMMARY_SCHEMA,
            "belljar_version": belljar.__version__,
            "align_dir": str(align_dir),
            "scored_against": {
                "images_dir": _text(against.images_dir),
                "ground_truth_dir": _text(against.ground_truth_dir),
                "tissue_masks_dir": _text(against.tissue_masks_dir),
                "pixel_size_um": against.pixel_size_um,
                "recompute": against.recompute,
                "measures_mask": (
                    MEASURES_MASK if against.tissue_masks_dir is None else TISSUE_MASK_FILES
                ),
            },
            "sections": {
                "scored": len(rows),
                "measures_from_report": sum(row["measures_from"] == "report" for row in rows),
                "measures_from_pixels": sum(row["measures_from"] == "pixels" for row in rows),
                "labels_resampled": [row["section"] for row in rows if row["labels_resampled"]],
                "with_ground_truth": (
                    len(rows) - len(without_labels) if with_ground_truth else None
                ),
                "without_ground_truth": without_labels if with_ground_truth else None,
                "skipped": skipped,
            },
            "flagged": {
                "check_folding": sum(bool(row["check_folding"]) for row in rows),
                "check_folding_unknown": sum(row["check_folding"] is None for row in rows),
                "check_position": sum(bool(row["check_position"]) for row in rows),
                "any": sum(bool(row["check_folding"] or row["check_position"]) for row in rows),
            },
            "methods": methods,
            "measures": {column: _stats([row[column] for row in rows]) for column in numeric},
            "structures": structures,
            "comparison": None,
        }
    )


def _comparison(
    align_dir: Path, rows: list[dict[str, Any]], compared: AlignEvaluation, against: _Against
) -> dict[str, Any]:
    here = {row["section"]: row for row in rows}
    there = {row["section"]: row for row in compared.rows}
    in_both = sorted(set(here) & set(there))
    measures: dict[str, Any] = {}
    for column in against.columns:
        if column in _NOT_NUMBERS:
            continue
        first = [here[name][column] for name in in_both]
        second = [there[name][column] for name in in_both]
        measure = column
        higher_is_better = not (column in _LOWER_IS_BETTER or column.startswith("hausdorff95_"))
        if column == "l4_offset":
            measure, higher_is_better = "abs_l4_offset", False
            first, second = _distances_from_zero(first), _distances_from_zero(second)
        outcome = compare_paired(first, second, higher_is_better=higher_is_better)
        measures[measure] = {**outcome.to_dict(), "higher_is_better": higher_is_better}
    return strict(
        {
            "a": str(align_dir),
            "b": str(compared.align_dir),
            "sections_in_both": in_both,
            "n_in_both": len(in_both),
            "only_in_a": sorted(set(here) - set(there)),
            "only_in_b": sorted(set(there) - set(here)),
            "skipped_in_b": compared.skipped,
            "measures": measures,
        }
    )


def _distances_from_zero(values: Sequence[float | None]) -> list[float | None]:
    return [None if value is None else abs(value) for value in values]


def _stats(values: Sequence[float | None]) -> dict[str, float | int | None]:
    present = [float(value) for value in values if value is not None]
    if not present:
        return {"n": 0, "mean": None, "median": None}
    return {
        "n": len(present),
        "mean": statistics.fmean(present),
        "median": statistics.median(present),
    }


def _read_report(path: Path) -> dict[str, Any] | None:
    """The report of a section, or None when it has none.

    Raises:
        ValueError: If the file does not hold a JSON object.
    """
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError(f"{path.name} does not hold a report")
    return report


def _is_current(report: dict[str, Any]) -> bool:
    """Whether the measures of a report are the ones the align step takes now."""
    return report.get("schema") == REPORT_SCHEMA and report.get("measures_mask") == MEASURES_MASK


def _images_by_section(directory: Path | None) -> dict[str, Path]:
    """The image of each section as the align step finds it: by its stem, the first by name."""
    images: dict[str, Path] = {}
    if directory is not None:
        for image in list_images(directory):
            images.setdefault(image.stem, image)
    return images


def _files_by_section(directory: Path | None, suffixes: tuple[str, ...]) -> dict[str, list[Path]]:
    files: dict[str, list[Path]] = {}
    if directory is not None:
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in suffixes:
                files.setdefault(path.stem, []).append(path)
    return files


def _preferred(annotations: list[Path]) -> list[Path]:
    """The annotation files of a section of the extension listed first among them."""
    first = min(_ANNOTATION_SUFFIXES.index(path.suffix.lower()) for path in annotations)
    return [
        path for path in annotations if _ANNOTATION_SUFFIXES.index(path.suffix.lower()) == first
    ]


def _only(paths: list[Path], what: str) -> Path:
    """The one file of a section, or the reason there is not exactly one."""
    if not paths:
        raise ValueError(f"the section has no {what}")
    if len(paths) > 1:
        names = ", ".join(path.name for path in paths)
        raise ValueError(f"the section has more than one {what}: {names}")
    return paths[0]


def _image_of(name: str, against: _Against) -> Path:
    if against.images_dir is None:
        raise ValueError(
            "the measures of the section have to be computed from its image, and no directory "
            "of images was given"
        )
    image = against.images.get(name)
    if image is None:
        raise ValueError(f"no image named {name} in {against.images_dir}")
    return image


def _label_image(array: Any, path: Path) -> LabelImage:
    labels = np.asarray(array)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(
            f"{path.name} holds no label image: an array of {labels.dtype} with shape "
            f"{labels.shape}, where a 2-D array of integer structure ids is expected"
        )
    return labels


def _labels_on(annotation: Path, shape: tuple[int, ...]) -> tuple[LabelImage, bool]:
    """The labels of a section on the grid of its image, and whether they were resampled onto it."""
    labels = _label_image(load_annotation(annotation), annotation)
    if labels.shape == shape:
        return labels, False
    if annotation.suffix.lower() != ".pkl":
        raise ValueError(
            f"{annotation.name} has shape {labels.shape} but the image of the section has "
            f"shape {shape}"
        )
    return resize_nearest_neighbor(labels, (shape[1], shape[0])), True


def _hand_labels(path: Path, shape: tuple[int, ...]) -> LabelImage:
    stored = tifffile.imread(path) if is_tiff(path) else np.load(path)
    labels = _label_image(stored, path)
    if labels.shape != shape:
        raise ValueError(
            f"{path.name} has shape {labels.shape} but the labels of the section have shape {shape}"
        )
    return labels


def _tissue_mask(path: Path, shape: tuple[int, ...]) -> BoolImage:
    if path.suffix.lower() == ".npy":
        stored = np.load(path)
    elif is_tiff(path):
        stored = tifffile.imread(path)
    else:
        stored = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if stored is None:
            raise ValueError(f"{path.name} could not be decoded")
    mask = np.asarray(stored)
    if mask.shape != shape:
        raise ValueError(
            f"{path.name} has shape {mask.shape} but the image of the section has shape {shape}"
        )
    return mask != 0


def _write_rows(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_csv_cell(row[column]) for column in columns])


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool | np.bool_):
        return "true" if value else "false"
    if isinstance(value, float | np.floating):
        return repr(float(value))
    return str(value)


def _text(path: Path | None) -> str | None:
    return None if path is None else str(path)


def _cell(value: Any) -> str:
    """A value as a table of a terminal shows it."""
    if value is None:
        return "-"
    if isinstance(value, bool | np.bool_):
        return "yes" if value else "no"
    if isinstance(value, float | np.floating):
        return f"{value:.3g}" if abs(value) < 0.001 and value != 0 else f"{value:.3f}"
    return str(value)


def _aligned(table: list[list[str]]) -> list[str]:
    """The rows of a table as lines, every column as wide as its widest cell."""
    widths = [max(len(row[index]) for row in table) for index in range(len(table[0]))]
    return [
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in table
    ]
