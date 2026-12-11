"""Making a project of the folders the desktop app left its outputs in.

The desktop app kept the output of each step in a folder the user chose.
A project is made of the images, which stay where they are, and what the
other folders hold for its sections is brought into the project's own
files, in the formats this version writes:

```
max          <section>.tif                 copied
sharpened    <section>.tif                 copied, as the sharpened image
                                           cells are detected in
alignment    Annotation_<section>.pkl,     written as the label file
             .npy or .tif
             alignment.pkl                 written as the estimate of each section
detections   Predictions_<section>.pkl     written as the detections file
counts       count_results.csv             written as the count table
```

`LegacySources` tells which file of a folder belongs to a section, and
`import_legacy` what an import marks and reports.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from belljar.io.atomic import write_json, write_whole, written_whole
from belljar.io.count_tables import CountTableError, read_count_table, write_count_table
from belljar.io.detection_files import encode_detections, read_desktop_detection_pickle
from belljar.io.formats import TIFF_EXTENSIONS, section_stem
from belljar.io.label_files import LabelDescription, encode_label_file
from belljar.io.positions import estimate_file, write_estimates
from belljar.io.project import (
    FOLDERS,
    HISTORY_FILE,
    IMPORT_REPORT_FILE,
    PROJECT_FILE,
    SLICE_OF_SETTING,
    Project,
    ProjectSettings,
    Section,
    StepName,
    migrate_pickle_alignment,
)
from belljar.pipeline.count import load_annotation, one_image, output_stem
from belljar.pipeline.project_run import imported_summary
from belljar.types import ADULT_POSITION_ATLAS, SliceAlignment

if TYPE_CHECKING:
    from collections.abc import Callable

    from belljar.config import BelljarConfig
    from belljar.pipeline.progress import Progress

__all__ = ["REPORT_FILE", "LegacySources", "import_legacy"]

logger = logging.getLogger(__name__)

REPORT_FILE = IMPORT_REPORT_FILE
"""The file in ``logs`` that says what an import brought in and what it did not."""

Source = Literal["max", "sharpened", "alignment", "detections", "counts"]

_ALIGNMENT_PICKLE = "alignment.pkl"
_COUNT_TABLE = "count_results.csv"
_LABEL_SUFFIXES = (".tif", ".npy", ".pkl")
_MIN_LABEL_SIDE = 16


@dataclass(frozen=True)
class LegacySources:
    """The folders of the desktop app a project is made of; None for one that is not given.

    A file belongs to the section whose name it has up to the first dot,
    after the prefix of its kind. Each folder is listed once and nothing
    below it is looked at; nothing in it is changed.

    Attributes:
        images: The section images, which stay where they are.
        detection_images: The second folder of images the desktop app
            detected cells in, where it had one. They are paired with the
            images in sorted order as `belljar.io.project.Project.create`
            pairs them, and the detections of a section are then those
            named by its detection image and of its size, and its sharpened
            image is the one named by its detection image.
        max: The max projections.
        sharpened: The sharpened images.
        alignment: The label files. ``alignment.pkl`` is looked for here
            and then beside the images, where the desktop app writes it.
        detections: The detection files.
        counts: The folder of ``count_results.csv``.
    """

    images: Path
    detection_images: Path | None = None
    max: Path | None = None
    sharpened: Path | None = None
    alignment: Path | None = None
    detections: Path | None = None
    counts: Path | None = None


@dataclass
class _Import:
    """What an import has written and what it has to say of it."""

    project: Project
    written: list[Path] = dataclasses.field(default_factory=list)
    done: dict[StepName, list[str]] = dataclasses.field(default_factory=dict)
    unmatched: list[dict[str, str | None]] = dataclasses.field(default_factory=list)

    def left_out(
        self, source: Source, reason: str, *, file: Path | None, section: str | None
    ) -> None:
        self.unmatched.append(
            {
                "source": source,
                "file": None if file is None else file.name,
                "section": section,
                "reason": reason,
            }
        )

    def bring(
        self,
        source: Source,
        step: StepName,
        section: Section,
        file: Path | None,
        target: Path,
        write: Callable[[Path, Path], None],
    ) -> None:
        """Write what a file holds for a section to its place in the project.

        A file that cannot be read or does not fit the section is left out
        with its reason, and the step is not marked for the section.
        """
        if file is None:
            self.left_out(source, "No file for this section.", file=None, section=section.stem)
            return
        try:
            write(file, target)
        except (OSError, ValueError) as error:
            with contextlib.suppress(OSError):
                target.unlink()
            self.left_out(source, _plainly(error), file=file, section=section.stem)
            return
        self.written.append(target)
        self.done.setdefault(step, []).append(section.stem)


def import_legacy(
    folder: Path,
    sources: LegacySources,
    config: BelljarConfig,
    progress: Progress,
    *,
    name: str | None = None,
    settings: ProjectSettings | None = None,
) -> tuple[Project, dict[str, Any]]:
    """Make a project of the images of the desktop app and bring its outputs in.

    A step is marked done for a section only when the section's output of it
    was brought in. No run made such an output, so its state holds what
    `belljar.pipeline.project_run.imported_summary` says, and a later run
    of the step leaves it be until an input of the section changes.

    Labels brought in say nothing of sides, since the desktop app keeps
    none: a count of them has ``unknown`` for its hemisphere until the
    section is aligned again.

    What was not brought in, a file of no section, a section with no file, a
    file that could not be read, is listed in the result and in
    ``logs/import-report.json``, each with its reason.

    An import that is cancelled or fails takes back the project and every
    file it wrote.

    Args:
        folder: Where the project goes.
        sources: The folders of the desktop app.
        config: The settings in use, which name the atlas of the labels.
        progress: Told of each section, and asked before each whether to go on.
        name: Name of the project; the name of the folder when None.
        settings: Settings of the project; the defaults when None.

    Returns:
        The project, and what was brought in: ``{"imported": {step: number
        of sections}, "unmatched": [{"source", "file", "section",
        "reason"}]}``, as ``logs/import-report.json`` holds it.

    Raises:
        ProjectError: As `Project.create` raises it.
        StepCancelled: If the progress cancelled the import.
    """
    was_there = folder.exists()
    project = Project.create(
        folder,
        sources.images,
        detection_images=sources.detection_images,
        name=name,
        settings=settings,
        progress=progress,
    )
    work = _Import(project)
    try:
        report = _bring_in(work, sources, config, progress)
    except BaseException:
        _take_back(work, remove_folder=not was_there)
        raise
    logger.info("Imported the project %s from the desktop app: %s", folder, report["imported"])
    return project, report


def _bring_in(
    work: _Import, sources: LegacySources, config: BelljarConfig, progress: Progress
) -> dict[str, Any]:
    project = work.project
    sections = project.state.sections
    stems = {section.stem for section in sections}
    atlas_name = config.with_age_range(project.state.settings.age).atlas.selected_atlas_name
    shown = SLICE_OF_SETTING[project.state.settings.hemispheres]

    projected = _by_section(work, "max", sources.max, stems, _is_tiff)
    labels = _by_section(work, "alignment", sources.alignment, stems, _is_labels)
    detected_in = {
        section.stem: section.stem
        if section.detection is None
        else section_stem(Path(section.detection.source))
        for section in sections
    }
    cells = _by_section(
        work, "detections", sources.detections, set(detected_in.values()), _is_cells
    )
    sharpened = _by_section(
        work, "sharpened", sources.sharpened, set(detected_in.values()), _is_tiff
    )
    positions = _positions(work, sources)

    for index, section in enumerate(sections):
        progress.raise_if_cancelled()
        progress.report(index, len(sections), f"Importing {section.stem}", section=section.stem)
        stem = section.stem
        if sources.max is not None:
            target = project.output_path("max_projection", stem)
            work.bring("max", "max_projection", section, projected.get(stem), target, _copy)
        if sources.sharpened is not None:
            file = sharpened.get(detected_in[stem])
            target = project.output_path("sharpen", stem)
            work.bring("sharpened", "sharpen", section, file, target, _copy)
        placed = None if positions is None else positions.of.get(stem)
        if positions is not None:
            work.bring(
                "alignment",
                "estimate",
                section,
                None if placed is None else positions.file,
                estimate_file(project, stem),
                lambda _, target, placed=placed: _write_estimate(target, placed),
            )
        if sources.alignment is not None:
            hemisphere = shown if placed is None else placed.hemisphere
            described = LabelDescription(
                atlas_name, None, section.width, section.height, hemisphere
            )
            work.bring(
                "alignment",
                "align",
                section,
                labels.get(stem),
                project.output_path("align", stem),
                lambda file, target, described=described: _write_labels(file, target, described),
            )
        if sources.detections is not None:
            image = section.detection or section
            size = (image.width, image.height)
            work.bring(
                "detections",
                "detect",
                section,
                cells.get(detected_in[stem]),
                project.output_path("detect", stem),
                lambda file, target, size=size: _write_cells(file, target, size),
            )
    progress.raise_if_cancelled()
    _estimates_table(work, positions)
    _counts(work, sources.counts)

    by_stem = {section.stem: section for section in sections}
    for step, done in work.done.items():
        project.mark_many(
            step, {stem: ("done", imported_summary(step, project, by_stem[stem])) for stem in done}
        )
    report = {
        "imported": {step: len(done) for step, done in work.done.items()},
        "unmatched": work.unmatched,
    }
    write_json(project.folder / "logs" / REPORT_FILE, report)
    project.record("imported", **report["imported"], unmatched=len(work.unmatched))
    progress.report(len(sections), len(sections), "Project imported")
    return report


def _by_section(
    work: _Import,
    source: Source,
    folder: Path | None,
    stems: set[str],
    wanted: Callable[[Path], bool],
) -> dict[str, Path]:
    """Return the file of each section among those of one kind in a folder, listed once."""
    if folder is None:
        return {}
    try:
        with os.scandir(folder) as listed:
            files = sorted(Path(entry.path) for entry in listed if entry.is_file())
    except OSError as error:
        work.left_out(
            source, f"The folder could not be listed: {_plainly(error)}", file=folder, section=None
        )
        return {}
    found: dict[str, Path] = {}
    for file in files:
        if file.name.startswith(".") or not wanted(file):
            continue
        stem = output_stem(file)
        if stem not in stems:
            work.left_out(source, "No image of this name.", file=file, section=None)
        elif stem in found:
            work.left_out(
                source, f"{found[stem].name} is of the same section.", file=file, section=stem
            )
        else:
            found[stem] = file
    return found


def _is_tiff(file: Path) -> bool:
    return file.suffix.lower() in TIFF_EXTENSIONS


def _is_labels(file: Path) -> bool:
    return file.name.startswith("Annotation_") and file.suffix.lower() in _LABEL_SUFFIXES


def _is_cells(file: Path) -> bool:
    return file.name.startswith("Predictions_") and file.suffix.lower() == ".pkl"


@dataclass(frozen=True)
class _Positions:
    """The alignments the desktop app kept, by the stem of their section, and their file."""

    file: Path
    of: dict[str, SliceAlignment]


def _positions(work: _Import, sources: LegacySources) -> _Positions | None:
    """Return the alignment of each section the desktop app kept; None when it kept none."""
    if sources.alignment is None:
        return None
    file = next(
        (
            beside / _ALIGNMENT_PICKLE
            for beside in (sources.alignment, sources.images)
            if beside.is_dir() and (beside / _ALIGNMENT_PICKLE).is_file()
        ),
        None,
    )
    if file is None:
        work.left_out(
            "alignment",
            f"No {_ALIGNMENT_PICKLE} in the alignment folder or beside the images.",
            file=None,
            section=None,
        )
        return None
    try:
        pickled = migrate_pickle_alignment(file)
    except (OSError, ValueError) as error:
        work.left_out("alignment", _plainly(error), file=file, section=None)
        return None
    stems = {section.stem for section in work.project.state.sections}
    positions: dict[str, SliceAlignment] = {}
    for image_name, alignment in pickled.items():
        stem = section_stem(Path(image_name))
        if stem not in stems:
            work.left_out("alignment", f"No image named {image_name}.", file=file, section=None)
            continue
        positions[stem] = dataclasses.replace(alignment, section_name=stem)
    return _Positions(file, positions)


def _write_estimate(target: Path, alignment: SliceAlignment | None) -> None:
    if alignment is None:
        raise ValueError("No alignment of this section.")
    write_json(
        target, {"alignment": asdict(alignment), "positions_atlas": asdict(ADULT_POSITION_ATLAS)}
    )


def _estimates_table(work: _Import, positions: _Positions | None) -> None:
    """Write the table of the estimates brought in, as the estimate step leaves one."""
    placed = work.done.get("estimate", [])
    if positions is None or not placed:
        return
    table = write_estimates(
        work.project,
        [asdict(positions.of[stem]) for stem in placed],
        asdict(ADULT_POSITION_ATLAS),
        {"total_sections": len(placed), "imported": True},
        only=(),
    )
    work.written.append(table)


def _counts(work: _Import, folder: Path | None) -> None:
    """Write the count table of the desktop app as the table of the count step."""
    if folder is None:
        return
    file = folder / _COUNT_TABLE
    try:
        table = read_count_table(file)
    except FileNotFoundError:
        work.left_out("counts", f"No {_COUNT_TABLE} in the folder.", file=None, section=None)
        return
    except (OSError, CountTableError) as error:
        work.left_out("counts", _plainly(error), file=file, section=None)
        return
    stems = {section.stem for section in work.project.state.sections}
    rows = []
    other: set[str] = set()
    for row in table.rows:
        stem = output_stem(Path(row.section))
        if stem in stems:
            rows.append(dataclasses.replace(row, section=stem))
        else:
            other.add(row.section)
    for section_name in sorted(other):
        work.left_out("counts", f"No image named {section_name}.", file=file, section=None)
    if not rows:
        return
    target = work.project.output_path("count", rows[0].section)
    write_count_table(target, rows)
    work.written.append(target)
    counted = {row.section for row in rows}
    work.done["count"] = [
        section.stem for section in work.project.state.sections if section.stem in counted
    ]
    for section in work.project.state.sections:
        if section.stem not in counted:
            work.left_out("counts", "No rows for this section.", file=file, section=section.stem)


def _copy(file: Path, target: Path) -> None:
    with written_whole(target) as part:
        shutil.copyfile(file, part)


def _write_labels(file: Path, target: Path, described: LabelDescription) -> None:
    labels = load_annotation(file)
    if labels.ndim != 2 or min(labels.shape) < _MIN_LABEL_SIDE:
        raise ValueError(f"It holds an array of shape {labels.shape}, which is no image of labels.")
    rows, columns = labels.shape
    image = (described.source_width, described.source_height)
    if not one_image((columns, rows), image):
        raise ValueError(
            f"Its labels are {columns} by {rows} pixels and the image of the section is "
            f"{image[0]} by {image[1]}, which is of another shape."
        )
    if not np.issubdtype(labels.dtype, np.integer) or labels.min() < 0:
        raise ValueError("Its labels are not structure ids.")
    write_whole(target, encode_label_file(labels.astype(np.uint32, copy=False), described))


def _write_cells(file: Path, target: Path, image_size: tuple[int, int]) -> None:
    write_whole(target, encode_detections(read_desktop_detection_pickle(file, image_size)))


def _plainly(error: BaseException) -> str:
    if isinstance(error, OSError) and error.strerror:
        return f"The file could not be read: {error.strerror}."
    return str(error)


def _take_back(work: _Import, *, remove_folder: bool) -> None:
    """Remove the project an import made and the files it wrote into it."""
    folder = work.project.folder
    report = folder / "logs" / REPORT_FILE
    for file in (*work.written, report, folder / PROJECT_FILE, folder / HISTORY_FILE):
        with contextlib.suppress(OSError):
            file.unlink()
    for made in FOLDERS:
        with contextlib.suppress(OSError):
            (folder / made).rmdir()
    if remove_folder:
        with contextlib.suppress(OSError):
            folder.rmdir()
