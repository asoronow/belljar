"""The steps of the pipeline run on plain folders, for the commands of the command line.

A folder command reads every file of an input directory and writes its
output into another, under the names the steps of a project give theirs. It
keeps no state: every run does every file, and the result tells what was
done.

Each command has a model of what it is asked for, which also tells through
`FolderParams.input_errors` what on disk stands in the way of a run, and a
function that does the work. `run_folder` picks the function of a model.

This module imports none of the libraries the commands compute with, so that
a request can be built and checked without loading them: each function
imports what it computes with when it is called.
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from belljar.pipeline.params import CountOptions, DetectOptions, PolaritySetting, SharpenOptions
from belljar.types import PositionAtlas, SliceAlignment, StepResult

if TYPE_CHECKING:
    from collections.abc import Iterable

    from belljar.atlas.source import AtlasSource
    from belljar.config import BelljarConfig
    from belljar.pipeline.align import AlignStep
    from belljar.pipeline.count import SectionCounts
    from belljar.pipeline.detect import DetectStep
    from belljar.pipeline.estimate import EstimateStep
    from belljar.pipeline.progress import Progress
    from belljar.pipeline.section_alignment import SectionAligner
    from belljar.pipeline.shared_models import SharedModels
    from belljar.types import DetectionResult

__all__ = [
    "AlignFolder",
    "CollateFolder",
    "CountFolder",
    "DetectFolder",
    "EstimateFolder",
    "FolderParams",
    "MaxProjectionFolder",
    "SectionPairingError",
    "SharpenFolder",
    "align_folder",
    "check_unique_stems",
    "collate_folder",
    "count_folder",
    "detect_folder",
    "estimate_folder",
    "max_project_folder",
    "pair_section_files",
    "run_folder",
    "sharpen_folder",
]

logger = logging.getLogger(__name__)

# The extensions the file of a section may have, the one this version writes first: of two
# files of one section, the first listed is read.
_PREDICTION_SUFFIXES = (".json",)
_ANNOTATION_SUFFIXES = (".tif", ".npy", ".pkl")

_ALIGN_FAILURES_LISTED = 5
_COUNT_FAILURES_LISTED = 3


class FolderParams(BaseModel):
    """What a folder command is asked for; an unknown field is an error.

    Attributes:
        title: The name of the command, as its outcome is told under.
    """

    model_config = ConfigDict(extra="forbid")

    title: ClassVar[str]

    def input_errors(self) -> list[str]:
        """Tell what stands in the way of a run that the types of the fields cannot.

        Returns:
            One message per input that is not there; none when the command
            can start.
        """
        return []


def _input_dir_errors(input_dir: Path) -> list[str]:
    if input_dir.is_dir():
        return []
    return [f"Input directory does not exist: {input_dir}"]


class MaxProjectionFolder(FolderParams):
    """What the max projection of a folder is asked for.

    Attributes:
        input_dir: Directory of the TIFF stacks.
        output_dir: Where ``<section>.tif`` is written for each.
    """

    title: ClassVar[str] = "Max Projection"

    input_dir: Path
    output_dir: Path

    def input_errors(self) -> list[str]:
        """Tell of an input directory that is not there."""
        return _input_dir_errors(self.input_dir)


class SharpenFolder(SharpenOptions, FolderParams):
    """What the sharpening of a folder is asked for.

    The options are those of `belljar.pipeline.params.SharpenOptions`.

    Attributes:
        input_dir: Directory of the images.
        output_dir: Where ``<section>.tif`` is written for each.
        equalize: Whether the contrast is equalised tile by tile first. Off
            unless asked for, as the command has it.
    """

    title: ClassVar[str] = "Sharpen"

    input_dir: Path
    output_dir: Path
    equalize: bool = False

    def input_errors(self) -> list[str]:
        """Tell of an input directory that is not there."""
        return _input_dir_errors(self.input_dir)


class EstimateFolder(FolderParams):
    """What the estimation of a folder is asked for.

    Attributes:
        input_dir: Directory of the section images.
        output_dir: Where ``estimates.json`` is written.
        model_path: The weights of the estimator; the registered file in
            the models folder when None.
        uncertainty: Whether each position is predicted several times with
            dropout and the spread kept with it. Off unless asked for.
        hemisphere: What the sections hold: the whole brain (``"W"``), its
            left half (``"L"``) or its right (``"R"``). The whole brain
            unless given.
    """

    title: ClassVar[str] = "Estimate"

    input_dir: Path
    output_dir: Path
    model_path: Path | None = None
    uncertainty: bool = False
    hemisphere: Literal["W", "L", "R"] = "W"

    def input_errors(self) -> list[str]:
        """Tell of an input directory, or a model file that is named, that is not there."""
        errors = _input_dir_errors(self.input_dir)
        # A model that is named must be there; without a name the models folder is looked in
        # when the command runs.
        if self.model_path is not None and not self.model_path.exists():
            errors.append(f"Model file not found: {self.model_path}")
        return errors


class AlignFolder(FolderParams):
    """What the alignment of a folder is asked for.

    Attributes:
        input_dir: Directory of the section images.
        output_dir: Where the files of the sections are written.
        alignments: Where each section lies; ``section_name`` is the name of
            its image without the extension.
        positions_atlas: The atlas whose planes the positions of
            ``alignments`` count, as `belljar.pipeline.params.AlignParams`
            describes. None unless given.
        polarity: How the images show their tissue. ``"auto"`` unless
            given, which decides it image by image.
        pixel_size_um: Size in micrometres of one pixel of the images, when
            it is known. The label file of each section then states it;
            nothing else of the command depends on it. None unless given.
    """

    title: ClassVar[str] = "Align"

    input_dir: Path
    output_dir: Path
    alignments: list[SliceAlignment]
    positions_atlas: PositionAtlas | None = None
    polarity: PolaritySetting = "auto"
    pixel_size_um: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    def input_errors(self) -> list[str]:
        """Tell of an input directory that is not there, and of alignments that name no section."""
        errors = _input_dir_errors(self.input_dir)
        if not self.alignments:
            errors.append("alignments list is empty")
        return errors


class DetectFolder(DetectOptions, FolderParams):
    """What the detection of cells in a folder is asked for.

    The options are those of `belljar.pipeline.params.DetectOptions`.

    Attributes:
        input_dir: Directory of the images.
        output_dir: Where ``<image>.json`` is written for each.
        model_path: The weights of the detection model.
        save_visualizations: Whether a picture of each channel is written
            with the boxes of its cells drawn on it. On unless turned off.
    """

    title: ClassVar[str] = "Detect"

    input_dir: Path
    output_dir: Path
    model_path: Path
    save_visualizations: bool = True

    def input_errors(self) -> list[str]:
        """Tell of an input directory or a model file that is not there."""
        errors = _input_dir_errors(self.input_dir)
        if not self.model_path.is_file():
            errors.append(f"Model file does not exist: {self.model_path}")
        return errors


class CountFolder(CountOptions, FolderParams):
    """What the count of the cells of two folders is asked for.

    The options of the count are those of
    `belljar.pipeline.params.CountOptions`.

    Attributes:
        predictions_dir: Directory of the detection files, one per section.
        annotations_dir: Directory of the annotation files of the same
            sections.
        output_dir: Where the tables are written.
        pixel_size_um: Size in micrometres of one pixel of the images the
            cells were detected on.
    """

    title: ClassVar[str] = "Count"

    predictions_dir: Path
    annotations_dir: Path
    output_dir: Path
    pixel_size_um: float = Field(gt=0, allow_inf_nan=False)

    def input_errors(self) -> list[str]:
        """Tell of a directory of predictions or of annotations that is not there."""
        errors: list[str] = []
        if not self.predictions_dir.is_dir():
            errors.append(f"Predictions directory does not exist: {self.predictions_dir}")
        if not self.annotations_dir.is_dir():
            errors.append(f"Annotations directory does not exist: {self.annotations_dir}")
        return errors


class CollateFolder(FolderParams):
    """What the collation of count files is asked for.

    Attributes:
        input_csv: The count file to collate, or several of them.
        output_dir: Where the table is written.
        include_layers: Whether layers keep rows of their own. Off unless
            asked for.
    """

    title: ClassVar[str] = "Collate"

    input_csv: Path | list[Path]
    output_dir: Path
    include_layers: bool = False

    @property
    def input_csvs(self) -> list[Path]:
        """The count files, in the order given."""
        return self.input_csv if isinstance(self.input_csv, list) else [self.input_csv]

    def input_errors(self) -> list[str]:
        """Tell of each count file that is not there, or that none is given."""
        if not self.input_csvs:
            return ["No input CSV was given"]
        return [
            f"Input CSV does not exist: {path}" for path in self.input_csvs if not path.is_file()
        ]


def check_unique_stems(paths: Iterable[Path]) -> None:
    """Refuse input files that share a section stem.

    Both would be written to the same ``<stem>.tif``, and the second would
    replace the first.

    Raises:
        ValueError: If two of the files share a stem; the message names them.
    """
    from belljar.io.formats import section_stem

    by_stem: dict[str, list[str]] = {}
    for path in paths:
        by_stem.setdefault(section_stem(path), []).append(path.name)
    collisions = {stem: names for stem, names in by_stem.items() if len(names) > 1}
    if collisions:
        lines = ["Input files would overwrite each other's output:"]
        for stem in sorted(collisions):
            lines.append(f"  {stem}.tif <- " + ", ".join(collisions[stem]))
        raise ValueError("\n".join(lines))


class SectionPairingError(ValueError):
    """A prediction or annotation file has no partner with the same stem."""


def _files_by_stem(directory: Path, suffixes: tuple[str, ...], label: str) -> dict[str, Path]:
    """Find the file of each section in a directory, of the extension listed first among its files.

    Raises:
        SectionPairingError: If a section has two files of that extension.
    """
    from belljar.pipeline.count import output_stem

    found: dict[str, dict[str, list[Path]]] = {}
    for path in sorted(directory.iterdir()):
        suffix = path.suffix.lower()
        if suffix in suffixes:
            found.setdefault(output_stem(path), {}).setdefault(suffix, []).append(path)
    by_stem: dict[str, Path] = {}
    for stem, by_suffix in found.items():
        files = by_suffix[min(by_suffix, key=suffixes.index)]
        if len(files) > 1:
            raise SectionPairingError(
                f"Duplicate {label} files for section '{stem}': "
                + " and ".join(path.name for path in files)
            )
        by_stem[stem] = files[0]
    return by_stem


def pair_section_files(
    predictions_dir: Path, annotations_dir: Path
) -> list[tuple[str, Path, Path]]:
    """Match prediction files to annotation files by section stem.

    A prediction file is ``<section>.json``. An annotation file is
    ``Annotation_<section>.tif``, or without one the ``.npy`` file of an
    earlier version or the ``.pkl`` of the desktop app.

    Returns:
        The stem, the prediction file and the annotation file of each
        section, sorted by stem.

    Raises:
        SectionPairingError: If a file on either side has no partner; the
            message names every unmatched stem.
    """
    predictions = _files_by_stem(predictions_dir, _PREDICTION_SUFFIXES, "prediction")
    annotations = _files_by_stem(annotations_dir, _ANNOTATION_SUFFIXES, "annotation")

    only_predictions = sorted(set(predictions) - set(annotations))
    only_annotations = sorted(set(annotations) - set(predictions))
    if only_predictions or only_annotations:
        lines = ["Could not pair every section file:"]
        if only_predictions:
            lines.append("  prediction files with no annotation: " + ", ".join(only_predictions))
        if only_annotations:
            lines.append("  annotation files with no prediction: " + ", ".join(only_annotations))
        raise SectionPairingError("\n".join(lines))

    return [(stem, predictions[stem], annotations[stem]) for stem in sorted(predictions)]


def max_project_folder(progress: Progress, params: MaxProjectionFolder) -> StepResult:
    """Collapse every TIFF of a folder to one plane, written as ``<section>.tif``.

    A file that cannot be projected is named in a warning and the run goes
    on with the next.

    Args:
        progress: Takes the reports of the run and tells when it was
            cancelled.
        params: The folders.

    Returns:
        The result, which fails when the folder holds no TIFF, two of its
        files share a section stem, or no file could be projected. Its
        ``metrics`` hold ``files_processed`` and ``files_total``.

    Raises:
        belljar.pipeline.progress.StepCancelled: If the run was cancelled.
    """
    from belljar.io.atomic import written_whole
    from belljar.io.formats import list_tiffs, section_stem
    from belljar.io.tiff_files import write_tiff
    from belljar.pipeline.max_projection import max_project_file

    params.output_dir.mkdir(parents=True, exist_ok=True)
    files = list_tiffs(params.input_dir)
    if not files:
        return StepResult(success=False, errors=["No TIFF files found in input directory"])
    try:
        check_unique_stems(files)
    except ValueError as error:
        return StepResult(success=False, errors=[str(error)])

    warnings: list[str] = []
    processed = 0
    for index, file_path in enumerate(files):
        progress.raise_if_cancelled()
        section = section_stem(file_path)
        progress.report(index, len(files), f"Processing {file_path.name}", section=section)
        try:
            projected = max_project_file(file_path)
            with written_whole(params.output_dir / f"{section}.tif") as part:
                write_tiff(part, projected)
            processed += 1
        except Exception as error:
            warnings.append(f"Failed to process {file_path.name}: {error}")
            logger.warning("Failed to process %s: %s", file_path.name, error)
    progress.report(len(files), len(files), "Done")

    return StepResult(
        success=processed > 0,
        output_path=str(params.output_dir),
        metrics={"files_processed": processed, "files_total": len(files)},
        warnings=warnings,
    )


def sharpen_folder(progress: Progress, params: SharpenFolder) -> StepResult:
    """Sharpen every image of a folder, written as ``<section>.tif``.

    A file that cannot be sharpened is named in a warning and the run goes
    on with the next.

    Args:
        progress: Takes the reports of the run and tells when it was
            cancelled.
        params: The folders and how the images are sharpened.

    Returns:
        The result, which fails when the folder holds no image, two of its
        files share a section stem, or no file could be sharpened. Its
        ``metrics`` hold ``files_processed`` and ``files_total``.

    Raises:
        belljar.pipeline.progress.StepCancelled: If the run was cancelled.
    """
    from belljar.io.atomic import written_whole
    from belljar.io.formats import list_images, section_stem
    from belljar.io.tiff_files import write_tiff
    from belljar.pipeline.sharpen import read_grey, sharpen_image

    params.output_dir.mkdir(parents=True, exist_ok=True)
    files = list_images(params.input_dir)
    if not files:
        return StepResult(
            success=False, errors=["No supported image files found in input directory"]
        )
    try:
        check_unique_stems(files)
    except ValueError as error:
        return StepResult(success=False, errors=[str(error)])

    warnings: list[str] = []
    processed = 0
    for index, file_path in enumerate(files):
        progress.raise_if_cancelled()
        section = section_stem(file_path)
        progress.report(index, len(files), f"Sharpening {file_path.name}", section=section)
        try:
            sharpened = sharpen_image(
                read_grey(file_path),
                equalize=params.equalize,
                radius=params.radius,
                amount=params.amount,
            )
            with written_whole(params.output_dir / f"{section}.tif") as part:
                write_tiff(part, sharpened)
            processed += 1
        except Exception as error:
            warnings.append(f"Failed to process {file_path.name}: {error}")
            logger.warning("Failed to process %s: %s", file_path.name, error)
    progress.report(len(files), len(files), "Done")

    return StepResult(
        success=processed > 0,
        output_path=str(params.output_dir),
        metrics={"files_processed": processed, "files_total": len(files)},
        warnings=warnings,
    )


def estimate_folder(
    config: BelljarConfig,
    progress: Progress,
    params: EstimateFolder,
    models: SharedModels | None = None,
) -> StepResult:
    """Estimate where every image of a folder lies in the atlas, written as ``estimates.json``.

    The table is the one the estimate step of a project writes, which
    `belljar.io.positions` describes, and the align command reads it. A
    section that cannot be estimated is named in a warning and the run goes
    on with the next.

    Args:
        config: Application settings.
        progress: Takes the reports of the run and tells when it was
            cancelled.
        params: The folders, the weights and what the sections hold.
        models: Holder the estimator is taken from; one of the run's own
            when omitted. A run that fails lets the estimator go, and one
            that was cancelled keeps it.

    Returns:
        The result, which fails when the weights are not there, the folder
        holds no image, or no section could be estimated. Its ``metrics``
        hold ``sections_estimated``, ``sections_total`` and
        ``sections_failed``.

    Raises:
        belljar.pipeline.progress.StepCancelled: If the run was cancelled.
    """
    from belljar.pipeline.estimate import EstimateStep
    from belljar.pipeline.shared_models import released_on_failure

    step = EstimateStep(config, models=models)
    return released_on_failure(lambda: _estimate(step, progress, params), *step.held_models())


def _estimate(step: EstimateStep, progress: Progress, params: EstimateFolder) -> StepResult:
    from belljar.estimation.predictor import predict_slice_position, predict_with_uncertainty
    from belljar.io.formats import list_images, section_stem
    from belljar.io.model_files import PREDICTOR, model_file
    from belljar.io.positions import write_estimates_table
    from belljar.io.verified_files import RegisteredFileError
    from belljar.pipeline.estimate import (
        alignments_of,
        estimates_metadata,
        estimator_image,
        json_default,
    )
    from belljar.types import ADULT_POSITION_ATLAS

    params.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        model_path = model_file(PREDICTOR.file_name, step.config.models_dir, params.model_path)
    except (FileNotFoundError, RegisteredFileError) as error:
        return StepResult(success=False, errors=[str(error)])
    estimation_config = step.config.estimation
    model = step.estimator(model_path)
    logger.info("Model loaded from %s", model_path)

    files = list_images(params.input_dir)
    if not files:
        return StepResult(success=False, errors=["No image files found in input directory"])
    progress.report(0, len(files), "Starting estimation")

    predict = predict_with_uncertainty if params.uncertainty else predict_slice_position
    predictions: list[dict[str, Any]] = []
    warnings: list[str] = []
    for index, image_path in enumerate(files):
        progress.raise_if_cancelled()
        progress.report(
            index, len(files), f"Estimating {image_path.stem}", section=section_stem(image_path)
        )
        try:
            prediction = predict(estimator_image(model, image_path), model, estimation_config)
            prediction["section_name"] = image_path.stem
            predictions.append(prediction)
        except Exception as error:
            warnings.append(f"Failed to estimate {image_path.stem}: {error}")
            logger.exception("Estimation failed for %s", image_path.stem)

    if not predictions:
        return StepResult(success=False, errors=["All estimations failed"], warnings=warnings)

    alignments = alignments_of(model, predictions, params.uncertainty, params.hemisphere)
    output_file = write_estimates_table(
        params.output_dir / "estimates.json",
        alignments,
        asdict(ADULT_POSITION_ATLAS),
        estimates_metadata(
            model, model_path, estimation_config, params.uncertainty, len(alignments)
        ),
        default=json_default,
    )
    progress.report(len(files), len(files), "Done")

    return StepResult(
        success=True,
        output_path=str(output_file),
        metrics={
            "sections_estimated": len(predictions),
            "sections_total": len(files),
            "sections_failed": len(files) - len(predictions),
        },
        warnings=warnings,
    )


def align_folder(
    config: BelljarConfig,
    progress: Progress,
    params: AlignFolder,
    atlas: AtlasSource | None = None,
    models: SharedModels | None = None,
) -> StepResult:
    """Align every section that has an alignment and an image in a folder.

    Each aligned section has ``Annotation_<section>.tif`` and
    ``Report_<section>.json`` in the output directory, which
    `belljar.pipeline.section_alignment.SectionFiles` describes. Every alignment answers
    for the files of its section: what an earlier run left of them is
    removed before the section is aligned, so a section that fails, or has
    no image, has no file there afterwards.

    Args:
        config: Application settings.
        progress: Takes the reports of the run and tells when it was
            cancelled.
        params: The folders, the positions and how the images show their
            tissue.
        atlas: The atlas; made from the settings when omitted.
        models: Holder the models of the registration are taken from; one of
            the run's own when omitted. A run that fails lets them go, and
            one that was cancelled keeps them.

    Returns:
        The result. Its ``metrics`` hold ``sections_processed`` and
        ``sections_total``, the ``method`` of the run with its
        ``fallback_reason``, and ``per_section``, one row per aligned
        section as `belljar.pipeline.section_alignment.section_summary`
        gives it. Its ``warnings`` name the sections that failed and those
        that want looking at. It fails when the folder holds no image, the
        atlas or a model is not ready, in which case ``reason`` says which,
        or no section was aligned; its ``errors`` then say why the first few
        sections failed and how many more did.

    Raises:
        belljar.pipeline.progress.StepCancelled: If the run was cancelled.
    """
    from belljar.io.formats import list_images
    from belljar.pipeline.align import AlignStep
    from belljar.pipeline.shared_models import released_on_failure

    params.output_dir.mkdir(parents=True, exist_ok=True)
    images = list_images(params.input_dir)
    if not images:
        return StepResult(success=False, errors=["No image files found in input directory"])
    step = AlignStep(config, atlas_provider=atlas, models=models)
    return released_on_failure(
        lambda: _align(step, progress, params, images), *step.held_models()
    )


def _align(
    step: AlignStep, progress: Progress, params: AlignFolder, images: list[Path]
) -> StepResult:
    from belljar.pipeline.progress import StepError

    try:
        with step.aligning(progress, params.positions_atlas) as aligner:
            return _align_sections(aligner, progress, params, images)
    except StepError as error:
        return StepResult(success=False, errors=[str(error)], reason=error.reason)


def _align_sections(
    aligner: SectionAligner, progress: Progress, params: AlignFolder, images: list[Path]
) -> StepResult:
    from belljar.io.formats import section_stem
    from belljar.pipeline.section_alignment import SectionFiles, check_warning, section_summary

    image_of: dict[str, Path] = {}
    for image in images:
        image_of.setdefault(image.stem, image)
    polarity = None if params.polarity == "auto" else params.polarity
    total = len(params.alignments)
    summaries: list[dict[str, Any]] = []
    warnings: list[str] = []
    failures: list[str] = []
    for index, alignment in enumerate(params.alignments):
        name = alignment.section_name
        progress.raise_if_cancelled()
        progress.report(index, total, f"Registering {name}", section=section_stem(Path(name)))
        try:
            SectionFiles(params.output_dir, name).remove()
            image = image_of.get(name)
            if image is None:
                failures.append(f"No image file found for {name}")
                warnings.append(failures[-1])
                continue
            report = aligner.align_file(
                image, alignment, params.output_dir, polarity, params.pixel_size_um
            )
        except Exception as error:
            failures.append(f"Failed to register {name}: {error}")
            warnings.append(failures[-1])
            logger.exception("Registration failed for %s", name)
            continue
        summaries.append(section_summary(report))
        check = check_warning(report)
        if check is not None:
            warnings.append(check)
    progress.report(total, total, "Done")

    return StepResult(
        success=bool(summaries),
        output_path=str(params.output_dir),
        errors=[] if summaries else _no_section_aligned(failures),
        metrics={
            "sections_processed": len(summaries),
            "sections_total": total,
            "method": "dense",
            "fallback_reason": None,
            "per_section": summaries,
        },
        warnings=warnings,
    )


def _no_section_aligned(failures: list[str]) -> list[str]:
    """Return the errors of a run that aligned no section: its first failures, and the count."""
    if not failures:
        return ["No section was aligned: the alignments name none"]
    shown = failures[:_ALIGN_FAILURES_LISTED]
    more = len(failures) - len(shown)
    if more:
        shown.append(
            f"and {more} more {'section' if more == 1 else 'sections'} failed; the warnings "
            "name every one"
        )
    return shown


def detect_folder(
    config: BelljarConfig,
    progress: Progress,
    params: DetectFolder,
    models: SharedModels | None = None,
) -> StepResult:
    """Detect the cells of every image of a folder, written as ``<image>.json``.

    The file holds the cells of each channel of the image, as
    `belljar.io.detection_files` describes, and the count command reads it.
    With ``save_visualizations``, a picture of each channel shows the boxes
    of its cells, named as `belljar.io.detection_files.detection_pictures`
    tells. An image that cannot be read is named in a warning and the run
    goes on with the next.

    Args:
        config: Application settings.
        progress: Takes the reports of the run and tells when it was
            cancelled.
        params: The folders and the weights.
        models: Holder the detection model is taken from; one of the run's
            own when omitted. A run that fails lets the model go, and one
            that was cancelled keeps it.

    Returns:
        The result, which fails when the folder holds no image or cells
        could be detected in none. Its ``metrics`` hold ``files_processed``,
        ``files_total`` and ``total_detections``.

    Raises:
        belljar.pipeline.progress.StepCancelled: If the run was cancelled.
    """
    from belljar.pipeline.detect import DetectStep
    from belljar.pipeline.shared_models import released_on_failure

    step = DetectStep(config, models=models)
    return released_on_failure(lambda: _detect(step, progress, params), *step.held_models())


def _detect(step: DetectStep, progress: Progress, params: DetectFolder) -> StepResult:
    from belljar.detection.detector import detect_neurons, detection_planes
    from belljar.io.atomic import write_whole
    from belljar.io.detection_files import DETECTIONS_EXTENSION, encode_detections
    from belljar.io.formats import list_images, section_stem
    from belljar.pipeline.detect import write_detection_pictures
    from belljar.pipeline.step_settings import detection_config

    params.output_dir.mkdir(parents=True, exist_ok=True)
    config = detection_config(step.config.detection, params)
    model = step.detector(params.model_path, config)

    files = list_images(params.input_dir)
    if not files:
        return StepResult(
            success=False, errors=["No supported image files found in input directory"]
        )

    warnings: list[str] = []
    total_detections = 0
    processed = 0
    for index, file_path in enumerate(files):
        progress.raise_if_cancelled()
        progress.report(
            index, len(files), f"Detecting in {file_path.name}", section=section_stem(file_path)
        )
        try:
            results: list[DetectionResult] = []
            channels = detection_planes(file_path)
            for channel_index, channel in enumerate(channels):
                results.append(detect_neurons(channel, model, config, channel_index=channel_index))
                total_detections += results[-1].count
            write_whole(
                params.output_dir / f"{file_path.stem}.{DETECTIONS_EXTENSION}",
                encode_detections(results),
            )
            if params.save_visualizations:
                write_detection_pictures(file_path.stem, channels, results, params.output_dir)
            processed += 1
        except Exception as error:
            warnings.append(f"Failed to process {file_path.name}: {error}")
            logger.exception("Detection failed for %s", file_path.name)
    progress.report(len(files), len(files), "Done")

    return StepResult(
        success=processed > 0,
        output_path=str(params.output_dir),
        metrics={
            "files_processed": processed,
            "files_total": len(files),
            "total_detections": total_detections,
        },
        warnings=warnings,
    )


def count_folder(
    config: BelljarConfig,
    progress: Progress,
    params: CountFolder,
    atlas: AtlasSource | None = None,
) -> StepResult:
    """Count the cells of every section that has a detection file and an annotation file.

    The tables are ``count_results.csv`` and ``colocalization.csv``, which
    `belljar.io.count_tables` describes, and
    `belljar.pipeline.count.count_section` tells how a section is counted.
    The files of the two folders are paired by section, as
    `pair_section_files` does. A section that cannot be counted is named in
    a warning and the run goes on with the next.

    Args:
        config: Application settings.
        progress: Takes the reports of the run and tells when it was
            cancelled.
        params: The folders, the pixel size and the options of the count.
        atlas: The atlas the regions are named in; made from the settings
            when omitted.

    Returns:
        The result, which fails when a file has no partner, there is no
        detection file, or no section could be counted. Its ``metrics``
        hold ``sections_counted``, ``total_detections_assigned`` and
        ``detections_outside_tissue``.

    Raises:
        belljar.pipeline.progress.StepCancelled: If the run was cancelled.
    """
    from belljar.atlas.factory import create_atlas_provider
    from belljar.atlas.hierarchy import RegionHierarchy
    from belljar.io.detection_files import read_detections
    from belljar.pipeline.count import (
        check_one_image,
        count_section,
        load_annotation,
        load_sides,
        unnamed_warning,
        write_count_tables,
    )

    params.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        pairs = pair_section_files(params.predictions_dir, params.annotations_dir)
    except SectionPairingError as error:
        return StepResult(success=False, errors=[str(error)])
    if not pairs:
        return StepResult(success=False, errors=["No prediction files found"])

    atlas = atlas or create_atlas_provider(config)
    hierarchy = RegionHierarchy(atlas.structure_map, params.include_layers)
    warnings: list[str] = []
    failures: list[str] = []
    counted: list[SectionCounts] = []
    total = len(pairs)
    for index, (section, predictions_path, annotation_path) in enumerate(pairs):
        progress.raise_if_cancelled()
        progress.report(index, total, f"Counting {section}", section=section)
        try:
            detections = read_detections(predictions_path)
            annotation = load_annotation(annotation_path)
            check_one_image(predictions_path, detections, annotation_path, annotation)
            counts = count_section(
                section,
                detections,
                annotation,
                hierarchy,
                params.pixel_size_um,
                params.colocalization_method,
                params.colocalization_threshold_in_use,
                load_sides(annotation_path),
            )
        except Exception as error:
            failures.append(f"{section}: {error}")
            warnings.append(f"Failed to count {section}: {error}")
            logger.exception("Counting failed for %s", section)
            continue
        counted.append(counts)
        if counts.unnamed_labels:
            warnings.append(unnamed_warning(section, counts))

    if not counted:
        more = len(failures) - _COUNT_FAILURES_LISTED
        return StepResult(
            success=False,
            errors=[
                "No section could be counted. "
                + "; ".join(failures[:_COUNT_FAILURES_LISTED])
                + (f"; and {more} more" if more > 0 else "")
            ],
            warnings=warnings,
        )

    progress.raise_if_cancelled()
    progress.report(total, total, "Writing output")
    csv_path = write_count_tables(params.output_dir, counted)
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


def collate_folder(
    config: BelljarConfig,
    progress: Progress,
    params: CollateFolder,
    atlas: AtlasSource | None = None,
) -> StepResult:
    """Add count files up over their sections into ``collated_results.csv``.

    `belljar.pipeline.collate` describes the table and the two layouts of
    count file it is made of.

    Args:
        config: Application settings.
        progress: Takes the reports of the run and tells when it was
            cancelled.
        params: The count files and where the table goes.
        atlas: The atlas the regions are named in; made from the settings
            when omitted.

    Returns:
        The result, which fails when the atlas is not ready, a file cannot
        be read as a count file or is given twice, or no region has a row.
        Its ``metrics`` hold ``total_count``, the cells in regions, and
        ``regions_with_counts``. A warning tells of count files of two
        layouts, whose rows are not added to one another.

    Raises:
        belljar.pipeline.progress.StepCancelled: If the run was cancelled.
    """
    from belljar.atlas.factory import create_atlas_provider
    from belljar.io.count_tables import OUTSIDE_ID
    from belljar.io.verified_files import RegisteredFileError
    from belljar.pipeline.collate import write_collated

    progress.raise_if_cancelled()
    progress.report(0, 2, "Collating results")
    try:
        params.output_dir.mkdir(parents=True, exist_ok=True)
        atlas = atlas or create_atlas_provider(config)
        output_path, rows = write_collated(
            params.input_csvs, params.output_dir, atlas.structure_map, params.include_layers
        )
    except (OSError, ValueError, RegisteredFileError) as error:
        logger.error("Collation failed: %s", error)
        return StepResult(success=False, errors=[str(error)])
    progress.report(2, 2, "Done")

    in_regions = [row for row in rows if row.region_id != OUTSIDE_ID]
    warnings: list[str] = []
    if len({row.rollup for row in rows}) > 1:
        warnings.append(
            "The count files are of two layouts. The rows of the layout of earlier "
            "versions have the rollup one_level and are not added to the others."
        )
    return StepResult(
        success=True,
        output_path=str(output_path),
        metrics={
            "total_count": sum(
                row.count
                for row in in_regions
                if row.rollup == "one_level" or not row.parent_acronym
            ),
            "regions_with_counts": len(
                {(row.rollup, row.acronym) for row in in_regions if row.count > 0}
            ),
        },
        warnings=warnings,
    )


def run_folder(config: BelljarConfig, progress: Progress, params: FolderParams) -> StepResult:
    """Run the folder command ``params`` is the request of.

    Args:
        config: Application settings.
        progress: Takes the reports of the run and tells when it was
            cancelled.
        params: What the command is asked for, of one of the models of this
            module.

    Returns:
        The result of the command.

    Raises:
        TypeError: If ``params`` is of no folder command.
        belljar.pipeline.progress.StepCancelled: If the run was cancelled.
    """
    if isinstance(params, MaxProjectionFolder):
        return max_project_folder(progress, params)
    if isinstance(params, SharpenFolder):
        return sharpen_folder(progress, params)
    if isinstance(params, EstimateFolder):
        return estimate_folder(config, progress, params)
    if isinstance(params, AlignFolder):
        return align_folder(config, progress, params)
    if isinstance(params, DetectFolder):
        return detect_folder(config, progress, params)
    if isinstance(params, CountFolder):
        return count_folder(config, progress, params)
    if isinstance(params, CollateFolder):
        return collate_folder(config, progress, params)
    raise TypeError(f"{type(params).__name__} is the request of no folder command")
