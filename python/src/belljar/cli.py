"""Command-line interface for the belljar pipeline.

Provides subcommands for each pipeline step, a full pipeline run,
and the JSON-RPC server. Every subcommand builds the same params model
the JSON-RPC server builds, so the two entry points validate identically.

Usage:
    belljar estimate --input-dir SECTIONS --output-dir OUT --model-path model.pt
    belljar align --input-dir SECTIONS --output-dir OUT --estimates OUT/estimates.json \\
        [--polarity brightfield] [--age-range p11_17] [--no-fetch] [--no-fallback]
    belljar detect --input-dir SECTIONS --output-dir OUT --model-path yolo.pt
    belljar count --predictions-dir DETECTIONS --annotations-dir ALIGNED --output-dir OUT \\
        --pixel-size-um UM [--colocalization iou] [--colocalization-threshold 0.5]
    belljar collate --input-csv OUT/count_results.csv [MORE.csv ...] --output-dir OUT
    belljar run --input-dir SECTIONS --output-dir OUT --model-path model.pt \\
        --detection-model yolo.pt --pixel-size-um UM
    belljar server
    belljar models status
    belljar models fetch
    belljar atlas status
    belljar atlas fetch [--age-range p11_17]
    belljar evaluate align --align-dir ALIGNED [--input-dir SECTIONS] [--ground-truth LABELS] \\
        [--tissue-masks MASKS] [--pixel-size-um UM] [--compare OTHER_ALIGNED] [--output OUT]
    belljar evaluate count --counts OUT/count_results.csv --hand-counts HAND.csv [--output OUT]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args

from pydantic import ValidationError

from belljar.config import AGE_RANGE_ATLASES, BelljarConfig
from belljar.io.verified_files import ensure_files, file_status
from belljar.pipeline.params import (
    COLOCALIZATION_THRESHOLDS,
    IOU_THRESHOLD_FLOOR,
    AlignParams,
    CollateParams,
    ColocalizationMethod,
    CountParams,
    DetectParams,
    EstimateParams,
    MaxProjectionParams,
    PolaritySetting,
    SharpenParams,
    StepParams,
)
from belljar.pipeline.progress import NoProgress
from belljar.pipeline.steps import project_params_model, step_class
from belljar.registration import weights as registration_weights

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from belljar.io.verified_files import RegisteredFile
    from belljar.pipeline.base import PipelineStep
    from belljar.types import StepResult

logger = logging.getLogger(__name__)


class _ConsoleProgress(NoProgress):
    """The progress of a command: a line on stderr, written over as the run goes on.

    A command is stopped from the keyboard, which interrupts it wherever it
    is, so the progress itself never cancels a run.
    """

    def report(
        self, current: int, total: int, message: str, *, section: str | None = None
    ) -> None:
        if total > 0:
            pct = current / total * 100
            sys.stderr.write(f"\r[{pct:5.1f}%] {message}")
            if current >= total:
                sys.stderr.write("\n")
            sys.stderr.flush()


_progress = _ConsoleProgress()


class InputError(Exception):
    """An input file could not be read or does not have the expected shape."""


def _load_estimates(estimates_path: Path) -> dict[str, Any]:
    """Read from an estimates file what the align step takes from it.

    Returns:
        Its ``alignments`` and, when the file names it, the
        ``positions_atlas`` their positions are stated in.
    """
    try:
        with open(estimates_path) as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise InputError(f"Could not read {estimates_path}: {e}") from e
    if not isinstance(data, dict) or "alignments" not in data:
        raise InputError(f"{estimates_path} has no 'alignments' list")
    return {key: data[key] for key in ("alignments", "positions_atlas") if key in data}


def _max_projection_params(args: argparse.Namespace) -> StepParams:
    return MaxProjectionParams(input_dir=args.input_dir, output_dir=args.output_dir)


def _sharpen_params(args: argparse.Namespace) -> StepParams:
    return SharpenParams(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        equalize=args.equalize,
        radius=args.radius,
        amount=args.amount,
    )


def _estimate_params(args: argparse.Namespace) -> StepParams:
    return EstimateParams(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        model_path=args.model_path,
        gcs_model_uri=args.gcs_model_uri,
        uncertainty=args.uncertainty,
        hemisphere=args.hemisphere,
    )


def _align_params(args: argparse.Namespace) -> StepParams:
    return _align_params_from(
        args.input_dir, args.output_dir, args.estimates, args.polarity, args.pixel_size_um
    )


def _align_params_from(
    input_dir: Path, output_dir: Path, estimates: Path, polarity: str, pixel_size_um: float | None
) -> AlignParams:
    return AlignParams.model_validate(
        {
            "input_dir": input_dir,
            "output_dir": output_dir,
            **_load_estimates(estimates),
            "polarity": polarity,
            "pixel_size_um": pixel_size_um,
        }
    )


def _detect_params(args: argparse.Namespace) -> StepParams:
    return DetectParams(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        model_path=args.model_path,
        save_visualizations=not args.no_visualizations,
    )


def _count_params(args: argparse.Namespace) -> StepParams:
    return _count_params_from(args.predictions_dir, args.annotations_dir, args.output_dir, args)


def _count_params_from(
    predictions_dir: Path, annotations_dir: Path, output_dir: Path, args: argparse.Namespace
) -> CountParams:
    # An option that was not given is left out, so that the model reports a pixel size as
    # missing and takes its own colocalization rule and threshold.
    options = {
        "pixel_size_um": args.pixel_size_um,
        "colocalization_method": args.colocalization,
        "colocalization_threshold": args.colocalization_threshold,
    }
    return CountParams.model_validate(
        {
            "predictions_dir": predictions_dir,
            "annotations_dir": annotations_dir,
            "output_dir": output_dir,
            "include_layers": args.include_layers,
            **{name: value for name, value in options.items() if value is not None},
        }
    )


def _collate_params(args: argparse.Namespace) -> StepParams:
    return CollateParams(
        input_csv=args.input_csv,
        output_dir=args.output_dir,
        include_layers=args.include_layers,
    )


_PARAM_BUILDERS: dict[str, Callable[[argparse.Namespace], StepParams]] = {
    "max_projection": _max_projection_params,
    "sharpen": _sharpen_params,
    "estimate": _estimate_params,
    "align": _align_params,
    "detect": _detect_params,
    "count": _count_params,
    "collate": _collate_params,
}


def build_step_params(args: argparse.Namespace) -> StepParams:
    """Build the params model for the subcommand in ``args``."""
    return _PARAM_BUILDERS[args.command](args)


def _make_step(step_name: str, config: BelljarConfig) -> PipelineStep[Any]:
    return step_class(step_name)(config)


def _execute(step: PipelineStep[Any], params: StepParams) -> bool:
    """Validate then run one step, logging the outcome."""
    errors = params.input_errors()
    if errors:
        for err in errors:
            logger.error("Validation error: %s", err)
        return False

    return _logged(step.name, step.run(_progress, params))


def _logged(name: str, result: StepResult) -> bool:
    """Log the outcome of a step and tell whether it succeeded."""
    if result.success:
        logger.info("Step '%s' completed successfully", name)
        if result.output_path:
            logger.info("Output: %s", result.output_path)
        if result.metrics:
            logger.info("Metrics: %s", json.dumps(result.metrics, indent=2))
    else:
        logger.error("Step '%s' failed", name)
        for err in result.errors:
            logger.error("  %s", err)

    for w in result.warnings:
        logger.warning("  %s", w)

    return result.success


def _run_step(args: argparse.Namespace, config: BelljarConfig) -> int:
    """Run a single pipeline step from CLI args."""
    try:
        params = build_step_params(args)
    except ValidationError as e:
        logger.error("Invalid arguments: %s", e)
        return 1
    except InputError as e:
        logger.error("%s", e)
        return 1
    return 0 if _execute(_make_step(args.command, config), params) else 1


def _run_full_pipeline(args: argparse.Namespace, config: BelljarConfig) -> int:
    """Run estimate -> align -> detect -> count -> collate; 1 on any failure."""
    try:
        if args.project is not None:
            return _run_project_steps(args, config)
        if args.input_dir is None or args.output_dir is None:
            logger.error("run takes --project, or --input-dir with --output-dir")
            return 1
        if args.detection_model is None and args.detections_dir is None:
            logger.error("one of --detection-model and --detections-dir is required")
            return 1
        return _run_pipeline_steps(args, config)
    except ValidationError as e:
        logger.error("Invalid arguments: %s", e)
        return 1
    except InputError as e:
        logger.error("%s", e)
        return 1


def _run_project_steps(args: argparse.Namespace, config: BelljarConfig) -> int:
    """Run the steps in a project, each for the sections it has yet to be run for.

    Detection runs when a detection model is given, and the cells of an
    earlier run are counted otherwise.
    """
    from belljar.io.project import ProjectError
    from belljar.pipeline.project_run import run_in_project

    count = {
        "pixel_size_um": args.pixel_size_um,
        "colocalization_method": args.colocalization,
        "colocalization_threshold": args.colocalization_threshold,
    }
    steps: dict[str, dict[str, Any]] = {
        "estimate": {
            "model_path": args.model_path,
            "gcs_model_uri": args.gcs_model_uri,
            "uncertainty": args.uncertainty,
        },
        # Left at auto, the images are taken as the project says they are.
        "align": {} if args.polarity == "auto" else {"polarity": args.polarity},
        "detect": {"model_path": args.detection_model},
        "count": {
            "include_layers": args.include_layers,
            **{name: value for name, value in count.items() if value is not None},
        },
        "collate": {"include_layers": args.include_layers},
    }
    if args.detection_model is None:
        del steps["detect"]
    for name, options in steps.items():
        params = project_params_model(name).model_validate({"project": args.project, **options})
        logger.info("=== %s ===", name)
        try:
            result = run_in_project(
                name,
                config,
                params,
                _progress,
                lambda settings, name=name: _make_step(name, settings),
            )
        except ProjectError as e:
            logger.error("%s", e)
            return 1
        for told in result.sections or []:
            logger.info("  %s: %s", told["section"], told["outcome"])
        if not _logged(name, result):
            return 1
    return 0


def _run_pipeline_steps(args: argparse.Namespace, config: BelljarConfig) -> int:
    """``--detections-dir`` reuses existing detection results in place of detect."""
    input_dir: Path = args.input_dir
    output_dir: Path = args.output_dir

    estimates_dir = output_dir / "estimates"
    aligned_dir = output_dir / "aligned"
    detections_dir: Path = args.detections_dir or output_dir / "detections"
    counts_dir = output_dir / "counts"
    results_dir = output_dir / "results"
    # Built before anything is written, so that a run without a pixel size leaves no trace.
    count = _count_params_from(detections_dir, aligned_dir, counts_dir, args)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=== Step 1/5: Estimate ===")
    estimate = EstimateParams(
        input_dir=input_dir,
        output_dir=estimates_dir,
        model_path=args.model_path,
        gcs_model_uri=args.gcs_model_uri,
        uncertainty=args.uncertainty,
    )
    if not _execute(_make_step("estimate", config), estimate):
        return 1

    logger.info("=== Step 2/5: Align ===")
    align = _align_params_from(
        input_dir, aligned_dir, estimates_dir / "estimates.json", args.polarity, args.pixel_size_um
    )
    if not _execute(_make_step("align", config), align):
        return 1

    if args.detections_dir is None:
        logger.info("=== Step 3/5: Detect ===")
        detect = DetectParams(
            input_dir=input_dir,
            output_dir=detections_dir,
            model_path=args.detection_model,
        )
        if not _execute(_make_step("detect", config), detect):
            return 1
    else:
        logger.info("=== Step 3/5: Detect (using %s) ===", detections_dir)

    logger.info("=== Step 4/5: Count ===")
    if not _execute(_make_step("count", config), count):
        return 1

    logger.info("=== Step 5/5: Collate ===")
    collate = CollateParams(
        input_csv=counts_dir / "count_results.csv",
        output_dir=results_dir,
        include_layers=args.include_layers,
    )
    if not _execute(_make_step("collate", config), collate):
        return 1

    logger.info("=== Pipeline complete ===")
    logger.info("Results: %s", results_dir)
    return 0


def _run_server(args: argparse.Namespace) -> int:
    """Serve JSON-RPC on stdio until the server is shut down or its input ends."""
    from belljar.server import BelljarServer, serve_stdio

    try:
        config = _load_config(args.config)
    except (OSError, ValidationError) as e:
        logger.error("Could not load config %s: %s", args.config, e)
        return 1
    serve_stdio(BelljarServer(config, user_settings=True))
    return 0


def _megabytes(size: int) -> str:
    return f"{size / 1e6:.1f} MB"


def _download_progress(file: RegisteredFile, received: int, expected: int) -> None:
    _progress.report(
        received, expected, f"{file.file_name} {_megabytes(received)} of {_megabytes(expected)}"
    )


def _print_files_status(heading: str, directory: Path, files: Sequence[RegisteredFile]) -> None:
    """Write the directory, then each file to stdout: file, state, size, what it is.

    A file that has a credit is followed by it, indented, on a line of its own.
    """
    lines = [f"{heading}: {directory}"]
    for file in files:
        status = file_status(file, directory)
        state = status.state.replace("_", " ")
        if status.state == "wrong_size" and status.size_on_disk is not None:
            state += f" ({_megabytes(status.size_on_disk)} on disk)"
        lines.append(
            f"{file.file_name:<28} {state:<12} {_megabytes(file.size):>9}  "
            f"{file.title} ({file.licence})"
        )
        if file.credit is not None:
            lines.append(f"    {file.credit}")
    sys.stdout.write("\n".join(lines) + "\n")


def _fetch_files(files: Sequence[RegisteredFile], directory: Path) -> bool:
    """Fetch the missing files and check the ones that are there; whether all are ready."""
    errors = ensure_files(files, directory, progress=_download_progress)
    for error in errors:
        logger.error("%s", error)
    return not errors


def _run_models(args: argparse.Namespace, config: BelljarConfig) -> int:
    """Show the registration's weight files, after fetching and checking them when asked to."""
    files = registration_weights.REGISTRATION_WEIGHTS
    failed = args.models_command == "fetch" and not _fetch_files(files, config.models_dir)
    _print_files_status("Models directory", config.models_dir, files)
    return 1 if failed else 0


def _run_atlas(args: argparse.Namespace, config: BelljarConfig) -> int:
    """Show the configured atlas's files and caches, after making them ready when asked to.

    Fetching downloads and checks the files, then decodes them into the atlas
    cache, so that the first step to read the atlas does not have to.
    """
    from belljar.atlas.prepare import age_range_status, atlas_status, prepare_atlas

    failed = False
    if args.atlas_command == "fetch":
        errors = prepare_atlas(config, download=_download_progress, decode=_progress.report)
        for error in errors:
            logger.error("%s", error)
        failed = bool(errors)

    volumes = atlas_status(config)
    _print_files_status(
        "Atlas files directory",
        config.atlas_files_dir,
        [volume.file.file for volume in volumes],
    )
    if volumes:
        lines = [f"Atlas cache directory: {config.atlas_cache_dir}"]
        for volume in volumes:
            state = "decoded" if volume.cache_built else "not decoded"
            lines.append(f"{volume.file.file.file_name:<28} {state}")
    else:
        lines = [
            f"The atlas {config.atlas.selected_atlas_name} is served by BrainGlobe, which "
            "fetches and keeps its own files."
        ]
    lines.append("Atlases by age range:")
    for status in age_range_status(config):
        state = "on disk" if status.on_disk else "not on disk"
        lines.append(f"{status.age_range:<8} {status.ages:<14} {state:<12} {status.atlas_name}")
    sys.stdout.write("\n".join(lines) + "\n")
    return 1 if failed else 0


def _structure_map(config: BelljarConfig) -> dict[int, dict[str, Any]]:
    """The structures of the configured atlas.

    The atlas kept as files has them in the package. A BrainGlobe atlas is
    loaded for them, and fetched first when it is not ready on this machine.

    Raises:
        InputError: If the atlas cannot be loaded, whatever went wrong in the
            library that loads it; the message names the atlas.
    """
    from belljar.atlas.factory import create_atlas_provider
    from belljar.atlas.provider import AtlasProvider

    try:
        atlas = create_atlas_provider(config)
        if isinstance(atlas, AtlasProvider):
            atlas.prepare()
        return atlas.structure_map
    except Exception as e:
        raise InputError(
            f"The structures of the atlas {config.atlas.selected_atlas_name} could not be loaded: "
            f"{type(e).__name__}: {e}"
        ) from e


def _run_evaluate_align(args: argparse.Namespace, config: BelljarConfig) -> int:
    """Score an align run, print its table and write its files; 1 when nothing was scored."""
    from belljar.evaluation.align_run import evaluate_align, format_evaluation, write_evaluation
    from belljar.evaluation.structures import StructureGroups

    try:
        groups = StructureGroups.from_structure_map(_structure_map(config))
        evaluation = evaluate_align(
            args.align_dir,
            groups,
            images_dir=args.input_dir,
            ground_truth_dir=args.ground_truth,
            tissue_masks_dir=args.tissue_masks,
            pixel_size_um=args.pixel_size_um,
            recompute=args.recompute,
            polarity=None if args.polarity == "auto" else args.polarity,
            compare_dir=args.compare,
        )
        written = [] if args.output is None else write_evaluation(evaluation, args.output)
    except (OSError, ValueError, InputError) as e:
        logger.error("%s", e)
        return 1
    missing_groups = groups.missing()
    if missing_groups:
        logger.warning(
            "The atlas %s has no structures for %s; the measures that read them are empty",
            config.atlas.selected_atlas_name,
            ", ".join(missing_groups),
        )
    sys.stdout.write(format_evaluation(evaluation) + "\n")
    for path in written:
        logger.info("Wrote %s", path)
    if not evaluation.rows:
        logger.error("No section of %s could be scored", args.align_dir)
        return 1
    return 0


def _run_evaluate_count(args: argparse.Namespace, config: BelljarConfig) -> int:
    """Compare counts with hand counts, print the table and write it; 1 when a file is refused."""
    from belljar.evaluation.counts import (
        compare_counts,
        format_count_comparison,
        write_count_comparison,
    )

    try:
        comparison = compare_counts(args.counts, args.hand_counts, lambda: _structure_map(config))
        if args.output is not None:
            args.output.mkdir(parents=True, exist_ok=True)
            write_count_comparison(comparison, args.output / "count_comparison.csv")
    except (OSError, ValueError, InputError) as e:
        logger.error("%s", e)
        return 1
    sys.stdout.write(format_count_comparison(comparison) + "\n")
    if args.output is not None:
        logger.info("Wrote %s", args.output / "count_comparison.csv")
    return 0


def _run_evaluate(args: argparse.Namespace, config: BelljarConfig) -> int:
    if args.evaluate_command == "align":
        return _run_evaluate_align(args, config)
    return _run_evaluate_count(args, config)


def _add_polarity_option(parser: argparse.ArgumentParser, more: str = "") -> None:
    parser.add_argument(
        "--polarity",
        choices=get_args(PolaritySetting),
        default="auto",
        help=(
            "How the images show their tissue: bright on a dark slide (fluorescence) or dark "
            "on a bright one (brightfield). Decided image by image when left at auto (default)."
            + more
        ),
    )


def _add_evaluate_commands(evaluate: argparse.ArgumentParser) -> None:
    commands = evaluate.add_subparsers(dest="evaluate_command", required=True)

    align = commands.add_parser(
        "align",
        help="Score the sections of an align run and summarise the run.",
        description=(
            "Score every section of an align run: the label-free measures of its labels on "
            "its image, and with hand-drawn labels the overlap and the distances to them. "
            "Prints a table and, with --output, writes sections.csv and summary.json. The "
            "structures are those of the atlas of the configuration: a BrainGlobe atlas named "
            "there is loaded, and fetched by BrainGlobe when it is not on this machine."
        ),
    )
    align.add_argument(
        "--align-dir",
        type=Path,
        required=True,
        help=(
            "Output directory of an align run, or of the desktop app (Annotation_<section>.pkl "
            "files and no reports). A .pkl file is read as an array and nothing else: one "
            "that names anything a pickle could run is passed over."
        ),
    )
    align.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help=(
            "Directory of the section images the run was given. Needed only where a measure "
            "is computed from the pixels: for a section without a report, with --recompute "
            "and with --tissue-masks."
        ),
    )
    align.add_argument(
        "--ground-truth",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "Directory of hand-drawn labels, one file per section named <section>.npy, .tif "
            "or .tiff: integer structure ids on the grid of the section image."
        ),
    )
    align.add_argument(
        "--tissue-masks",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "Directory of tissue masks, one file per section named <section>.npy, .png, .tif "
            "or .tiff, in which every pixel that is not zero is tissue. The label-free "
            "measures are taken inside them, in place of the tissue thresholded from the image."
        ),
    )
    align.add_argument(
        "--pixel-size-um",
        type=float,
        default=None,
        metavar="UM",
        help=(
            "Size of a pixel of the section images in micrometres, a finite number above "
            "zero; distances are then given in micrometres as well as pixels."
        ),
    )
    align.add_argument(
        "--compare",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "Another align run of the same sections, scored the same way and compared with "
            "this one measure by measure on the sections both have. Its .pkl files are "
            "read as arrays and nothing else, like those of the run."
        ),
    )
    align.add_argument(
        "--recompute",
        action="store_true",
        help="Compute the label-free measures from the pixels even where a report holds them.",
    )
    _add_polarity_option(
        align,
        " Read only for a section without a report whose measures are computed from the "
        "pixels; a report states the polarity of its own section.",
    )
    align.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="DIR",
        help="Directory to write sections.csv and summary.json into (default: write nothing).",
    )

    count = commands.add_parser(
        "count",
        help="Compare the counts of the count step with hand counts, region by region.",
        description=(
            "Compare cell counts per region with hand counts. Prints a table and, with "
            "--output, writes count_comparison.csv. Acronyms are matched as written, then "
            "whatever their case. When a file names its regions by 'Region ID', the ids are "
            "looked up in the atlas of the configuration: a BrainGlobe atlas named there is "
            "loaded, and fetched by BrainGlobe when it is not on this machine."
        ),
    )
    count.add_argument(
        "--counts",
        type=Path,
        required=True,
        metavar="CSV",
        help=(
            "count_results.csv of the count step, or collated_results.csv of the collate "
            "step: the rows of a region are added up over its sections and channels. A "
            "count_results.csv in the layout of earlier versions is read by its Totals table, "
            "and a CSV table like the hand counts is read as well."
        ),
    )
    count.add_argument(
        "--hand-counts",
        type=Path,
        required=True,
        metavar="CSV",
        help=(
            "CSV table of the hand counts. Its first row names the columns: 'Region Acronym' "
            "or 'Region ID' for the region as the atlas names it, and 'Count' or 'Total "
            "Count' for the cells counted in it. The names of the columns are matched "
            "whatever their case, other columns are ignored, and no region may have two "
            "rows. A file laid out as count_results.csv is read as the counts are."
        ),
    )
    count.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="DIR",
        help="Directory to write count_comparison.csv into (default: write nothing).",
    )


def _add_count_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--pixel-size-um",
        type=float,
        default=None,
        metavar="UM",
        help=(
            "Size in micrometres of one pixel of the images the cells were detected on, a "
            "finite number above zero. Areas and densities are computed from it, and "
            "counting is refused without it."
        ),
    )
    parser.add_argument(
        "--colocalization",
        default=None,
        metavar="{" + ",".join(get_args(ColocalizationMethod)) + "}",
        help=(
            "Rule by which a cell of one channel and a cell of another are the same cell: "
            "their centres lie within the threshold, the centre of either lies in the box "
            "of the other, or their boxes overlap above the threshold (default: "
            f"{CountParams.model_fields['colocalization_method'].default})."
        ),
    )
    parser.add_argument(
        "--colocalization-threshold",
        type=float,
        default=None,
        metavar="THRESHOLD",
        help=(
            "Threshold of the rule: micrometres for centroid_distance (default: "
            f"{COLOCALIZATION_THRESHOLDS['centroid_distance']:g}), a share of "
            f"{IOU_THRESHOLD_FLOOR:g} to below 1 for iou (default: "
            f"{COLOCALIZATION_THRESHOLDS['iou']:g}). centroid_in_box takes none."
        ),
    )


def _add_io_dirs(parser: argparse.ArgumentParser, input_help: str, output_help: str) -> None:
    parser.add_argument("--input-dir", type=Path, required=True, help=input_help)
    parser.add_argument("--output-dir", type=Path, required=True, help=output_help)


def _add_age_range_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--age-range",
        choices=list(AGE_RANGE_ATLASES),
        default=None,
        help=(
            "Age of the animal, which selects the atlas: "
            + ", ".join(f"{name} ({atlas.ages})" for name, atlas in AGE_RANGE_ATLASES.items())
            + ". The atlas of a range other than adult is a DeMBA atlas, downloaded through "
            "BrainGlobe when it is not on this machine (default: the age range of the "
            "configuration)."
        ),
    )


def _add_align_options(parser: argparse.ArgumentParser) -> None:
    _add_polarity_option(parser)
    _add_age_range_option(parser)
    parser.add_argument(
        "--no-fetch",
        action="store_true",
        help=(
            "Do not download the registration's weights when they are missing; the sections "
            "are then registered by the classical registration. A BrainGlobe atlas that is "
            "missing is not downloaded either, and the step fails."
        ),
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help=(
            "Fail when the registration's weights are unavailable, where the sections would "
            "otherwise be registered by the classical registration."
        ),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="belljar",
        description="Belljar: automatic alignment tool for mouse brain histology.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="JSON file of BelljarConfig overrides (default: built-in defaults).",
    )
    subparsers = parser.add_subparsers(dest="command")

    sections_help = "Directory of tissue section images."

    mxp = subparsers.add_parser("max_projection", help="Max-project z-stacks to 2D images.")
    _add_io_dirs(mxp, "Directory of z-stack TIFFs.", "Output directory for projected images.")

    shp = subparsers.add_parser("sharpen", help="Sharpen tissue images.")
    _add_io_dirs(shp, sections_help, "Output directory for sharpened images.")
    shp.add_argument("--equalize", action="store_true", help="Apply CLAHE before sharpening.")
    shp.add_argument("--radius", type=float, default=3.0, help="Unsharp mask radius.")
    shp.add_argument("--amount", type=float, default=2.0, help="Unsharp mask amount.")

    est = subparsers.add_parser("estimate", help="Estimate slice positions and angles.")
    _add_io_dirs(est, sections_help, "Output directory for estimates JSON.")
    est.add_argument(
        "--model-path", type=Path, default=None, help="Path to estimator model checkpoint."
    )
    est.add_argument(
        "--gcs-model-uri", type=str, default=None, help="GCS URI to download model from."
    )
    est.add_argument(
        "--uncertainty", action="store_true", help="Enable MC Dropout uncertainty estimation."
    )
    est.add_argument(
        "--hemisphere",
        choices=["W", "L"],
        default="W",
        help="What the sections hold: the whole brain (W) or its left half (L).",
    )

    aln = subparsers.add_parser("align", help="Register tissue sections to atlas.")
    _add_io_dirs(aln, sections_help, "Output directory for registration results.")
    aln.add_argument(
        "--estimates", type=Path, required=True, help="Path to estimates.json from estimate step."
    )
    aln.add_argument(
        "--pixel-size-um",
        type=float,
        default=None,
        metavar="UM",
        help=(
            "Size in micrometres of one pixel of the section images, a finite number above "
            "zero. The label file of each section then states it."
        ),
    )
    _add_align_options(aln)

    det = subparsers.add_parser("detect", help="Detect cells in tissue sections.")
    _add_io_dirs(det, sections_help, "Output directory for detection results.")
    det.add_argument(
        "--model-path", type=Path, required=True, help="Path to the YOLO detection model."
    )
    det.add_argument(
        "--no-visualizations", action="store_true", help="Skip writing detection overlay PNGs."
    )

    cnt = subparsers.add_parser("count", help="Count detected cells per brain region.")
    cnt.add_argument(
        "--predictions-dir",
        type=Path,
        required=True,
        help=(
            "Directory of the detect step's <section>.json files. The .pkl files of an "
            "earlier version are read as well."
        ),
    )
    cnt.add_argument(
        "--annotations-dir",
        type=Path,
        required=True,
        help=(
            "Directory of the align step's Annotation_<section>.tif files. The .npy files of "
            "an earlier version and the .pkl files of the desktop app are read as well."
        ),
    )
    cnt.add_argument(
        "--output-dir", type=Path, required=True, help="Output directory for count results."
    )
    cnt.add_argument(
        "--include-layers", action="store_true", help="Count cortical layers separately."
    )
    _add_count_options(cnt)

    col = subparsers.add_parser("collate", help="Collate counts into summary CSV.")
    col.add_argument(
        "--input-csv",
        type=Path,
        required=True,
        nargs="+",
        metavar="CSV",
        help=(
            "count_results.csv from the count step; several files are added up into one "
            "table. A file in the layout of earlier versions is read as well, and its rows "
            "are marked one_level in the rollup column."
        ),
    )
    col.add_argument(
        "--output-dir", type=Path, required=True, help="Output directory for summary CSV."
    )
    col.add_argument(
        "--include-layers", action="store_true", help="Keep cortical layers as separate rows."
    )

    run = subparsers.add_parser(
        "run", help="Run the full pipeline (estimate -> align -> detect -> count -> collate)."
    )
    run.add_argument(
        "--project",
        type=Path,
        default=None,
        help=(
            "Folder of a project: the steps read and write its files, and each does only the "
            "sections it has yet to be run for. Takes the place of --input-dir and --output-dir."
        ),
    )
    run.add_argument("--input-dir", type=Path, default=None, help=sections_help)
    run.add_argument(
        "--output-dir", type=Path, default=None, help="Output directory for all results."
    )
    run.add_argument(
        "--model-path", type=Path, default=None, help="Path to estimator model checkpoint."
    )
    run.add_argument(
        "--gcs-model-uri", type=str, default=None, help="GCS URI to download the estimator from."
    )
    run.add_argument(
        "--uncertainty", action="store_true", help="Enable MC Dropout uncertainty estimation."
    )
    detection_source = run.add_mutually_exclusive_group()
    detection_source.add_argument(
        "--detection-model", type=Path, help="Path to the YOLO detection model."
    )
    detection_source.add_argument(
        "--detections-dir", type=Path, help="Existing detection files; skips the detect step."
    )
    run.add_argument(
        "--include-layers", action="store_true", help="Count cortical layers separately."
    )
    _add_count_options(run)
    _add_align_options(run)

    subparsers.add_parser("server", help="Start the JSON-RPC server (for Electron frontend).")

    models = subparsers.add_parser("models", help="Show or download the registration's weights.")
    models_commands = models.add_subparsers(dest="models_command", required=True)
    models_commands.add_parser(
        "status", help="List the weight files and whether each is present and verified."
    )
    models_commands.add_parser(
        "fetch", help="Download the missing weight files and verify the ones that are there."
    )

    atlas = subparsers.add_parser("atlas", help="Show or download the configured atlas's files.")
    atlas_commands = atlas.add_subparsers(dest="atlas_command", required=True)
    atlas_commands.add_parser(
        "status",
        help=(
            "List the atlas files and whether each is present, verified and decoded, and "
            "whether the atlas of each age range is on this machine."
        ),
    )
    _add_age_range_option(
        atlas_commands.add_parser(
            "fetch",
            help=(
                "Download the missing atlas files, verify the ones that are there, and decode "
                "them into the atlas cache."
            ),
        )
    )

    _add_evaluate_commands(
        subparsers.add_parser("evaluate", help="Score an align run, or counts against hand counts.")
    )

    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return _build_parser().parse_args(argv)


def _load_config(path: Path | None) -> BelljarConfig:
    if path is None:
        return BelljarConfig()
    return BelljarConfig.load(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "server":
        return _run_server(args)

    try:
        config = _load_config(args.config)
    except (OSError, ValidationError) as e:
        logger.error("Could not load config %s: %s", args.config, e)
        return 1

    age_range = getattr(args, "age_range", None)
    if age_range is not None:
        try:
            config = config.with_age_range(age_range)
        except ValidationError as e:
            logger.error("The age range %s cannot be used: %s", age_range, e)
            return 1

    if getattr(args, "no_fetch", False):
        config.align.fetch_weights = False
    if getattr(args, "no_fallback", False):
        config.align.classical_fallback = False

    if args.command == "run":
        return _run_full_pipeline(args, config)

    if args.command == "models":
        return _run_models(args, config)

    if args.command == "atlas":
        return _run_atlas(args, config)

    if args.command == "evaluate":
        return _run_evaluate(args, config)

    return _run_step(args, config)


if __name__ == "__main__":
    sys.exit(main())
