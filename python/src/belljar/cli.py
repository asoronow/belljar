"""Command-line interface of belljar.

A step runs on plain folders through the command of its name, and the steps
of a project run through ``belljar run --project``. The folder commands build
the models of `belljar.pipeline.folders`, which check a request before
anything is loaded.

Usage:

```
belljar max_projection --input-dir STACKS --output-dir OUT
belljar sharpen --input-dir SECTIONS --output-dir OUT [--equalize] [--radius 3] [--amount 2]
belljar estimate --input-dir SECTIONS --output-dir OUT --model-path model.pt
belljar align --input-dir SECTIONS --output-dir OUT --estimates OUT/estimates.json \\
    [--polarity brightfield] [--age-range p11_17] [--no-fetch]
belljar detect --input-dir SECTIONS --output-dir OUT --model-path yolo.pt \\
    [--confidence 0.5] [--tile-size 640] [--min-area 200] [--max-eccentricity 0.95]
belljar count --predictions-dir DETECTIONS --annotations-dir ALIGNED --output-dir OUT \\
    --pixel-size-um UM [--no-include-layers] [--colocalization iou] \\
    [--colocalization-threshold 0.5]
belljar collate --input-csv OUT/count_results.csv [MORE.csv ...] --output-dir OUT
belljar run --input-dir SECTIONS --output-dir OUT --model-path model.pt \\
    --detection-model yolo.pt --pixel-size-um UM
belljar run --project FOLDER [--model-path model.pt] [--detection-model yolo.pt]
    [--polarity brightfield] [--age-range p11_17] [--no-fetch]
belljar server
belljar models status
belljar models fetch
belljar atlas status
belljar atlas fetch [--age-range p11_17]
```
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
from belljar.io.model_files import model_files
from belljar.io.verified_files import ensure_files, file_status
from belljar.pipeline.folders import (
    AlignFolder,
    CollateFolder,
    CountFolder,
    DetectFolder,
    EstimateFolder,
    FolderParams,
    MaxProjectionFolder,
    SharpenFolder,
    run_folder,
)
from belljar.pipeline.params import (
    COLOCALIZATION_THRESHOLDS,
    IOU_THRESHOLD_FLOOR,
    ColocalizationMethod,
    CountOptions,
    PolaritySetting,
    SharpenOptions,
)
from belljar.pipeline.progress import NoProgress
from belljar.pipeline.steps import params_model, step_class

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from belljar.io.verified_files import RegisteredFile
    from belljar.types import StepResult

logger = logging.getLogger(__name__)


class _ConsoleProgress(NoProgress):
    """The progress of a command: a line on stderr, written over as the run goes on.

    A command is stopped from the keyboard, which interrupts it wherever it
    is, so the progress itself never cancels a run.
    """

    def report(self, current: int, total: int, message: str, *, section: str | None = None) -> None:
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
    """Read from an estimates file what the align command takes from it.

    Returns:
        Its ``alignments`` and, when the file names it, the
        ``positions_atlas`` their positions are stated in.

    Raises:
        InputError: If the file cannot be read or holds no alignments.
    """
    try:
        with open(estimates_path) as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise InputError(f"Could not read {estimates_path}: {e}") from e
    if not isinstance(data, dict) or "alignments" not in data:
        raise InputError(f"{estimates_path} has no 'alignments' list")
    return {key: data[key] for key in ("alignments", "positions_atlas") if key in data}


def _max_projection_params(args: argparse.Namespace) -> FolderParams:
    return MaxProjectionFolder(input_dir=args.input_dir, output_dir=args.output_dir)


def _given(options: dict[str, Any]) -> dict[str, Any]:
    """Leave out the options that were not given, so that a model takes its own value for each."""
    return {name: value for name, value in options.items() if value is not None}


def _sharpen_params(args: argparse.Namespace) -> FolderParams:
    return SharpenFolder.model_validate(
        {
            "input_dir": args.input_dir,
            "output_dir": args.output_dir,
            "equalize": args.equalize,
            **_given({"radius": args.radius, "amount": args.amount}),
        }
    )


def _estimate_params(args: argparse.Namespace) -> FolderParams:
    return EstimateFolder(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        model_path=args.model_path,
        uncertainty=args.uncertainty,
        hemisphere=args.hemisphere,
    )


def _align_params(args: argparse.Namespace) -> FolderParams:
    return _align_params_from(
        args.input_dir, args.output_dir, args.estimates, args.polarity, args.pixel_size_um
    )


def _align_params_from(
    input_dir: Path, output_dir: Path, estimates: Path, polarity: str, pixel_size_um: float | None
) -> AlignFolder:
    return AlignFolder.model_validate(
        {
            "input_dir": input_dir,
            "output_dir": output_dir,
            **_load_estimates(estimates),
            "polarity": polarity,
            "pixel_size_um": pixel_size_um,
        }
    )


def _detect_options(args: argparse.Namespace) -> dict[str, Any]:
    return _given(
        {
            "confidence": args.confidence,
            "tile_size": args.tile_size,
            "min_area": args.min_area,
            "max_eccentricity": args.max_eccentricity,
        }
    )


def _count_options(args: argparse.Namespace) -> dict[str, Any]:
    return _given(
        {
            "pixel_size_um": args.pixel_size_um,
            "include_layers": args.include_layers,
            "colocalization_method": args.colocalization,
            "colocalization_threshold": args.colocalization_threshold,
        }
    )


def _detect_params(args: argparse.Namespace) -> FolderParams:
    return DetectFolder.model_validate(
        {
            "input_dir": args.input_dir,
            "output_dir": args.output_dir,
            "model_path": args.model_path,
            "save_visualizations": not args.no_visualizations,
            **_detect_options(args),
        }
    )


def _count_params(args: argparse.Namespace) -> FolderParams:
    return _count_params_from(args.predictions_dir, args.annotations_dir, args.output_dir, args)


def _count_params_from(
    predictions_dir: Path, annotations_dir: Path, output_dir: Path, args: argparse.Namespace
) -> CountFolder:
    return CountFolder.model_validate(
        {
            "predictions_dir": predictions_dir,
            "annotations_dir": annotations_dir,
            "output_dir": output_dir,
            **_count_options(args),
        }
    )


def _collate_params(args: argparse.Namespace) -> FolderParams:
    return CollateFolder(
        input_csv=args.input_csv,
        output_dir=args.output_dir,
        include_layers=args.include_layers,
    )


_PARAM_BUILDERS: dict[str, Callable[[argparse.Namespace], FolderParams]] = {
    "max_projection": _max_projection_params,
    "sharpen": _sharpen_params,
    "estimate": _estimate_params,
    "align": _align_params,
    "detect": _detect_params,
    "count": _count_params,
    "collate": _collate_params,
}


def build_folder_params(args: argparse.Namespace) -> FolderParams:
    """Build the request of the folder command in ``args``.

    Raises:
        pydantic.ValidationError: If an option has a value the command does
            not take.
        InputError: If a file the request is read from cannot be used.
    """
    return _PARAM_BUILDERS[args.command](args)


def _execute(config: BelljarConfig, params: FolderParams) -> bool:
    """Check then run one folder command, logging the outcome; whether it succeeded."""
    errors = params.input_errors()
    if errors:
        for err in errors:
            logger.error("Validation error: %s", err)
        return False

    return _logged(params.title, run_folder(config, _progress, params))


def _run_step(args: argparse.Namespace, config: BelljarConfig) -> int:
    """Run the folder command of ``args``; 0 when it succeeded and 1 otherwise."""
    try:
        params = build_folder_params(args)
    except ValidationError as e:
        logger.error("Invalid arguments: %s", e)
        return 1
    except InputError as e:
        logger.error("%s", e)
        return 1
    return 0 if _execute(config, params) else 1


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


def _run_full_pipeline(args: argparse.Namespace, config: BelljarConfig) -> int:
    """Run the steps in a project, or on a folder of sections; 1 on any failure."""
    if args.project is not None:
        return _run_project_steps(args, config)
    if args.detection_model is None and args.detections_dir is None:
        logger.error("one of --detection-model and --detections-dir is required")
        return 1
    try:
        return _run_folder_steps(args, config)
    except ValidationError as e:
        logger.error("Invalid arguments: %s", e)
        return 1
    except InputError as e:
        logger.error("%s", e)
        return 1


def _run_folder_steps(args: argparse.Namespace, config: BelljarConfig) -> int:
    """Run estimate -> align -> detect -> count -> collate on a folder of sections.

    Each step writes into a folder of its own under the output directory:
    ``estimates``, ``aligned``, ``detections``, ``counts`` and ``results``.
    With ``--detections-dir`` the detection files of that folder are counted
    and no cells are detected.

    Raises:
        pydantic.ValidationError: If an option has a value a step does not
            take.
        InputError: If the estimates cannot be read back.
    """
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
    estimate = EstimateFolder(
        input_dir=input_dir,
        output_dir=estimates_dir,
        model_path=args.model_path,
        uncertainty=args.uncertainty,
    )
    if not _execute(config, estimate):
        return 1

    logger.info("=== Step 2/5: Align ===")
    align = _align_params_from(
        input_dir, aligned_dir, estimates_dir / "estimates.json", args.polarity, args.pixel_size_um
    )
    if not _execute(config, align):
        return 1

    if args.detections_dir is None:
        logger.info("=== Step 3/5: Detect ===")
        detect = DetectFolder.model_validate(
            {
                "input_dir": input_dir,
                "output_dir": detections_dir,
                "model_path": args.detection_model,
                **_detect_options(args),
            }
        )
        if not _execute(config, detect):
            return 1
    else:
        logger.info("=== Step 3/5: Detect (using %s) ===", detections_dir)

    logger.info("=== Step 4/5: Count ===")
    if not _execute(config, count):
        return 1

    logger.info("=== Step 5/5: Collate ===")
    collate = CollateFolder(
        input_csv=counts_dir / "count_results.csv",
        output_dir=results_dir,
        include_layers=count.include_layers,
    )
    if not _execute(config, collate):
        return 1

    logger.info("=== Pipeline complete ===")
    logger.info("Results: %s", results_dir)
    return 0


def _run_project_steps(args: argparse.Namespace, config: BelljarConfig) -> int:
    """Run the steps in a project, each for the sections it has yet to be run for.

    Detection runs when a detection model is given, and the cells of an
    earlier run are counted otherwise.
    """
    # Imported here: the other commands have no use for the project model.
    from belljar.io.project import ProjectError
    from belljar.pipeline.project_run import run_in_project

    steps: dict[str, dict[str, Any]] = {
        "estimate": {
            "model_path": args.model_path,
            "uncertainty": args.uncertainty,
        },
        # Left at auto, the images are taken as the project says they are.
        "align": {} if args.polarity == "auto" else {"polarity": args.polarity},
        "detect": {"model_path": args.detection_model, **_detect_options(args)},
        "count": _count_options(args),
    }
    if args.detection_model is None:
        del steps["detect"]
    for name, options in steps.items():
        try:
            params = params_model(name).model_validate({"project": args.project, **options})
        except ValidationError as e:
            logger.error("Invalid arguments: %s", e)
            return 1
        logger.info("=== %s ===", name)
        try:
            result = run_in_project(name, config, params, _progress, step_class(name))
        except ProjectError as e:
            logger.error("%s", e)
            return 1
        for told in result.sections or []:
            logger.info("  %s: %s", told["section"], told["outcome"])
        if not _logged(name, result):
            return 1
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
    """Show the model files, after fetching and checking them when asked to."""
    files = model_files()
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


def _add_polarity_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--polarity",
        choices=get_args(PolaritySetting),
        default="auto",
        help=(
            "How the images show their tissue: bright on a dark slide (fluorescence) or dark "
            "on a bright one (brightfield). Decided image by image when left at auto (default)."
        ),
    )


def _add_detect_options(parser: argparse.ArgumentParser) -> None:
    unless = "unless the application settings say otherwise"
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help=(
            "How sure the model has to be of a cell, above 0 and below 1 "
            f"(default: 0.5 {unless})."
        ),
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=None,
        metavar="PIXELS",
        help=(
            "Side of the square tiles the image is cut into for the model, which should be "
            f"the size the model was trained at (default: 640 {unless})."
        ),
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=None,
        metavar="PIXELS",
        help=(
            "Area in square pixels a box has to be larger than for its cell to be kept "
            f"(default: 200 {unless})."
        ),
    )
    parser.add_argument(
        "--max-eccentricity",
        type=float,
        default=None,
        help=(
            "How elongated a cell may be and still be kept, above 0 (a circle) and below 1 "
            f"(a line) (default: 0.95 {unless})."
        ),
    )


def _add_count_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--include-layers",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Count the layers of the cortex as regions of their own, or with "
            "--no-include-layers as part of the area above them (default: counted on their "
            "own; in a project, what the project states)."
        ),
    )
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
            f"{CountOptions.model_fields['colocalization_method'].default})."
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
            "Do not download the registration's weights or a BrainGlobe atlas when they are "
            "missing; the step then fails and says what is not ready."
        ),
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help=(
            "Has no effect: a run fails whenever the registration's weights are unavailable. "
            "The option is accepted so that command lines written for earlier versions still "
            "run."
        ),
    )


def _add_io_dirs(parser: argparse.ArgumentParser, input_help: str, output_help: str) -> None:
    parser.add_argument("--input-dir", type=Path, required=True, help=input_help)
    parser.add_argument("--output-dir", type=Path, required=True, help=output_help)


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
    sharpen = SharpenOptions.model_fields
    shp.add_argument(
        "--radius",
        type=float,
        default=None,
        help=f"Unsharp mask radius in pixels (default: {sharpen['radius'].default:g}).",
    )
    shp.add_argument(
        "--amount",
        type=float,
        default=None,
        help=f"Unsharp mask amount (default: {sharpen['amount'].default:g}).",
    )

    est = subparsers.add_parser("estimate", help="Estimate slice positions and angles.")
    _add_io_dirs(est, sections_help, "Output directory for estimates JSON.")
    est.add_argument(
        "--model-path", type=Path, default=None, help="Path to estimator model checkpoint."
    )
    est.add_argument(
        "--uncertainty", action="store_true", help="Enable MC Dropout uncertainty estimation."
    )
    est.add_argument(
        "--hemisphere",
        choices=["W", "L", "R"],
        default="W",
        help="What the sections hold: the whole brain (W), its left half (L) or its right (R).",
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
        "--no-visualizations", action="store_true", help="Skip writing the BBoxes_ pictures."
    )
    _add_detect_options(det)

    cnt = subparsers.add_parser("count", help="Count detected cells per brain region.")
    cnt.add_argument(
        "--predictions-dir",
        type=Path,
        required=True,
        help="Directory of the detect step's <section>.json files.",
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
        "run",
        help=(
            "Run the full pipeline on a folder of sections (estimate -> align -> detect -> "
            "count -> collate), or the steps of a project (estimate -> align -> detect -> "
            "count)."
        ),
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
        "--uncertainty", action="store_true", help="Enable MC Dropout uncertainty estimation."
    )
    detection_source = run.add_mutually_exclusive_group()
    detection_source.add_argument(
        "--detection-model",
        type=Path,
        help=(
            "Path to the YOLO detection model. In a project no cells are detected without "
            "it, and the cells of an earlier run are counted."
        ),
    )
    detection_source.add_argument(
        "--detections-dir",
        type=Path,
        help=(
            "Existing detection files; skips the detect step. Read with --input-dir only: a "
            "project counts its own detection files."
        ),
    )
    _add_detect_options(run)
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

    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Read a ``belljar`` command line into the command and the options it names.

    A command line that names an unknown command or option, or leaves out a
    required one, prints what is wrong and exits with status 2.

    Args:
        argv: The words after ``belljar``; those of the running process when
            not given.
    """
    return _build_parser().parse_args(argv)


def _load_config(path: Path | None) -> BelljarConfig:
    if path is None:
        return BelljarConfig()
    return BelljarConfig.load(path)


def main(argv: Sequence[str] | None = None) -> int:
    """Run one ``belljar`` command and return its exit status.

    The commands are ``max_projection``, ``sharpen``, ``estimate``, ``align``,
    ``detect``, ``count`` and ``collate``, which each run one step on plain
    folders; ``run``, which runs the steps one after another on a folder of
    sections or in a project; ``server``, which serves the desktop app;
    and ``models`` and ``atlas``, which show or download the files the steps
    need. Without a command the help is printed. ``--config`` names a JSON
    file of settings and ``--log-level`` sets how much is logged, to stderr.

    Args:
        argv: The words after ``belljar``; those of the running process when
            not given.

    Returns:
        0 when the command succeeded, 1 when it failed or its options or
        settings could not be used.
    """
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

    if (
        args.command == "run"
        and args.project is None
        and (args.input_dir is None or args.output_dir is None)
    ):
        logger.error("run takes --project, or --input-dir with --output-dir")
        return 1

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

    if args.command == "run":
        return _run_full_pipeline(args, config)

    if args.command == "models":
        return _run_models(args, config)

    if args.command == "atlas":
        return _run_atlas(args, config)

    return _run_step(args, config)


if __name__ == "__main__":
    sys.exit(main())
