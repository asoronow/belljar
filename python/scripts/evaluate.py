"""Score an align run, or counts against hand counts.

Usage:
    python scripts/evaluate.py align --align-dir ALIGNED [--input-dir SECTIONS] \\
        [--ground-truth LABELS] [--tissue-masks MASKS] [--pixel-size-um UM] \\
        [--compare OTHER_ALIGNED] [--output OUT]
    python scripts/evaluate.py count --counts OUT/count_results.csv --hand-counts HAND.csv \\
        [--output OUT]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args

from pydantic import ValidationError

from belljar.atlas.structure_groups import StructureGroups
from belljar.config import BelljarConfig
from belljar.pipeline.params import PolaritySetting
from belljar_dev.align_run import evaluate_align, format_evaluation, write_evaluation
from belljar_dev.counts import compare_counts, format_count_comparison, write_count_comparison

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)


def _structure_map(config: BelljarConfig) -> dict[int, dict[str, Any]]:
    """Return the structures of the configured atlas.

    The atlas kept as files has them in the package. A BrainGlobe atlas is
    loaded for them, and fetched first when it is not ready on this machine.

    Raises:
        ValueError: If the atlas cannot be loaded, whatever went wrong in the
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
        raise ValueError(
            f"The structures of the atlas {config.atlas.selected_atlas_name} could not be loaded: "
            f"{type(e).__name__}: {e}"
        ) from e


def _run_align(args: argparse.Namespace, config: BelljarConfig) -> int:
    """Score an align run, print its table and write its files; 1 when nothing was scored."""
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
    except (OSError, ValueError) as e:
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


def _run_count(args: argparse.Namespace, config: BelljarConfig) -> int:
    """Compare counts with hand counts, print the table and write it; 1 when a file is refused."""
    try:
        comparison = compare_counts(args.counts, args.hand_counts, lambda: _structure_map(config))
        if args.output is not None:
            args.output.mkdir(parents=True, exist_ok=True)
            write_count_comparison(comparison, args.output / "count_comparison.csv")
    except (OSError, ValueError) as e:
        logger.error("%s", e)
        return 1
    sys.stdout.write(format_count_comparison(comparison) + "\n")
    if args.output is not None:
        logger.info("Wrote %s", args.output / "count_comparison.csv")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score an align run, or counts against hand counts."
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to a JSON config file (default: built-in defaults).",
    )
    commands = parser.add_subparsers(dest="command", required=True)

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
    align.add_argument(
        "--polarity",
        choices=get_args(PolaritySetting),
        default="auto",
        help=(
            "How the images show their tissue: bright on a dark slide (fluorescence) or dark "
            "on a bright one (brightfield). Decided image by image when left at auto (default). "
            "Read only for a section without a report whose measures are computed from the "
            "pixels; a report states the polarity of its own section."
        ),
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
            "count_results.csv laid out as one block per section and a Totals block is read "
            "by its Totals table, and a CSV table like the hand counts is read as well."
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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command named on the command line.

    Returns:
        The exit code: 1 when the configuration cannot be loaded, a file is
        refused or no section could be scored, otherwise 0.
    """
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )
    try:
        config = BelljarConfig() if args.config is None else BelljarConfig.load(args.config)
    except (OSError, ValidationError) as e:
        logger.error("Could not load config %s: %s", args.config, e)
        return 1
    if args.command == "align":
        return _run_align(args, config)
    return _run_count(args, config)


if __name__ == "__main__":
    sys.exit(main())
