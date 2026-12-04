#!/usr/bin/env python3
"""Run the align step over the registration fixtures and hold the result to their floors.

The fixtures are a folder of sections outside the repository, with a manifest
that states for each section where it lies in the atlas and what the previous
version scored on it, and the floors a run has to keep. Each selected section
is written out as an image, taken through the align step with the real atlas
and the real models, and scored: an Allen plate against its hand-drawn
labels, a section of a brain inside the tissue mask stored with it. The Allen
plates are then aligned a second time with the atlas cut switched off, for
the floor that compares the two.

The whole set takes about an hour. Nothing is downloaded: the atlas files and
the weights are read from the Belljar home directory given, the decoded atlas
is kept under it, and everything else is written under the output directory.

Usage:
    python scripts/run_registration_fixtures.py --home HOME --output OUT
    python scripts/run_registration_fixtures.py --home HOME --output OUT --resume
    python scripts/run_registration_fixtures.py --home HOME --sets allen --limit 2 --no-cut-pass
    python scripts/run_registration_fixtures.py --home HOME --sections allen_281 R309_R309_s004

Output directory:
    work/<group>/         the section images, hand-drawn labels and tissue masks handed over
    aligned/<group>/      the files of the align step
    scores/<group>/       sections.csv and summary.json of ``belljar evaluate align``
    sections.csv          one row per section: what it scored, what the previous version did
    floors.json           every floor with its measured value, its bound and whether it holds
    floors.md             the same as a table, with the check flags and the timing

The groups are ``allen``, ``brains`` and ``allen_no_cut``. The exit code is 0
when every floor that could be measured holds and every selected section was
aligned and scored, 1 when a floor fails or a section is missing, and 2 when
the run could not start.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

import belljar
from belljar.atlas.factory import create_atlas_provider
from belljar.config import AlignConfig, AtlasCutConfig, BelljarConfig, DenseRegistrationConfig
from belljar.evaluation.align_run import evaluate_align, write_evaluation
from belljar.evaluation.structures import StructureGroups
from belljar.pipeline.align import AlignStep
from belljar.pipeline.params import AlignParams
from belljar.types import SliceAlignment

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

FIXTURES_ENV = "BELLJAR_FIXTURES"
ALLEN = "allen"
BRAINS = ("R219", "R236", "R309")
DAMAGED_BRAIN = "R309"
CUT_CANDIDATES = ("cut", "cut_refit")
WHOLE_REGION = "A"

SECTION_COLUMNS = (
    "key",
    "set",
    "plate",
    "region",
    "method",
    "candidate",
    "cut_px",
    "damage",
    "outline",
    "coverage",
    "mean_dice",
    "mean_dice_no_cut",
    "jaggedness_px",
    "v10_dice",
    "v10_outline",
    "check_folding",
    "check_position",
    "seconds",
)


@dataclass(frozen=True)
class FloorCheck:
    """One floor of the manifest against what a run measured.

    Attributes:
        name: Key of the floor in the manifest.
        measured: The value the floor bounds; None when no selected section
            counts towards it.
        bound: The bound, as it reads in a table: ``>= 0.77``.
        passed: Whether the measured value keeps the bound; None when there
            is no measured value.
        counted: What the value was measured over, and the section that
            decided it where one did.
    """

    name: str
    measured: float | None
    bound: str
    passed: bool | None
    counted: str

    @property
    def outcome(self) -> str:
        """``pass``, ``FAIL`` or ``not measured``."""
        if self.passed is None:
            return "not measured"
        return "pass" if self.passed else "FAIL"


def default_fixtures_dir() -> Path:
    """The registration fixtures: under ``$BELLJAR_FIXTURES``, or ``~/.belljar/fixtures``."""
    root = os.environ.get(FIXTURES_ENV)
    base = Path(root).expanduser() if root else Path.home() / ".belljar" / "fixtures"
    return base / "registration"


def select_sections(
    manifest: Mapping[str, Any],
    sets: Sequence[str] | None = None,
    sections: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[str]:
    """The keys of the sections to run, in the order of the manifest.

    Args:
        manifest: The fixture manifest.
        sets: Names of sets whose sections are all selected.
        sections: Keys of single sections selected besides.
        limit: Most sections to keep, from the start of the selection.

    Returns:
        Every section of the manifest when neither sets nor sections are
        named, otherwise the sections of the sets named and the sections
        named, cut down to the limit.

    Raises:
        ValueError: If a set or a section named is not in the manifest, or
            the limit is below 1.
    """
    rows = manifest["sections"]
    known_sets = list(dict.fromkeys(row["set"] for row in rows.values()))
    unknown = [name for name in sets or () if name not in known_sets]
    if unknown:
        raise ValueError(
            f"no set named {', '.join(unknown)} in the manifest; it has {', '.join(known_sets)}"
        )
    unknown = [key for key in sections or () if key not in rows]
    if unknown:
        raise ValueError(f"no section named {', '.join(unknown)} in the manifest")
    if limit is not None and limit < 1:
        raise ValueError(f"the limit has to be 1 or more, got {limit}")
    if not sets and not sections:
        selected = list(rows)
    else:
        selected = [
            key
            for key, row in rows.items()
            if row["set"] in (sets or ()) or key in (sections or ())
        ]
    return selected[:limit]


def alignment_of(key: str, row: Mapping[str, Any]) -> SliceAlignment:
    """Where the manifest states a section lies in the atlas.

    The reference offset the manifest names is left out: the Nissl file of
    the atlas has it applied.
    """
    stated = row["slice"]
    return SliceAlignment(
        section_name=key,
        ap_position=stated["ap"],
        x_angle=stated["x_angle"],
        y_angle=stated["y_angle"],
        region=stated["region"],
        hemisphere=stated["hemisphere"],
        tilt_model=stated.get("tilt", "linear"),
    )


def section_row(
    key: str,
    manifest_row: Mapping[str, Any],
    scores: Mapping[str, Any],
    report: Mapping[str, Any],
    mean_dice_no_cut: float | None = None,
) -> dict[str, Any]:
    """One row of the table of sections, with the columns of ``SECTION_COLUMNS``.

    Args:
        key: Key of the section in the manifest.
        manifest_row: Its row there.
        scores: Its row of the evaluation of the align run.
        report: Its report of the align step.
        mean_dice_no_cut: Mean Dice of the plate with the atlas cut switched
            off, when that pass was run.
    """
    dense = report.get("alignment") or {}
    recorded = manifest_row.get("v10", {})
    return {
        "key": key,
        "set": manifest_row["set"],
        "plate": Path(manifest_row["file"]).stem,
        "region": manifest_row["slice"]["region"],
        "method": scores["method"],
        "candidate": scores["candidate"],
        "cut_px": dense.get("cut_px"),
        "damage": dense.get("damage"),
        "outline": scores["outline"],
        "coverage": scores["coverage"],
        "mean_dice": scores.get("mean_dice"),
        "mean_dice_no_cut": mean_dice_no_cut,
        "jaggedness_px": scores.get("jaggedness_px"),
        "v10_dice": recorded.get("dice"),
        "v10_outline": recorded.get("outline"),
        "check_folding": scores["check_folding"],
        "check_position": scores["check_position"],
        "seconds": scores["seconds"],
    }


def check_floors(rows: Sequence[Mapping[str, Any]], floors: Mapping[str, Any]) -> list[FloorCheck]:
    """Hold the sections of a run to the floors of the manifest.

    Each floor is measured over the rows that count towards it and have the
    value it reads; a floor no row counts towards is not measured, and
    neither passes nor fails.

    Args:
        rows: One row per section, as :func:`section_row` makes them.
        floors: The ``floors`` block of the manifest. A floor it holds as
            false is left out.

    Returns:
        One check per floor, in the order of the manifest. A floor this
        script has no rule for is among them, not measured.
    """
    plates = [row for row in rows if row["set"] == ALLEN]
    brains = [row for row in rows if row["set"] in BRAINS]
    damaged_brain = [row for row in brains if row["set"] == DAMAGED_BRAIN]
    checks: list[FloorCheck] = []

    def at_least(name: str, measured: float | None, counted: str) -> None:
        bound = floors[name]
        passed = None if measured is None else measured >= bound
        checks.append(FloorCheck(name, measured, f">= {bound}", passed, counted))

    def at_most(name: str, measured: float | None, counted: str) -> None:
        bound = floors[name]
        passed = None if measured is None else measured <= bound
        checks.append(FloorCheck(name, measured, f"<= {bound}", passed, counted))

    def not_below_recorded(name: str, margins: dict[str, float], counted: str) -> None:
        if not margins:
            checks.append(FloorCheck(name, None, ">= 0", None, counted))
            return
        worst = min(margins, key=lambda key: margins[key])
        below = sum(margin < 0 for margin in margins.values())
        said = f"{counted}; {below} below; the lowest margin is that of {worst}"
        checks.append(FloorCheck(name, margins[worst], ">= 0", margins[worst] >= 0, said))

    for name in floors:
        if floors[name] is False:
            continue
        if name == "allen_mean_dice_min":
            dice = _values(plates, "mean_dice")
            at_least(
                name, _mean(dice), f"mean of the mean Dice of {_some(len(dice), 'Allen plate')}"
            )
        elif name == "allen_no_plate_below_v10":
            margins = _margins(plates, "mean_dice", "v10_dice")
            not_below_recorded(
                name,
                margins,
                f"mean Dice less the v10 Dice, of {_some(len(margins), 'Allen plate')}",
            )
        elif name == "allen_jaggedness_max_px":
            jagged = _values(plates, "jaggedness_px")
            counted = f"mean jaggedness of {_some(len(jagged), 'Allen plate')}"
            if jagged:
                largest = max(jagged, key=lambda key: jagged[key])
                counted += f"; the largest is {jagged[largest]:.3f} on {largest}"
            at_most(name, _mean(jagged), counted)
        elif name == "r309_mean_outline_min":
            outline = _values(damaged_brain, "outline")
            at_least(
                name,
                _mean(outline),
                f"mean outline Dice of {_some(len(outline), DAMAGED_BRAIN + ' section')}",
            )
        elif name == "r309_damaged_cut_outline_min":
            chosen = [row for row in damaged_brain if row["candidate"] in CUT_CANDIDATES]
            outline = _values(chosen, "outline")
            at_least(
                name,
                _mean(outline),
                f"mean outline Dice of {len(outline)} of "
                f"{_some(len(damaged_brain), DAMAGED_BRAIN + ' section')}: those whose labels "
                "came from a registration to the cut atlas",
            )
        elif name == "r309_coverage_min_every_section":
            coverage = _values(damaged_brain, "coverage")
            counted = f"lowest coverage of {_some(len(coverage), DAMAGED_BRAIN + ' section')}"
            if coverage:
                counted += f", on {min(coverage, key=lambda key: coverage[key])}"
            at_least(name, min(coverage.values(), default=None), counted)
        elif name == "brains_mean_outline_min":
            outline = _values(brains, "outline")
            at_least(
                name,
                _mean(outline),
                f"mean outline Dice of {_some(len(outline), 'section')} of {', '.join(BRAINS)}",
            )
        elif name == "brains_outline_not_below_v10":
            comparable = [row for row in brains if row["region"] == WHOLE_REGION]
            margins = _margins(comparable, "outline", "v10_outline")
            not_below_recorded(
                name,
                margins,
                f"outline Dice less the v10 outline Dice, of {_some(len(margins), 'section')} "
                f"of the brains; left out for being restricted to a region: "
                f"{len(brains) - len(comparable)}",
            )
        elif name == "cut_fires_on_no_untouched_plate_except":
            allowed = set(floors[name])
            judged = [row for row in plates if row["candidate"] is not None]
            chosen = [row["plate"] for row in judged if row["candidate"] in CUT_CANDIDATES]
            only_made = [
                row["plate"]
                for row in judged
                if row["candidate"] not in CUT_CANDIDATES and row["cut_px"]
            ]
            unexpected = [plate for plate in chosen if plate not in allowed]
            counted = (
                f"plates, of {_some(len(judged), 'Allen plate')}, whose labels came from a "
                f"registration to the cut atlas and are not among "
                f"{', '.join(sorted(allowed)) or 'none'}: "
                f"{', '.join(unexpected) or 'none'}; chosen on {', '.join(chosen) or 'none'}; "
                f"cut and kept to the whole atlas on {', '.join(only_made) or 'none'}"
            )
            if judged:
                checks.append(
                    FloorCheck(name, float(len(unexpected)), "= 0", not unexpected, counted)
                )
            else:
                checks.append(FloorCheck(name, None, "= 0", None, counted))
        elif name == "untouched_plates_cut_on_vs_off_dice_within":
            both = [
                row
                for row in plates
                if row["mean_dice"] is not None and row["mean_dice_no_cut"] is not None
            ]
            with_cut = _mean(_values(both, "mean_dice"))
            without = _mean(_values(both, "mean_dice_no_cut"))
            counted = (
                "distance between the means of the mean Dice of "
                f"{_some(len(both), 'Allen plate')}"
            )
            difference = None
            if with_cut is not None and without is not None:
                difference = abs(with_cut - without)
                counted += f": {with_cut:.4f} with the cut, {without:.4f} without"
            at_most(name, difference, counted)
        else:
            checks.append(
                FloorCheck(name, None, str(floors[name]), None, "this script has no rule for it")
            )
    return checks


def exit_code(checks: Sequence[FloorCheck], failed: Mapping[str, str]) -> int:
    """0 when no floor fails and no section is missing, otherwise 1."""
    return 1 if failed or any(check.passed is False for check in checks) else 0


def sections_table(rows: Sequence[Mapping[str, Any]]) -> list[list[str]]:
    """The sections as rows of text under the names of ``SECTION_COLUMNS``."""
    return [
        list(SECTION_COLUMNS),
        *([_text(row[column]) for column in SECTION_COLUMNS] for row in rows),
    ]


def floors_table(checks: Sequence[FloorCheck]) -> list[list[str]]:
    """The floors as rows of text under a row of headings."""
    table = [["floor", "measured", "bound", "outcome", "counted"]]
    for check in checks:
        measured = "-" if check.measured is None else f"{check.measured:.4f}"
        table.append([check.name, measured, check.bound, check.outcome, check.counted])
    return table


def markdown(
    checks: Sequence[FloorCheck],
    rows: Sequence[Mapping[str, Any]],
    failed: Mapping[str, str],
    selection: str,
) -> str:
    """The floors, the check flags, the timing and the sections of a run as a Markdown page."""
    lines = ["# Registration fixtures", "", selection, "", "## Floors", ""]
    lines += _markdown_table(floors_table(checks))
    lines += ["", "## Check flags", ""]
    for flag in ("check_folding", "check_position"):
        raised = [row["key"] for row in rows if row[flag]]
        lines.append(f"- `{flag}`: {len(raised)} of {len(rows)}" + _listed(raised))
    seconds = [row["seconds"] for row in rows if row["seconds"] is not None]
    if seconds:
        lines += [
            "",
            "## Timing",
            "",
            f"{sum(seconds):.0f} s over {_some(len(seconds), 'section')}: "
            f"{statistics.fmean(seconds):.1f} s a section on average, "
            f"{max(seconds):.1f} s at most.",
        ]
    if failed:
        lines += ["", "## Sections that were not aligned or scored", ""]
        lines += [f"- `{key}`: {reason}" for key, reason in failed.items()]
    lines += ["", "## Sections", ""]
    lines += _markdown_table(sections_table(rows))
    return "\n".join(lines) + "\n"


def refuse_output_dir(output: Path, fixtures: Path) -> str | None:
    """Why a directory may not be written into, or None when it may.

    The run writes nothing into the Belljar home directory of the user or
    into the fixtures.
    """
    resolved = output.expanduser().resolve()
    for kept, what in (
        (Path.home() / ".belljar", "the Belljar home directory"),
        (fixtures, "the fixtures"),
    ):
        if resolved == kept.resolve() or kept.resolve() in resolved.parents:
            return f"the output directory {output} lies inside {what}, {kept}"
    return None


def _values(rows: Sequence[Mapping[str, Any]], column: str) -> dict[str, float]:
    """The value of a column per section key, for the rows that have one."""
    return {row["key"]: row[column] for row in rows if row[column] is not None}


def _margins(rows: Sequence[Mapping[str, Any]], column: str, recorded: str) -> dict[str, float]:
    """How far a column lies above the recorded one, per section key that has both."""
    return {
        row["key"]: row[column] - row[recorded]
        for row in rows
        if row[column] is not None and row[recorded] is not None
    }


def _mean(values: Mapping[str, float]) -> float | None:
    return statistics.fmean(values.values()) if values else None


def _some(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _listed(keys: Sequence[str]) -> str:
    return f" ({', '.join(keys)})" if keys else ""


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _markdown_table(table: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(table[0]) + " |", "|" + " --- |" * len(table[0])]
    return lines + ["| " + " | ".join(row) + " |" for row in table[1:]]


def _aligned(table: Sequence[Sequence[str]]) -> str:
    widths = [max(len(row[index]) for row in table) for index in range(len(table[0]))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in table
    )


def _named(key: str, group: str) -> str:
    """A section as the list of missing sections names it: with the pass, for the second one."""
    return f"{key} (without the cut)" if group == "allen_no_cut" else key


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _write_inputs(
    fixtures: Path, manifest: Mapping[str, Any], keys: Sequence[str], work: Path
) -> None:
    """Write the image of each section, and its hand-drawn labels or tissue mask, under ``work``."""
    for folder in ("sections", "hand_labels", "tissue_masks"):
        (work / folder).mkdir(parents=True, exist_ok=True)
    for key in keys:
        with np.load(fixtures / manifest["sections"][key]["file"]) as arrays:
            if not cv2.imwrite(str(work / "sections" / f"{key}.png"), arrays["tissue"]):
                raise OSError(f"the image of {key} could not be written under {work}")
            if "hand_labels" in arrays.files:
                np.save(work / "hand_labels" / f"{key}.npy", arrays["hand_labels"])
            if "tissue_mask" in arrays.files:
                np.save(work / "tissue_masks" / f"{key}.npy", arrays["tissue_mask"])


def _report(aligned: Path, key: str) -> dict[str, Any] | None:
    path = aligned / f"Report_{key}.json"
    if not path.is_file() or not (aligned / f"Annotation_{key}.npy").is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _align(
    config: BelljarConfig,
    manifest: Mapping[str, Any],
    keys: Sequence[str],
    sections_dir: Path,
    aligned: Path,
    resume: bool,
) -> dict[str, str]:
    """Take the sections through the align step; return why each one that failed did.

    With ``resume``, a section whose labels and report are in ``aligned``
    is left as it is.

    Raises:
        RuntimeError: If the step could not run at all.
    """
    aligned.mkdir(parents=True, exist_ok=True)
    pending = [key for key in keys if not (resume and _report(aligned, key) is not None)]
    if len(pending) < len(keys):
        _say(f"there already: {len(keys) - len(pending)} of {_some(len(keys), 'section')}")
    if not pending:
        return {}

    last_message = ""

    def progress(current: int, total: int, message: str) -> None:
        # The decoding of the atlas reports many times under one message.
        nonlocal last_message
        if message != last_message:
            last_message = message
            numbered = message.startswith("Registering")
            _say(f"[{current + 1}/{total}] {message}" if numbered else message)

    params = AlignParams(
        input_dir=sections_dir,
        output_dir=aligned,
        alignments=[alignment_of(key, manifest["sections"][key]) for key in pending],
        polarity="fluorescence",
    )
    result = AlignStep(config).run(progress, params)
    if not result.success and not result.warnings:
        raise RuntimeError("; ".join(result.errors))
    failed: dict[str, str] = {}
    for key in pending:
        if _report(aligned, key) is None:
            warned = [w for w in result.warnings if f" {key}:" in w or w.endswith(f" {key}")]
            failed[key] = warned[0] if warned else "it was not aligned"
    return failed


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the align step over the registration fixtures and check their floors."
    )
    parser.add_argument(
        "--home",
        type=Path,
        default=BelljarConfig().home_dir,
        help=(
            "Belljar home directory to run in: the atlas files are read from nrrd/ and the "
            "weights from models/ under it, and the decoded atlas is kept in atlas_cache/ "
            "under it (default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--fixtures",
        type=Path,
        default=default_fixtures_dir(),
        help="Folder of the registration fixtures, with manifest.json (default: %(default)s).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Directory the run writes into; it may not lie inside ~/.belljar or the fixtures "
            "(default: a new directory under the scratch directory of the system)."
        ),
    )
    parser.add_argument("--sets", nargs="+", default=None, help="Sets to run, by name.")
    parser.add_argument(
        "--sections",
        nargs="+",
        default=None,
        help="Sections to run besides, by their keys in the manifest.",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Run the first N sections of the selection."
    )
    parser.add_argument(
        "--exact",
        action="store_true",
        help="Run the ITK fits on one thread, so that a repeated run gives the same labels.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Leave the sections whose labels and report are in the output directory as they are.",
    )
    parser.add_argument(
        "--no-cut-pass",
        action="store_true",
        help="Skip the second pass over the Allen plates, with the atlas cut switched off.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse(argv)
    started = time.perf_counter()
    try:
        manifest = json.loads((args.fixtures / "manifest.json").read_text(encoding="utf-8"))
        keys = select_sections(manifest, args.sets, args.sections, args.limit)
    except (OSError, ValueError) as error:
        _say(f"The fixtures could not be read: {error}")
        return 2
    output = args.output
    if output is None:
        output = Path(tempfile.mkdtemp(prefix="belljar-registration-fixtures-"))
    refusal = refuse_output_dir(output, args.fixtures)
    if refusal is not None:
        _say(refusal)
        return 2
    output.mkdir(parents=True, exist_ok=True)
    settings = {"exact": args.exact, "belljar_version": belljar.__version__}
    settings_file = output / "settings.json"
    if args.resume and settings_file.is_file():
        earlier = json.loads(settings_file.read_text(encoding="utf-8"))
        if earlier != settings:
            _say(f"{output} holds a run with {earlier}, and this one has {settings}")
            return 2
    settings_file.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    sections = manifest["sections"]
    plates = [key for key in keys if sections[key]["set"] == ALLEN]
    brains = [key for key in keys if sections[key]["set"] != ALLEN]
    selection = (
        f"{len(keys)} of {_some(len(sections), 'section')}: {_some(len(plates), 'Allen plate')} "
        f"and {_some(len(brains), 'section')} of brains; exact {'on' if args.exact else 'off'}; "
        f"belljar {belljar.__version__}."
    )
    _say(f"{selection} Writing into {output}")

    config = BelljarConfig(
        home_dir=args.home,
        dense_registration=DenseRegistrationConfig(exact=args.exact),
        align=AlignConfig(fetch_weights=False, classical_fallback=False),
    )
    without_cut = config.model_copy(update={"atlas_cut": AtlasCutConfig(enabled=False)})
    groups = StructureGroups.from_structure_map(create_atlas_provider(config).structure_map)
    passes = [("allen", plates, config), ("brains", brains, config)]
    if not args.no_cut_pass:
        passes.append(("allen_no_cut", plates, without_cut))

    failed: dict[str, str] = {}
    scored: dict[str, dict[str, dict[str, Any]]] = {}
    for group, group_keys, group_config in passes:
        if not group_keys:
            continue
        work, aligned = output / "work" / group, output / "aligned" / group
        _say(f"== {group}: {_some(len(group_keys), 'section')}")
        try:
            _write_inputs(args.fixtures, manifest, group_keys, work)
            not_aligned = _align(
                group_config, manifest, group_keys, work / "sections", aligned, args.resume
            )
            if len(not_aligned) == len(group_keys):
                failed.update({_named(key, group): why for key, why in not_aligned.items()})
                continue
            for_plates = group != "brains"
            evaluation = evaluate_align(
                aligned,
                groups,
                images_dir=work / "sections",
                ground_truth_dir=work / "hand_labels" if for_plates else None,
                tissue_masks_dir=None if for_plates else work / "tissue_masks",
            )
        except (OSError, ValueError, RuntimeError) as error:
            _say(f"The pass over {group} could not run: {error}")
            return 2
        write_evaluation(evaluation, output / "scores" / group)
        scored[group] = {
            row["section"]: row for row in evaluation.rows if row["section"] in group_keys
        }
        for key in group_keys:
            if key not in scored[group]:
                reason = not_aligned.get(key) or evaluation.skipped.get(key, "it was not scored")
                failed[_named(key, group)] = reason

    rows = []
    for group in ("allen", "brains"):
        for key, scores in scored.get(group, {}).items():
            no_cut = scored.get("allen_no_cut", {}).get(key, {}).get("mean_dice")
            report = _report(output / "aligned" / group, key) or {}
            rows.append(section_row(key, sections[key], scores, report, no_cut))
    rows.sort(key=lambda row: keys.index(row["key"]))
    checks = check_floors(rows, manifest["floors"])
    flags = {
        flag: [row["key"] for row in rows if row[flag]]
        for flag in ("check_folding", "check_position")
    }

    with (output / "sections.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(SECTION_COLUMNS)
        for row in rows:
            writer.writerow([_csv_cell(row[column]) for column in SECTION_COLUMNS])
    summary = {
        "fixtures": str(args.fixtures),
        "output": str(output),
        "exact": args.exact,
        "cut_pass": not args.no_cut_pass,
        "belljar_version": belljar.__version__,
        "sections_selected": len(keys),
        "sections_in_manifest": len(sections),
        "sections_scored": len(rows),
        "failed": failed,
        "flags": flags,
        "seconds": {row["key"]: row["seconds"] for row in rows},
        "floors": [{**asdict(check), "outcome": check.outcome} for check in checks],
    }
    (output / "floors.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "floors.md").write_text(markdown(checks, rows, failed, selection), encoding="utf-8")

    print(_aligned(sections_table(rows)))
    print()
    print(_aligned(floors_table(checks)))
    print()
    for flag, raised in flags.items():
        print(f"{flag}: {len(raised)} of {len(rows)}{_listed(raised)}")
    for key, reason in failed.items():
        print(f"missing {key}: {reason}")
    print(f"{time.perf_counter() - started:.0f} s in all; the files are in {output}")
    return exit_code(checks, failed)


if __name__ == "__main__":
    sys.exit(main())
