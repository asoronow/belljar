#!/usr/bin/env python3
"""Run the align step over the registration fixtures and hold the result to their floors.

The fixtures are a folder of sections outside the repository, with a manifest
that states for each section where it lies in the atlas and what the previous
version scored on it, and the floors a run has to keep. Each selected section
is written out as an image, taken through the align step with the real atlas
and the real models, and scored: an Allen plate against its hand-drawn
labels, a section of a brain inside the tissue mask stored with it. A torn
plate is an Allen plate of which a piece was cut out and moved aside; it is
scored against its hand-drawn labels as the Allen plates are, and by the
share of its channel, the empty strip the tear left between the piece and
the rest of the section, that carries a label after the alignment. The
alignment keeps the labels of ventricles on gaps, so that share need not be
zero. The Allen plates and the torn plates are then aligned a second time
with the atlas cut switched off, for the floors that compare the two.

The whole set takes over an hour. Nothing is downloaded: the atlas files and
the weights are read from the Belljar home directory given, the decoded atlas
is written under it, and everything else is written under the output
directory.

Usage:
    python scripts/run_registration_fixtures.py --home HOME --output OUT
    python scripts/run_registration_fixtures.py --home HOME --output OUT --resume
    python scripts/run_registration_fixtures.py --output OUT --score-only
    python scripts/run_registration_fixtures.py --home HOME --sets allen --limit 2 --no-cut-pass
    python scripts/run_registration_fixtures.py --home HOME --sets torn --settings FILE
    python scripts/run_registration_fixtures.py --home HOME --sections allen_281 R309_R309_s004

Output directory:
    settings.json         what identifies the run, which a resume is held to
    work/<group>/         the section images, hand-drawn labels and tissue masks handed over
    aligned/<group>/      the files of the align step
    scores/<group>/       sections.csv and summary.json of ``belljar evaluate align``
    sections.csv          one row per section: what it scored, what the previous version did
    floors.json           every floor with its measured value, its bound and whether it holds
    floors.md             the same as a table, with the check flags and the timing

The groups are ``allen``, ``brains``, ``torn``, ``allen_no_cut`` and
``torn_no_cut``.

``--settings FILE`` names a JSON file of settings that take the place of the
defaults of the package, nested as the configuration nests them::

    {"atlas_cut": {"polish_both_candidates": true}}

A setting there is none of is refused, and so is a value a setting cannot
take. The home directory, the exact switch, the fetching of weights and the
classical fallback are set by the run itself and may not be named.

A run is identified by the exact switch, the version of the package, its
settings (the configuration of the registration without the home directory,
with what a settings file put in the place of its defaults, and the
polarity), the weight files and the atlas files it reads, and for
each section its row of the manifest and its fixture file. ``--resume`` aligns the sections that are
not in the output directory yet and refuses to go on when any of those differ
from what ``settings.json`` records, or when the directory holds aligned
sections the record does not cover. ``--score-only`` aligns nothing and
compares nothing: it scores what the directory holds and names the selected
sections it does not hold.

The sections are scored from the ``.tif`` labels the align step writes, and
from the ``.npy`` labels an earlier version of it wrote where a section has
no ``.tif``. A
``.pkl`` file found among the aligned files is not opened, since loading a
pickle runs the code it holds; it is named in the output as a file that was
not read. Aligned files of sections that are not selected, which an earlier
run with another selection leaves behind, are not scored either: the scores
of a pass hold the selected sections alone, and the others are listed once
as present and not scored.

The two floors that compare with the previous version state an allowance: the
most by which the mean Dice of a plate, or the outline Dice of a section of a
brain, may lie below what the previous version scored on it. What they
measure is the largest shortfall, the score of the previous version less
that of this run, which is above zero for a section that came out below.
Neither they nor the floors of the untouched plates count a torn plate.

The torn plates have three floors of their own: the most by which their mean
Dice with the cut may lie below that without it, the number of them whose
labels may come from another registration than one to the cut atlas, and the
largest share of a channel that may carry a label.

A floor fails when its value breaks its bound, and when a selected section
that counts towards it has no value. Over the whole manifest a floor that
could not be measured fails as well; over a part of it such a floor is shown
as not measured. A run over the whole manifest with ``--no-cut-pass``
therefore fails: the floors that compare the plates with the cut and without
it have nothing to be measured on. A floor this script checks and the
manifest does not state is measured and shown with its value, not judged;
over the whole manifest it fails. The exit code is 0 when no floor fails and every selected
section was aligned and scored, 1 when a floor fails or a section is missing,
and 2 when the run could not start.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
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
from pydantic import ValidationError

import belljar
from belljar.atlas.factory import create_atlas_provider
from belljar.config import BelljarConfig
from belljar.evaluation.align_run import evaluate_align, write_evaluation
from belljar.evaluation.structures import StructureGroups
from belljar.pipeline.align import AlignStep
from belljar.pipeline.count import load_annotation
from belljar.pipeline.params import AlignParams
from belljar.pipeline.progress import NoProgress
from belljar.registration.weights import REGISTRATION_WEIGHTS
from belljar.types import SliceAlignment

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from belljar.atlas.source import AtlasSource

FIXTURES_ENV = "BELLJAR_FIXTURES"
ALLEN = "allen"
TORN = "torn"
# The sets scored against hand-drawn labels. Each is a group of its own and is aligned a second
# time without the cut; every other set is a brain.
HAND_LABELLED = (ALLEN, TORN)
BRAINS_GROUP = "brains"
NO_CUT_SUFFIX = "_no_cut"
BRAINS = ("R219", "R236", "R309")
DAMAGED_BRAIN = "R309"
CUT_CANDIDATES = ("cut", "cut_refit")
WHOLE_REGION = "A"
MARGIN_TOLERANCE = 1e-9
SETTINGS_FILE = "settings.json"
# The fixture images are stored with bright tissue, whatever their sections were imaged in.
POLARITY = "fluorescence"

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
    "labels_on_channel_share",
    "jaggedness_px",
    "previous_dice",
    "previous_outline",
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
            counts towards it with a value.
        bound: The bound, as it reads in a table: ``>= 0.77``.
        passed: Whether the floor holds. False as well when a section that
            counts towards it has no value, when the manifest states a bound
            that cannot be used, and, over the whole manifest, when there is
            no measured value or the manifest does not state the floor. None
            over a part of the manifest when there is no measured value or
            no stated bound to hold it to.
        counted: What the value was measured over, the section that decided
            it where one did, and why the floor fails where its value does
            not say.
    """

    name: str
    measured: float | None
    bound: str
    passed: bool | None
    counted: str

    @property
    def outcome(self) -> str:
        """``pass``, ``FAIL``, ``not measured``, or ``not judged`` for a value without a bound."""
        if self.passed is None:
            return "not measured" if self.measured is None else "not judged"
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


def manifest_problems(manifest: Any, keys: Sequence[str] | None = None) -> list[str]:
    """Name what in a manifest this script cannot read.

    Args:
        manifest: What ``manifest.json`` holds.
        keys: The selected sections. Without them, the shape every run reads
            is checked: ``sections``, a mapping of rows that each name their
            ``set``, and ``floors``, a mapping. With them, the rows of those
            sections: ``file``, ``v10`` where there is one, and under
            ``slice`` every key :func:`alignment_of` reads, each of its type.

    Returns:
        One line per problem, naming the section and the key; empty when the
        manifest can be read.
    """
    if keys is None:
        if not isinstance(manifest, dict):
            return ["it does not hold a mapping"]
        problems = [
            f"{name} is {_kind(manifest.get(name))}, where a mapping is expected"
            for name in ("sections", "floors")
            if not isinstance(manifest.get(name), dict)
        ]
        rows = manifest.get("sections")
        for key, row in rows.items() if isinstance(rows, dict) else ():
            if not isinstance(row, dict):
                problems.append(f"section {key} is {_kind(row)}, where a mapping is expected")
            elif not _is_a(row.get("set"), "a name"):
                problems.append(
                    f"section {key}: set is {_kind(row.get('set'))}, where a name is expected"
                )
        return problems
    problems = []
    for key in keys:
        row = manifest["sections"][key]
        stated = row.get("slice")
        read = [
            ("file", row.get("file"), "a file name"),
            ("v10", row.get("v10", {}), "a mapping"),
            ("slice", stated, "a mapping"),
        ]
        if isinstance(stated, dict):
            read += [
                (f"slice.{name}", stated.get(name, default), expected)
                for name, expected, default in _SLICE_KEYS
            ]
        problems += [
            f"section {key}: {name} is {_kind(value)}, where {expected} is expected"
            for name, value, expected in read
            if not _is_a(value, expected)
        ]
    return problems


# The keys of a slice, what each holds, and what stands in for one the manifest may leave out.
_SLICE_KEYS = (
    ("ap", "a number", None),
    ("x_angle", "a number", None),
    ("y_angle", "a number", None),
    ("region", "a name", None),
    ("hemisphere", "a name", None),
    ("tilt", "rotation or linear", "linear"),
)


def _is_a(value: Any, expected: str) -> bool:
    if expected == "a number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    if expected == "a mapping":
        return isinstance(value, dict)
    if expected == "rotation or linear":
        return value in ("rotation", "linear")
    return isinstance(value, str) and value != ""


def _kind(value: Any) -> str:
    """A value as a message names it: missing, or itself."""
    return "missing" if value is None else repr(value)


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
    scores: Mapping[str, Any] | None = None,
    report: Mapping[str, Any] | None = None,
    mean_dice_no_cut: float | None = None,
    labels_on_channel_share: float | None = None,
) -> dict[str, Any]:
    """One row of the table of sections, with the columns of ``SECTION_COLUMNS``.

    Args:
        key: Key of the section in the manifest.
        manifest_row: Its row there.
        scores: Its row of the evaluation of the align run; None for a
            section that was not aligned or not scored, whose row then holds
            what the manifest states and nothing else.
        report: Its report of the align step.
        mean_dice_no_cut: Mean Dice of the plate with the atlas cut switched
            off, when that pass was run.
        labels_on_channel_share: Share of the channel of a torn plate that
            carries a label, as :func:`labelled_share_of_channel` gives it.
    """
    scores = scores or {}
    dense = (report or {}).get("alignment") or {}
    recorded = manifest_row.get("v10", {})
    return {
        "key": key,
        "set": manifest_row["set"],
        "plate": Path(manifest_row["file"]).stem,
        "region": manifest_row["slice"]["region"],
        "method": scores.get("method"),
        "candidate": scores.get("candidate"),
        "cut_px": dense.get("cut_px"),
        "damage": dense.get("damage"),
        "outline": scores.get("outline"),
        "coverage": scores.get("coverage"),
        "mean_dice": scores.get("mean_dice"),
        "mean_dice_no_cut": mean_dice_no_cut,
        "labels_on_channel_share": labels_on_channel_share,
        "jaggedness_px": scores.get("jaggedness_px"),
        "previous_dice": recorded.get("dice"),
        "previous_outline": recorded.get("outline"),
        "check_folding": scores.get("check_folding"),
        "check_position": scores.get("check_position"),
        "seconds": scores.get("seconds"),
    }


def labelled_share_of_channel(labels: np.ndarray, channel: np.ndarray) -> float:
    """The share of the pixels of a channel that carry a label.

    The alignment keeps the labels of ventricles on gaps, so the share of a
    section whose channel was found whole is above zero where a ventricle
    lies on it.

    Args:
        labels: Labels of the aligned section.
        channel: The empty channel a tear left in the section, of the shape
            of ``labels``.

    Raises:
        ValueError: If the two do not have one shape, or the channel is
            empty.
    """
    if labels.shape != channel.shape:
        raise ValueError(
            f"the labels have shape {labels.shape} but the channel has shape {channel.shape}"
        )
    if not channel.any():
        raise ValueError("the channel marks no pixel")
    return float((labels[channel] > 0).mean())


def check_floors(
    rows: Sequence[Mapping[str, Any]], floors: Mapping[str, Any], whole_manifest: bool = False
) -> list[FloorCheck]:
    """Hold the sections of a run to the floors of the manifest.

    Each floor is measured over the rows that count towards it. A row that
    counts and has no value for it fails the floor, whatever the others
    measure: the floor would otherwise be held by fewer sections than it
    covers. A floor no row counts towards with a value is not measured; that
    fails it over the whole manifest and is only shown over a part of it.

    A floor this script has a rule for and the manifest does not state is
    measured all the same and shown with its value and no bound. Over the
    whole manifest it fails for not being stated.

    Args:
        rows: One row per selected section, as :func:`section_row` makes
            them, the sections that were not scored among them.
        floors: The ``floors`` block of the manifest.
        whole_manifest: Whether the rows are every section of the manifest.

    Returns:
        One check per floor, in the order of the manifest. A floor this
        script has no rule for is among them, not measured, and so is one
        whose bound in the manifest is not of the kind the floor takes,
        which fails. The floors this script has a rule for and the manifest
        does not state follow.
    """
    plates = [row for row in rows if row["set"] == ALLEN]
    torn = [row for row in rows if row["set"] == TORN]
    brains = [row for row in rows if row["set"] in BRAINS]
    damaged_brain = [row for row in brains if row["set"] == DAMAGED_BRAIN]
    checks: list[FloorCheck] = []

    def judge(
        name: str,
        measured: float | None,
        bound: str,
        holds: bool | None,
        counted: str,
        lacking: Sequence[str] = (),
    ) -> None:
        passed = holds
        if lacking:
            passed = False
            counted += f"; fails for having no value for {', '.join(lacking)}"
        elif measured is None and whole_manifest:
            passed = False
            counted += "; fails for not being measured over the whole manifest"
        checks.append(FloorCheck(name, measured, bound, passed, counted))

    def not_stated(name: str, measured: float | None, counted: str) -> None:
        unstated = "the manifest does not state this floor"
        counted = f"{counted}; {unstated}" if counted else unstated
        if whole_manifest:
            counted += "; fails for not being stated over the whole manifest"
        checks.append(
            FloorCheck(name, measured, "not stated", False if whole_manifest else None, counted)
        )

    def hold(
        name: str,
        measured: float | None,
        relation: str,
        counted: str,
        lacking: Sequence[str] = (),
        slack: float = 0.0,
    ) -> None:
        """Judge a value by the number the manifest states for the floor, where it states one."""
        if name not in floors:
            not_stated(name, measured, counted)
            return
        stated = floors[name]
        if measured is None:
            holds = None
        elif relation == _AT_LEAST:
            holds = measured >= stated
        else:
            holds = measured <= stated + slack
        judge(name, measured, f"{relation} {stated}", holds, counted, lacking)

    def below_previous_at_most(
        name: str,
        shortfalls: Mapping[str, float],
        counted: str,
        counting: Sequence[Mapping[str, Any]],
    ) -> None:
        worst = max(shortfalls, key=lambda key: shortfalls[key], default=None)
        if worst is not None:
            if name in floors:
                allowance = floors[name] + MARGIN_TOLERANCE
                below = sum(shortfall > allowance for shortfall in shortfalls.values())
                counted += f"; {below} below by more than the allowance"
            counted += f"; the largest is that of {worst}"
        hold(
            name,
            None if worst is None else shortfalls[worst],
            _AT_MOST,
            counted,
            _lacking(counting, shortfalls),
            MARGIN_TOLERANCE,
        )

    def with_and_without_cut(
        counting: Sequence[Mapping[str, Any]],
    ) -> tuple[int, float | None, float | None, str, list[str]]:
        """The mean Dice with the cut and without it, over the rows scored in both passes.

        Returns:
            The number of those rows; the two means, None without such a row;
            what to add to the text of the floor; and the rows that count
            and are not in both passes. Without any row of the second pass
            the floor is not measured and no row is lacking.
        """
        both = [
            row
            for row in counting
            if row["mean_dice"] is not None and row["mean_dice_no_cut"] is not None
        ]
        second_pass = _values(counting, "mean_dice_no_cut")
        with_cut = _mean(_values(both, "mean_dice"))
        without = _mean(_values(both, "mean_dice_no_cut"))
        said = ""
        if with_cut is not None and without is not None:
            said = f"; {with_cut:.4f} with the cut, {without:.4f} without"
        elif not second_pass:
            said = "; the pass without the cut was not run or not scored"
        lacking = [row["key"] for row in counting if row not in both] if second_pass else []
        return len(both), with_cut, without, said, lacking

    left_out = [name for name in _FLOOR_KINDS if name not in floors]
    for name in (*floors, *left_out):
        kind = _FLOOR_KINDS.get(name)
        if kind is None:
            judge(name, None, str(floors[name]), None, "this script has no rule for it")
            continue
        if name in floors and not _is_of_kind(floors[name], kind):
            unusable = f"the manifest gives {floors[name]!r} where {kind} is expected"
            checks.append(FloorCheck(name, None, str(floors[name]), False, unusable))
            continue
        if name == "allen_mean_dice_min":
            dice = _values(plates, "mean_dice")
            counted = f"mean of the mean Dice of {_some(len(dice), 'Allen plate')}"
            hold(name, _mean(dice), _AT_LEAST, counted, _lacking(plates, dice))
        elif name == "allen_plate_dice_below_v10_max":
            shortfalls = _shortfalls(plates, "mean_dice", "previous_dice")
            below_previous_at_most(
                name,
                shortfalls,
                "largest shortfall of the mean Dice below that of the previous version, of "
                f"{_some(len(shortfalls), 'Allen plate')}",
                plates,
            )
        elif name == "allen_jaggedness_max_px":
            jagged = _values(plates, "jaggedness_px")
            counted = f"mean jaggedness of {_some(len(jagged), 'Allen plate')}"
            if jagged:
                largest = max(jagged, key=lambda key: jagged[key])
                counted += f"; the largest is {jagged[largest]:.3f} on {largest}"
            hold(name, _mean(jagged), _AT_MOST, counted, _lacking(plates, jagged))
        elif name == "r309_mean_outline_min":
            outline = _values(damaged_brain, "outline")
            counted = f"mean outline Dice of {_some(len(outline), DAMAGED_BRAIN + ' section')}"
            hold(name, _mean(outline), _AT_LEAST, counted, _lacking(damaged_brain, outline))
        elif name == "r309_damaged_cut_outline_min":
            chosen = [row for row in damaged_brain if row["candidate"] in CUT_CANDIDATES]
            unknown = [row["key"] for row in damaged_brain if row["candidate"] is None]
            outline = _values(chosen, "outline")
            counted = (
                f"mean outline Dice of {len(outline)} of "
                f"{_some(len(damaged_brain), DAMAGED_BRAIN + ' section')}: those whose labels "
                "came from a registration to the cut atlas"
            )
            lacking = [*unknown, *_lacking(chosen, outline)]
            hold(name, _mean(outline), _AT_LEAST, counted, lacking)
        elif name == "r309_coverage_min_every_section":
            coverage = _values(damaged_brain, "coverage")
            counted = f"lowest coverage of {_some(len(coverage), DAMAGED_BRAIN + ' section')}"
            if coverage:
                counted += f", on {min(coverage, key=lambda key: coverage[key])}"
            lowest = min(coverage.values(), default=None)
            hold(name, lowest, _AT_LEAST, counted, _lacking(damaged_brain, coverage))
        elif name == "brains_mean_outline_min":
            outline = _values(brains, "outline")
            counted = (
                f"mean outline Dice of {_some(len(outline), 'section')} of {', '.join(BRAINS)}"
            )
            hold(name, _mean(outline), _AT_LEAST, counted, _lacking(brains, outline))
        elif name == "brains_outline_below_v10_max":
            comparable = [row for row in brains if row["region"] == WHOLE_REGION]
            shortfalls = _shortfalls(comparable, "outline", "previous_outline")
            below_previous_at_most(
                name,
                shortfalls,
                "largest shortfall of the outline Dice below that of the previous version, of "
                f"{_some(len(shortfalls), 'section')} of the brains; left out for being "
                f"restricted to a region: {len(brains) - len(comparable)}",
                comparable,
            )
        elif name == "cut_fires_on_no_untouched_plate_except":
            if name not in floors:
                not_stated(name, None, "")
                continue
            excepted = floors[name]
            judged = [row for row in plates if row["candidate"] is not None]
            chosen = [row["plate"] for row in judged if row["candidate"] in CUT_CANDIDATES]
            only_made = [
                row["plate"]
                for row in judged
                if row["candidate"] not in CUT_CANDIDATES and row["cut_px"]
            ]
            unexpected = [plate for plate in chosen if plate not in excepted]
            counted = (
                f"plates, of {_some(len(judged), 'Allen plate')}, whose labels came from a "
                f"registration to the cut atlas and are not among "
                f"{', '.join(sorted(excepted)) or 'none'}: "
                f"{', '.join(unexpected) or 'none'}; chosen on {', '.join(chosen) or 'none'}; "
                f"cut and kept to the whole atlas on {', '.join(only_made) or 'none'}"
            )
            lacking = [row["key"] for row in plates if row["candidate"] is None]
            if judged:
                judge(name, float(len(unexpected)), "= 0", not unexpected, counted, lacking)
            else:
                judge(name, None, "= 0", None, counted, lacking)
        elif name == "untouched_plates_cut_on_vs_off_dice_within":
            number, with_cut, without, said, lacking = with_and_without_cut(plates)
            counted = (
                "distance between the means of the mean Dice with the cut and without it, over "
                f"all the Allen plates selected: {_some(number, 'plate')}{said}"
            )
            difference = None
            if with_cut is not None and without is not None:
                difference = abs(with_cut - without)
            hold(name, difference, _AT_MOST, counted, lacking)
        elif name == "torn_mean_dice_cut_below_no_cut_max":
            number, with_cut, without, said, lacking = with_and_without_cut(torn)
            counted = (
                "mean of the mean Dice without the cut less that with it, over all the torn "
                f"plates selected: {_some(number, 'plate')}{said}"
            )
            shortfall = None
            if with_cut is not None and without is not None:
                shortfall = without - with_cut
            hold(name, shortfall, _AT_MOST, counted, lacking)
        elif name == "torn_plates_without_cut_max":
            judged = [row for row in torn if row["candidate"] is not None]
            whole = [row["key"] for row in judged if row["candidate"] not in CUT_CANDIDATES]
            counted = (
                f"torn plates, of {len(judged)}, whose labels did not come from a registration "
                f"to the cut atlas: {', '.join(whole) or 'none'}"
            )
            lacking = [row["key"] for row in torn if row["candidate"] is None]
            hold(name, float(len(whole)) if judged else None, _AT_MOST, counted, lacking)
        elif name == "torn_labels_on_channel_share_max":
            shares = _values(torn, "labels_on_channel_share")
            counted = (
                "largest share of the pixels of the channel that carry a label, of "
                f"{_some(len(shares), 'torn plate')}"
            )
            if shares:
                counted += f", on {max(shares, key=lambda key: shares[key])}"
            largest_share = max(shares.values(), default=None)
            hold(name, largest_share, _AT_MOST, counted, _lacking(torn, shares))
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
    scored = [row for row in rows if row["outline"] is not None]
    for flag in ("check_folding", "check_position"):
        raised = [row["key"] for row in scored if row[flag]]
        lines.append(f"- `{flag}`: {len(raised)} of {len(scored)}" + _listed(raised))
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


_NUMBER, _NAMES = "a number", "a list of names"
_AT_LEAST, _AT_MOST = ">=", "<="
_FLOOR_KINDS = {
    "allen_mean_dice_min": _NUMBER,
    "allen_plate_dice_below_v10_max": _NUMBER,
    "allen_jaggedness_max_px": _NUMBER,
    "r309_mean_outline_min": _NUMBER,
    "r309_damaged_cut_outline_min": _NUMBER,
    "r309_coverage_min_every_section": _NUMBER,
    "brains_mean_outline_min": _NUMBER,
    "brains_outline_below_v10_max": _NUMBER,
    "cut_fires_on_no_untouched_plate_except": _NAMES,
    "untouched_plates_cut_on_vs_off_dice_within": _NUMBER,
    "torn_mean_dice_cut_below_no_cut_max": _NUMBER,
    "torn_plates_without_cut_max": _NUMBER,
    "torn_labels_on_channel_share_max": _NUMBER,
}


def _is_of_kind(stated: Any, kind: str) -> bool:
    """Whether a floor of the manifest is stated as its rule reads it.

    True is no number here, though Python would count with it as 1.
    """
    if kind == _NAMES:
        return isinstance(stated, list) and all(isinstance(name, str) for name in stated)
    return (
        isinstance(stated, int | float) and not isinstance(stated, bool) and math.isfinite(stated)
    )


def _lacking(counting: Sequence[Mapping[str, Any]], values: Mapping[str, float]) -> list[str]:
    """Keys of the rows that count towards a floor and have no value for it."""
    return [row["key"] for row in counting if row["key"] not in values]


def _values(rows: Sequence[Mapping[str, Any]], column: str) -> dict[str, float]:
    """The value of a column per section key, for the rows that have one."""
    return {row["key"]: row[column] for row in rows if row[column] is not None}


def _shortfalls(rows: Sequence[Mapping[str, Any]], column: str, recorded: str) -> dict[str, float]:
    """How far a column lies below that of the previous version, per section key that has both.

    Above zero for a section that is below the previous version.
    """
    return {
        row["key"]: row[recorded] - row[column]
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
    return f"{key} (without the cut)" if group.endswith(NO_CUT_SUFFIX) else key


def _group_of(set_name: str) -> str:
    """The group a set is aligned and scored in, in the passes with the cut."""
    return set_name if set_name in HAND_LABELLED else BRAINS_GROUP


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


class _SaidProgress(NoProgress):
    """The progress of the align step, said on stderr once per message.

    The decoding of the atlas reports many times under one message. The run
    is stopped from the keyboard and never through its progress.
    """

    def __init__(self) -> None:
        self._last_message = ""

    def report(self, current: int, total: int, message: str, *, section: str | None = None) -> None:
        if message != self._last_message:
            self._last_message = message
            _say(message if section is None else f"[{current + 1}/{total}] {message}")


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


def _labels_on_channels(
    fixtures: Path, manifest: Mapping[str, Any], keys: Sequence[str], aligned: Path
) -> dict[str, float]:
    """The share of its channel that carries a label, for each of some aligned torn plates.

    Raises:
        OSError: If a fixture file or the labels of a section cannot be read.
        ValueError: If a fixture file holds no channel, or one that the
            labels of its section cannot be held against.
    """
    shares = {}
    for key in keys:
        file = fixtures / manifest["sections"][key]["file"]
        with np.load(file) as arrays:
            if "channel" not in arrays.files:
                raise ValueError(f"{file} holds no channel for the torn plate {key}")
            channel = arrays["channel"]
        held = labels_file(aligned, key)
        if held is None:
            raise FileNotFoundError(f"{aligned} holds no labels of {key}")
        labels = load_annotation(held)
        try:
            shares[key] = labelled_share_of_channel(labels, channel)
        except ValueError as error:
            raise ValueError(f"{key}: {error}") from error
    return shares


def read_json(path: Path) -> Any:
    """The JSON value a file holds.

    Raises:
        ValueError: If the file cannot be read or does not hold JSON, as a
            file cut short does not; the message names the file.
    """
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path} could not be read: {error}") from error


# The label file of the align step, then the array file an earlier version of it wrote.
LABEL_SUFFIXES = (".tif", ".npy")


def labels_file(aligned: Path, key: str) -> Path | None:
    """The file that holds the labels of a section in a directory of aligned files, if any."""
    for suffix in LABEL_SUFFIXES:
        path = aligned / f"Annotation_{key}{suffix}"
        if path.is_file():
            return path
    return None


def aligned_report(aligned: Path, key: str) -> tuple[dict[str, Any] | None, str]:
    """The report of a section that is aligned, or None with why it does not count as aligned.

    A section is aligned when its labels and its report are both there and
    the report can be read.
    """
    path = aligned / f"Report_{key}.json"
    if not path.is_file() or labels_file(aligned, key) is None:
        return None, "it has no aligned files"
    try:
        report = read_json(path)
    except ValueError as error:
        return None, str(error)
    if not isinstance(report, dict):
        return None, f"{path} does not hold a report"
    return report, ""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_overrides(path: Path) -> dict[str, Any]:
    """The settings a file overrides, as :func:`run_config` takes them.

    Raises:
        ValueError: If the file cannot be read or does not hold a JSON
            mapping.
    """
    overrides = read_json(path)
    if not isinstance(overrides, dict):
        raise ValueError(
            f"{path} holds {_kind(overrides)}, where a mapping of settings is expected"
        )
    return overrides


def run_config(
    home: Path, exact: bool, overrides: Mapping[str, Any] | None = None
) -> BelljarConfig:
    """The settings of a run: the defaults of the package, with nothing fetched and no fallback.

    A run that cannot find its weights fails; it neither downloads them nor
    registers by the classical registration in their place.

    Args:
        home: The Belljar home directory the run reads its files from.
        exact: Whether the ITK fits run on one thread.
        overrides: Settings that take the place of the defaults, nested as
            :class:`belljar.config.BelljarConfig` nests them:
            ``{"atlas_cut": {"fit_margin": 0.01}}``.

    Raises:
        ValueError: If the overrides name a setting there is none of, give
            one a value it cannot take, or name one of those the run sets
            itself: the home directory, the exact switch, and the two that
            keep it from fetching weights and from falling back.
    """
    own = {
        "home_dir": home,
        "dense_registration": {"exact": exact},
        "align": {"fetch_weights": False, "classical_fallback": False},
    }
    overrides = overrides or {}
    taken = _named_in_both(overrides, own)
    if taken:
        raise ValueError(f"{', '.join(taken)}: set by the run itself and not to be overridden")
    try:
        return BelljarConfig.model_validate(_merged(overrides, own))
    except ValidationError as error:
        raise ValueError(
            "; ".join(_setting_problem(problem) for problem in error.errors())
        ) from error


def _setting_problem(problem: Mapping[str, Any]) -> str:
    """One problem the validation of the settings found, under the dotted name of its setting."""
    name = ".".join(str(part) for part in problem["loc"])
    unknown = problem["type"] == "extra_forbidden"
    return f"{name}: {'there is no such setting' if unknown else problem['msg']}"


def _named_in_both(
    overrides: Mapping[str, Any], own: Mapping[str, Any], prefix: str = ""
) -> list[str]:
    """The settings of ``own``, by their dotted names, that ``overrides`` names as well."""
    taken = []
    for name, value in own.items():
        if name not in overrides:
            continue
        if isinstance(value, dict) and isinstance(overrides[name], dict):
            taken += _named_in_both(overrides[name], value, f"{prefix}{name}.")
        elif not isinstance(value, dict):
            taken.append(f"{prefix}{name}")
    return taken


def _merged(overrides: Mapping[str, Any], own: Mapping[str, Any]) -> dict[str, Any]:
    """``overrides`` with the settings of ``own`` laid into it, mapping by mapping.

    A value of ``overrides`` that is no mapping where ``own`` holds one is
    kept, for the validation of the settings to name.
    """
    merged = dict(overrides)
    for name, value in own.items():
        if not isinstance(value, dict):
            merged[name] = value
        elif isinstance(merged.get(name, {}), dict):
            merged[name] = _merged(merged.get(name, {}), value)
    return merged


def without_cut(config: BelljarConfig) -> BelljarConfig:
    """The settings of the second pass over the plates: the same, with the atlas cut off."""
    return config.model_copy(
        update={"atlas_cut": config.atlas_cut.model_copy(update={"enabled": False})}
    )


def run_settings(config: BelljarConfig) -> dict[str, Any]:
    """Every setting of a run that can change what it gives, as JSON can hold it.

    Returns:
        ``config``, the settings of the passes with the cut, and
        ``config_without_cut``, those of the pass without it, both without
        the home directory, which is where the run reads its files and not
        what it does with them; and ``polarity``, the polarity every section
        is aligned in. The slice of each section is in its row of the
        manifest, which the record identifies section by section.
    """
    return {
        "config": config.model_dump(mode="json", exclude={"home_dir"}),
        "config_without_cut": without_cut(config).model_dump(mode="json", exclude={"home_dir"}),
        "polarity": POLARITY,
    }


def run_record(
    config: BelljarConfig,
    atlas: AtlasSource,
    fixtures: Path,
    manifest: Mapping[str, Any],
    keys: Sequence[str],
    exact: bool,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """What identifies a run, as ``settings.json`` holds it.

    The weight files and the atlas files are named with the hashes they are
    registered under: the align step refuses a file of the home directory
    that is not the registered one, so those are the hashes of the files a
    run reads.

    Returns:
        ``exact``; ``belljar_version``; ``settings``, the SHA-256 of what
        :func:`run_settings` gives; ``overrides``, the settings a settings
        file put in the place of the defaults, for a reader: ``settings``
        covers them; ``weights``, the name, file name and
        SHA-256 of each weight file; ``atlas``, its ``name``, its
        ``reference`` and its ``files``, identified as the weights are; and
        ``sections``, per selected section the SHA-256 of its row of the
        manifest (the slice and the file name) under ``row`` and of its
        fixture file under ``file``.

    Raises:
        OSError: If a fixture file cannot be read.
    """
    sections = {}
    for key in keys:
        row = manifest["sections"][key]
        stated = json.dumps({"slice": row["slice"], "file": row["file"]}, sort_keys=True)
        sections[key] = {
            "row": _sha256(stated.encode("utf-8")),
            "file": _sha256((fixtures / row["file"]).read_bytes()),
        }
    settings = json.dumps(run_settings(config), sort_keys=True)
    return {
        "exact": exact,
        "belljar_version": belljar.__version__,
        "settings": _sha256(settings.encode("utf-8")),
        "overrides": dict(overrides or {}),
        "weights": [_identity(file) for file in REGISTRATION_WEIGHTS],
        "atlas": {
            "name": atlas.atlas_name,
            "reference": atlas.reference_name,
            "files": [_identity(file) for file in atlas.files],
        },
        "sections": sections,
    }


def record_differences(earlier: Any, current: Mapping[str, Any]) -> list[str]:
    """Name what a record read from an output directory and the record of this run differ in.

    Args:
        earlier: What ``settings.json`` of the directory holds.
        current: The record of this run, as :func:`run_record` makes it.

    Returns:
        One line per difference: each of ``exact``, ``belljar_version``,
        ``settings``, ``weights`` and ``atlas`` that the earlier record does
        not state or states otherwise, and each section both records hold whose row of the
        manifest or whose fixture file is another one. Empty when a resume
        would go on with the run the directory holds.
    """
    if not isinstance(earlier, dict):
        return ["the file does not hold a record of a run"]
    differences = []
    for name in ("exact", "belljar_version", "settings", "weights", "atlas"):
        if name == "settings" and name not in earlier:
            differences.append("settings: the record does not state the settings of its run")
        elif name not in earlier:
            differences.append(f"{name}: not recorded, now {json.dumps(current[name])}")
        elif earlier[name] != current[name]:
            differences.append(
                f"{name}: recorded {json.dumps(earlier[name])}, now {json.dumps(current[name])}"
            )
    recorded = earlier.get("sections")
    if not isinstance(recorded, dict):
        differences.append("sections: not recorded")
        return differences
    parts = {"row": "its row of the manifest", "file": "its fixture file"}
    for key, identity in current["sections"].items():
        before = recorded.get(key, identity)
        if before != identity:
            same = before if isinstance(before, dict) else {}
            changed = [what for part, what in parts.items() if same.get(part) != identity[part]]
            differences.append(f"section {key}: {' and '.join(changed)} changed")
    return differences


def _identity(file: Any) -> dict[str, str]:
    return {"name": file.name, "file_name": file.file_name, "sha256": file.sha256}


def _aligned_sections(aligned: Path) -> set[str]:
    """Keys of the sections a pass has left labels of in its directory of aligned files."""
    return {
        path.stem[len("Annotation_") :]
        for suffix in LABEL_SUFFIXES
        for path in aligned.glob(f"Annotation_*{suffix}")
    }


def _aligned_in_any_pass(output: Path) -> set[str]:
    """Keys of the sections any pass has left labels of under an output directory."""
    aligned = output / "aligned"
    passes = [path for path in aligned.iterdir() if path.is_dir()] if aligned.is_dir() else []
    return set().union(*(_aligned_sections(path) for path in passes))


def _settle_record(output: Path, record: dict[str, Any], resume: bool) -> str | None:
    """Write the record of this run into the output directory, or say why a resume may not go on.

    A run that does not resume aligns every selected section again, so its
    record takes the place of the one that is there. A resume keeps the
    sections the earlier record holds beside its own.

    Returns:
        None when the record was written; otherwise the reason the resume is
        refused, and nothing was written.
    """
    settings_file = output / SETTINGS_FILE
    if resume:
        if not settings_file.is_file():
            if _aligned_in_any_pass(output):
                return (
                    f"{output} holds aligned sections and no {SETTINGS_FILE}: nothing says which "
                    "run made them, so they cannot be resumed from"
                )
        else:
            try:
                earlier = read_json(settings_file)
            except ValueError as error:
                return f"{error}; a resume needs the record of the run it goes on with"
            differences = record_differences(earlier, record)
            if differences:
                return (
                    f"{output} holds another run than this one, by its {SETTINGS_FILE}:\n  "
                    + "\n  ".join(differences)
                )
            unrecorded = sorted(
                key
                for key in _aligned_in_any_pass(output)
                if key in record["sections"] and key not in earlier["sections"]
            )
            if unrecorded:
                return (
                    f"{output} holds aligned files of sections its {SETTINGS_FILE} does not "
                    f"record: {', '.join(unrecorded)}"
                )
            record["sections"] = {**earlier["sections"], **record["sections"]}
    settings_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return None


def _align(
    config: BelljarConfig,
    manifest: Mapping[str, Any],
    keys: Sequence[str],
    sections_dir: Path,
    aligned: Path,
    resume: bool,
) -> dict[str, str]:
    """Take the sections through the align step; return why each one that failed did.

    With ``resume``, a section that is aligned in ``aligned`` already is left
    as it is.

    Raises:
        RuntimeError: If the step could not run at all.
    """
    aligned.mkdir(parents=True, exist_ok=True)
    pending = [key for key in keys if not (resume and aligned_report(aligned, key)[0])]
    if len(pending) < len(keys):
        _say(f"there already: {len(keys) - len(pending)} of {_some(len(keys), 'section')}")
    if not pending:
        return {}

    params = AlignParams(
        input_dir=sections_dir,
        output_dir=aligned,
        alignments=[alignment_of(key, manifest["sections"][key]) for key in pending],
        polarity=POLARITY,
    )
    result = AlignStep(config).run(_SaidProgress(), params)
    if not result.success and not result.warnings:
        raise RuntimeError("; ".join(result.errors))
    failed: dict[str, str] = {}
    for key in pending:
        report, why = aligned_report(aligned, key)
        if report is None:
            warned = [w for w in result.warnings if f" {key}:" in w or w.endswith(f" {key}")]
            failed[key] = warned[0] if warned else why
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
            "weights from models/ under it, and the decoded atlas, about 6 GB, is written to "
            "atlas_cache/ under it when it is not there yet (default: %(default)s)."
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
    parser.add_argument(
        "--sets",
        nargs="+",
        default=None,
        help=(
            f"Sets to run, by name: {ALLEN}, {TORN} and the brains, as the rows of the manifest "
            "name them."
        ),
    )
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
        "--settings",
        type=Path,
        default=None,
        metavar="FILE",
        help=(
            "JSON file of settings that take the place of the defaults of the package, nested "
            'as the configuration nests them: {"atlas_cut": {"polish_both_candidates": true}}. '
            "A setting there is none of is refused, and so are the home directory, the exact "
            "switch, and the fetching of weights and the classical fallback, which the run "
            "sets itself. The settings are part of what identifies a run, so a resume under "
            "other settings is refused."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Leave the sections that are aligned in the output directory as they are. Refused "
            f"when the {SETTINGS_FILE} there records another run than this one, or none."
        ),
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help=(
            "Align nothing: score the sections the output directory holds, check the floors, "
            "and name the selected sections it does not hold. The record of the run is "
            "printed and not compared with anything."
        ),
    )
    parser.add_argument(
        "--no-cut-pass",
        action="store_true",
        help=(
            "Skip the second pass over the Allen plates and the torn plates, with the atlas "
            "cut switched off. The floors that compare the plates with the cut and without it "
            "are then not measured, which fails a run over the whole manifest."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse(argv)
    started = time.perf_counter()
    try:
        manifest = read_json(args.fixtures / "manifest.json")
    except ValueError as error:
        _say(f"The fixtures could not be read: {error}")
        return 2
    problems = manifest_problems(manifest)
    if not problems:
        try:
            keys = select_sections(manifest, args.sets, args.sections, args.limit)
        except ValueError as error:
            _say(str(error))
            return 2
        problems = manifest_problems(manifest, keys)
    if problems:
        _say(f"{args.fixtures / 'manifest.json'} cannot be used:\n  " + "\n  ".join(problems))
        return 2
    sections, floors = manifest["sections"], manifest["floors"]
    output = args.output
    if args.score_only and (output is None or not output.is_dir()):
        _say("--score-only scores an output directory that is there: name it with --output")
        return 2
    if output is None:
        output = Path(tempfile.mkdtemp(prefix="belljar-registration-fixtures-"))
    refusal = refuse_output_dir(output, args.fixtures)
    if refusal is not None:
        _say(refusal)
        return 2
    try:
        overrides = {} if args.settings is None else read_overrides(args.settings)
        config = run_config(args.home, args.exact, overrides)
    except ValueError as error:
        _say(f"The settings of {args.settings} cannot be used: {error}")
        return 2
    # Whatever the library of an atlas raises, the run ends with the atlas named.
    try:
        atlas = create_atlas_provider(config)
        groups = StructureGroups.from_structure_map(atlas.structure_map)
    except Exception as error:
        _say(
            f"The atlas {config.atlas.selected_atlas_name} could not be opened: "
            f"{type(error).__name__}: {error}"
        )
        return 2
    output.mkdir(parents=True, exist_ok=True)
    by_group: dict[str, list[str]] = {group: [] for group in (ALLEN, BRAINS_GROUP, TORN)}
    for key in keys:
        by_group[_group_of(sections[key]["set"])].append(key)
    whole_manifest = len(keys) == len(sections)
    selection = (
        f"{len(keys)} of {_some(len(sections), 'section')}: "
        f"{_some(len(by_group[ALLEN]), 'Allen plate')}, "
        f"{_some(len(by_group[TORN]), 'torn plate')} and "
        f"{_some(len(by_group[BRAINS_GROUP]), 'section')} of brains; "
        f"belljar {belljar.__version__}; "
    )
    if args.score_only:
        settings_file = output / SETTINGS_FILE
        try:
            shown = read_json(settings_file) if settings_file.is_file() else None
        except ValueError as error:
            shown = f"not readable: {error}"
        unstated = ""
        if isinstance(shown, dict):
            if "settings" not in shown:
                unstated = " The settings of the run are not recorded."
            # The sections of a record are hashes, which say nothing to a reader.
            shown = {name: value for name, value in shown.items() if name != "sections"}
        recorded = "none" if shown is None else json.dumps(shown)
        selection += f"scored without aligning; the record of the run: {recorded}.{unstated}"
    else:
        try:
            record = run_record(config, atlas, args.fixtures, manifest, keys, args.exact, overrides)
        except OSError as error:
            _say(f"The fixtures could not be read: {error}")
            return 2
        refusal = _settle_record(output, record, args.resume)
        if refusal is not None:
            _say(refusal)
            return 2
        shown = {name: value for name, value in record.items() if name != "sections"}
        selection += f"exact {'on' if args.exact else 'off'}."
        if overrides:
            selection += f" Settings overridden: {json.dumps(overrides, sort_keys=True)}."
    _say(f"{selection} Writing into {output}")

    passes = [(group, group_keys, config) for group, group_keys in by_group.items()]
    if not args.no_cut_pass:
        passes += [
            (group + NO_CUT_SUFFIX, by_group[group], without_cut(config)) for group in HAND_LABELLED
        ]

    failed: dict[str, str] = {}
    scored: dict[str, dict[str, dict[str, Any]]] = {}
    on_channels: dict[str, float] = {}
    left_over: dict[str, list[str]] = {}
    for group, group_keys, group_config in passes:
        work, aligned = output / "work" / group, output / "aligned" / group
        others = sorted(_aligned_sections(aligned) - set(group_keys))
        if others:
            left_over[group] = others
        if not group_keys:
            continue
        _say(f"== {group}: {_some(len(group_keys), 'section')}")
        try:
            _write_inputs(args.fixtures, manifest, group_keys, work)
            if args.score_only:
                states = {key: aligned_report(aligned, key) for key in group_keys}
                not_aligned = {key: why for key, (report, why) in states.items() if not report}
            else:
                not_aligned = _align(
                    group_config, manifest, group_keys, work / "sections", aligned, args.resume
                )
            if len(not_aligned) == len(group_keys):
                failed.update({_named(key, group): why for key, why in not_aligned.items()})
                continue
            for_plates = group != BRAINS_GROUP
            evaluation = evaluate_align(
                aligned,
                groups,
                images_dir=work / "sections",
                ground_truth_dir=work / "hand_labels" if for_plates else None,
                tissue_masks_dir=None if for_plates else work / "tissue_masks",
                read_pickles=False,
                sections=group_keys,
            )
            if group == TORN:
                scored_keys = [row["section"] for row in evaluation.rows]
                on_channels = _labels_on_channels(args.fixtures, manifest, scored_keys, aligned)
        except (OSError, ValueError, RuntimeError) as error:
            _say(f"The pass over {group} could not run: {error}")
            return 2
        write_evaluation(evaluation, output / "scores" / group)
        scored[group] = {row["section"]: row for row in evaluation.rows}
        for key in group_keys:
            if key not in scored[group]:
                reason = not_aligned.get(key) or evaluation.skipped.get(key, "it was not scored")
                failed[_named(key, group)] = reason

    rows = []
    for key in keys:
        group = _group_of(sections[key]["set"])
        report, _ = aligned_report(output / "aligned" / group, key)
        no_cut = scored.get(group + NO_CUT_SUFFIX, {}).get(key, {}).get("mean_dice")
        scores = scored.get(group, {}).get(key)
        rows.append(section_row(key, sections[key], scores, report, no_cut, on_channels.get(key)))
    checks = check_floors(rows, floors, whole_manifest)
    # The align step writes no pickle, and loading one runs the code it holds.
    pickles = sorted(str(path) for path in (output / "aligned").rglob("*.pkl"))
    have_scores = [row for row in rows if row["outline"] is not None]
    flags = {
        flag: [row["key"] for row in have_scores if row[flag]]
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
        "score_only": args.score_only,
        "record": shown,
        "cut_pass": not args.no_cut_pass,
        "belljar_version": belljar.__version__,
        "whole_manifest": whole_manifest,
        "sections_selected": len(keys),
        "sections_in_manifest": len(sections),
        "sections_scored": len(have_scores),
        "failed": failed,
        "unread_pickles": pickles,
        "present_and_not_scored": left_over,
        "flags": flags,
        "seconds": {row["key"]: row["seconds"] for row in have_scores},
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
        print(f"{flag}: {len(raised)} of {len(have_scores)}{_listed(raised)}")
    for key, reason in failed.items():
        print(f"missing {key}: {reason}")
    for path in pickles:
        print(f"not read, a pickle: {path}")
    if left_over:
        listed = (f"{', '.join(names)} ({group})" for group, names in left_over.items())
        print("present and not scored, for not being selected: " + "; ".join(listed))
    print(f"{time.perf_counter() - started:.0f} s in all; the files are in {output}")
    return exit_code(checks, failed)


if __name__ == "__main__":
    sys.exit(main())
