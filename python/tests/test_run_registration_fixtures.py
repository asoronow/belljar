"""``scripts/run_registration_fixtures.py`` on made-up results and a made-up fixture folder.

The script is loaded from its file. Nothing here runs the align step: the
floors are checked against small tables of made-up scores, and the runs that
resume or only score find their sections aligned already, by the synthetic
cortex of the evaluation tests.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from belljar.atlas.files import ANNOTATION_2022, AVERAGED_NISSL
from belljar.config import AlignConfig, BelljarConfig, DenseRegistrationConfig
from belljar.evaluation.measures import section_measures, tissue_reference_mask
from belljar.evaluation.structures import StructureGroups
from belljar.io.label_files import read_labels
from belljar.pipeline.section_alignment import MEASURES_MASK, REPORT_SCHEMA
from belljar.registration.weights import REGISTRATION_WEIGHTS
from tests import evaluation_synthetic as syn

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_registration_fixtures.py"

FLOORS: dict[str, Any] = {
    "allen_mean_dice_min": 0.77,
    "allen_plate_dice_below_v10_max": 0.005,
    "allen_jaggedness_max_px": 0.2,
    "r309_mean_outline_min": 0.97,
    "r309_damaged_cut_outline_min": 0.98,
    "r309_coverage_min_every_section": 0.9,
    "brains_mean_outline_min": 0.97,
    "brains_outline_below_v10_max": 0.0,
    "untouched_plates_cut_on_vs_off_dice_within": 0.003,
    "cut_fires_on_no_untouched_plate_except": ["382"],
    "torn_mean_dice_cut_below_no_cut_max": 0.0,
    "torn_plates_without_cut_max": 0,
    "torn_labels_on_channel_share_max": 0.1,
}
TORN_FLOORS = (
    "torn_mean_dice_cut_below_no_cut_max",
    "torn_plates_without_cut_max",
    "torn_labels_on_channel_share_max",
)


@pytest.fixture(scope="module")
def script() -> Any:
    spec = importlib.util.spec_from_file_location("run_registration_fixtures", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # The dataclasses of the script look their module up by its name.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        del sys.modules[spec.name]


def _plate(plate: str, dice: float, previous: float, **more: Any) -> dict[str, Any]:
    return {
        "key": f"allen_{plate}",
        "set": "allen",
        "plate": plate,
        "region": "A",
        "method": "dense",
        "candidate": "first",
        "cut_px": 0,
        "damage": 0.0,
        "outline": 0.98,
        "coverage": 0.97,
        "mean_dice": dice,
        "mean_dice_no_cut": dice,
        "labels_on_channel_share": None,
        "jaggedness_px": 0.1,
        "previous_dice": previous,
        "previous_outline": None,
        "check_folding": False,
        "check_position": False,
        "seconds": 60.0,
        **more,
    }


def _torn(plate: str, dice: float | None, without_cut: float | None, **more: Any) -> dict[str, Any]:
    return {
        **_plate(plate, 0.0, 0.0),
        "key": f"torn_{plate}",
        "set": "torn",
        "candidate": "cut",
        "cut_px": 800,
        "damage": 0.06,
        "mean_dice": dice,
        "mean_dice_no_cut": without_cut,
        "labels_on_channel_share": 0.04,
        "previous_dice": None,
        "seconds": 90.0,
        **more,
    }


def _brain(brain: str, number: int, outline: float, previous: float, **more: Any) -> dict[str, Any]:
    return {
        "key": f"{brain}_{brain}_s{number:03d}",
        "set": brain,
        "plate": f"{brain}_s{number:03d}",
        "region": "A",
        "method": "dense",
        "candidate": "first",
        "cut_px": 0,
        "damage": 0.0,
        "outline": outline,
        "coverage": 0.96,
        "mean_dice": None,
        "mean_dice_no_cut": None,
        "labels_on_channel_share": None,
        "jaggedness_px": None,
        "previous_dice": None,
        "previous_outline": previous,
        "check_folding": False,
        "check_position": False,
        "seconds": 40.0,
        **more,
    }


def _passing_rows() -> list[dict[str, Any]]:
    return [
        _plate("281", 0.80, 0.70),
        _plate("301", 0.78, 0.75, jaggedness_px=0.16),
        _plate("382", 0.76, 0.72, candidate="cut", cut_px=900, mean_dice_no_cut=0.762),
        _brain("R219", 1, 0.975, 0.95),
        _brain("R236", 1, 0.980, 0.96),
        _brain("R309", 1, 0.985, 0.94, candidate="cut_refit", cut_px=1500, coverage=0.93),
        _brain("R309", 2, 0.970, 0.95, coverage=0.91),
        _torn("281", 0.84, 0.83),
        _torn("402", 0.56, 0.55, candidate="cut_refit", labels_on_channel_share=0.07),
    ]


def _by_name(checks: list[Any]) -> dict[str, Any]:
    return {check.name: check for check in checks}


class TestCheckFloors:
    def test_every_floor_of_the_manifest_is_checked_in_its_order(self, script: Any) -> None:
        checks = script.check_floors(_passing_rows(), FLOORS)

        assert [check.name for check in checks] == list(FLOORS)
        assert [check.outcome for check in checks] == ["pass"] * len(FLOORS)
        assert script.exit_code(checks, {}) == 0

    def test_measured_values_are_those_of_the_table(self, script: Any) -> None:
        checks = _by_name(script.check_floors(_passing_rows(), FLOORS))

        assert checks["allen_mean_dice_min"].measured == pytest.approx((0.80 + 0.78 + 0.76) / 3)
        assert checks["allen_mean_dice_min"].bound == ">= 0.77"
        # No plate is below the previous version: plate 301 is the least above it, and the
        # largest shortfall is under zero.
        below = checks["allen_plate_dice_below_v10_max"]
        assert below.measured == pytest.approx(0.75 - 0.78) and below.bound == "<= 0.005"
        assert below.counted == (
            "largest shortfall of the mean Dice below that of the previous version, of 3 Allen "
            "plates; 0 below by more than the allowance; the largest is that of allen_301"
        )
        assert checks["allen_jaggedness_max_px"].measured == pytest.approx((0.1 + 0.16 + 0.1) / 3)
        assert "the largest is 0.160 on allen_301" in checks["allen_jaggedness_max_px"].counted
        assert checks["allen_jaggedness_max_px"].bound == "<= 0.2"
        assert checks["r309_mean_outline_min"].measured == pytest.approx((0.985 + 0.970) / 2)
        assert checks["r309_damaged_cut_outline_min"].measured == pytest.approx(0.985)
        assert "of 1 of 2 R309 sections:" in checks["r309_damaged_cut_outline_min"].counted
        assert checks["r309_coverage_min_every_section"].measured == pytest.approx(0.91)
        assert "R309_R309_s002" in checks["r309_coverage_min_every_section"].counted
        assert checks["brains_mean_outline_min"].measured == pytest.approx(
            (0.975 + 0.980 + 0.985 + 0.970) / 4
        )
        assert checks["brains_outline_below_v10_max"].measured == pytest.approx(0.95 - 0.970)
        assert checks["brains_outline_below_v10_max"].bound == "<= 0.0"
        assert checks["untouched_plates_cut_on_vs_off_dice_within"].measured == pytest.approx(
            0.002 / 3
        )
        assert checks["cut_fires_on_no_untouched_plate_except"].measured == 0

    def test_mean_dice_of_the_plates_under_the_floor_fails(self, script: Any) -> None:
        rows = [_plate("281", 0.78, 0.70), _plate("301", 0.75, 0.70)]

        checks = _by_name(script.check_floors(rows, FLOORS))

        assert checks["allen_mean_dice_min"].passed is False
        assert checks["allen_mean_dice_min"].outcome == "FAIL"
        assert checks["allen_plate_dice_below_v10_max"].passed is True
        assert script.exit_code(list(checks.values()), {}) == 1

    def test_one_plate_below_the_previous_version_by_more_than_the_allowance_fails(
        self, script: Any
    ) -> None:
        rows = [_plate("281", 0.90, 0.70), _plate("301", 0.74, 0.75), _plate("402", 0.749, 0.75)]

        checks = _by_name(script.check_floors(rows, FLOORS))

        assert checks["allen_mean_dice_min"].passed is True
        below = checks["allen_plate_dice_below_v10_max"]
        assert below.passed is False and below.measured == pytest.approx(0.01)
        assert below.counted.endswith(
            "of 3 Allen plates; 1 below by more than the allowance; the largest is that of "
            "allen_301"
        )

    def test_plate_below_the_previous_version_within_the_allowance_passes(
        self, script: Any
    ) -> None:
        rows = [_plate("281", 0.90, 0.70), _plate("402", 0.749, 0.75)]

        below = _by_name(script.check_floors(rows, FLOORS))["allen_plate_dice_below_v10_max"]

        assert below.passed is True and below.measured == pytest.approx(0.001)
        assert below.counted.endswith(
            "; 0 below by more than the allowance; the largest is that of allen_402"
        )
        tighter = {**FLOORS, "allen_plate_dice_below_v10_max": 0.0005}
        assert (
            _by_name(script.check_floors(rows, tighter))["allen_plate_dice_below_v10_max"].passed
            is False
        )

    def test_jaggedness_is_held_by_its_mean_and_the_largest_plate_is_named(
        self, script: Any
    ) -> None:
        rows = [
            _plate("281", 0.8, 0.7, jaggedness_px=0.15),
            _plate("301", 0.8, 0.7, jaggedness_px=0.27),
        ]

        check = _by_name(script.check_floors(rows, FLOORS))["allen_jaggedness_max_px"]

        assert check.measured == pytest.approx(0.21) and check.passed is False
        assert "the largest is 0.270 on allen_301" in check.counted

    def test_damaged_floor_counts_the_sections_a_cut_registration_was_chosen_on(
        self, script: Any
    ) -> None:
        rows = [
            _brain("R309", 1, 0.990, 0.9, candidate="cut"),
            _brain("R309", 2, 0.960, 0.9, candidate="cut_refit"),
            # The atlas was cut and the registration to the whole atlas kept: not counted.
            _brain("R309", 3, 0.900, 0.9, candidate="first", cut_px=700),
            _brain("R219", 1, 0.999, 0.9, candidate="cut"),
        ]

        checks = _by_name(script.check_floors(rows, FLOORS))

        damaged = checks["r309_damaged_cut_outline_min"]
        assert damaged.measured == pytest.approx((0.990 + 0.960) / 2) and damaged.passed is False
        assert "of 2 of 3 R309 sections:" in damaged.counted
        assert checks["r309_mean_outline_min"].measured == pytest.approx(
            (0.990 + 0.960 + 0.900) / 3
        )

    def test_every_r309_section_has_to_keep_the_coverage(self, script: Any) -> None:
        rows = [
            _brain("R309", 1, 0.98, 0.9, coverage=0.99),
            _brain("R309", 2, 0.98, 0.9, coverage=0.89),
        ]

        check = _by_name(script.check_floors(rows, FLOORS))["r309_coverage_min_every_section"]

        assert check.measured == pytest.approx(0.89) and check.passed is False
        assert check.counted == "lowest coverage of 2 R309 sections, on R309_R309_s002"

    def test_section_restricted_to_a_region_is_not_compared_with_its_recorded_outline(
        self, script: Any
    ) -> None:
        rows = [
            _brain("R236", 1, 0.980, 0.96),
            _brain("R236", 2, 0.900, 0.97, region="C"),
            _brain("R219", 1, 0.975, 0.97),
        ]

        checks = _by_name(script.check_floors(rows, FLOORS))

        compared = checks["brains_outline_below_v10_max"]
        assert compared.passed is True and compared.measured == pytest.approx(-0.005)
        assert "of 2 sections of the brains; left out for being restricted to a region: 1" in (
            compared.counted
        )
        # The mean outline is over every section of the brains, the restricted one among them.
        assert checks["brains_mean_outline_min"].measured == pytest.approx(
            (0.980 + 0.900 + 0.975) / 3
        )

    def test_brain_section_below_its_previous_outline_fails_and_is_named_with_its_shortfall(
        self, script: Any
    ) -> None:
        rows = [_brain("R236", 1, 0.980, 0.96), _brain("R219", 7, 0.940, 0.952)]

        compared = _by_name(script.check_floors(rows, FLOORS))["brains_outline_below_v10_max"]

        assert compared.passed is False and compared.measured == pytest.approx(0.012)
        assert compared.counted.endswith(
            "; 1 below by more than the allowance; the largest is that of R219_R219_s007"
        )
        allowed = {**FLOORS, "brains_outline_below_v10_max": 0.02}
        assert (
            _by_name(script.check_floors(rows, allowed))["brains_outline_below_v10_max"].passed
            is True
        )

    def test_cut_chosen_on_a_plate_that_is_not_excepted_fails(self, script: Any) -> None:
        rows = [
            _plate("281", 0.8, 0.7, candidate="cut_refit", cut_px=400),
            _plate("301", 0.8, 0.7, candidate="first", cut_px=250),
            _plate("382", 0.8, 0.7, candidate="cut", cut_px=900),
        ]

        check = _by_name(script.check_floors(rows, FLOORS))[
            "cut_fires_on_no_untouched_plate_except"
        ]

        assert check.passed is False and check.measured == 1
        assert "are not among 382: 281; chosen on 281, 382" in check.counted
        assert "cut and kept to the whole atlas on 301" in check.counted

    def test_cut_made_and_not_chosen_does_not_fail_the_floor(self, script: Any) -> None:
        rows = [_plate("301", 0.8, 0.7, candidate="first", cut_px=250)]

        check = _by_name(script.check_floors(rows, FLOORS))[
            "cut_fires_on_no_untouched_plate_except"
        ]

        assert check.passed is True and check.measured == 0

    def test_means_with_and_without_the_cut_may_differ_by_the_bound_and_no_more(
        self, script: Any
    ) -> None:
        within = [_plate("281", 0.800, 0.7, mean_dice_no_cut=0.797), _plate("301", 0.8, 0.7)]
        beyond = [_plate("281", 0.800, 0.7, mean_dice_no_cut=0.790), _plate("301", 0.8, 0.7)]
        name = "untouched_plates_cut_on_vs_off_dice_within"

        near = _by_name(script.check_floors(within, FLOORS))[name]
        far = _by_name(script.check_floors(beyond, FLOORS))[name]

        assert near.measured == pytest.approx(0.0015) and near.passed is True
        assert far.measured == pytest.approx(0.005) and far.passed is False
        assert "0.8000 with the cut, 0.7950 without" in far.counted

    def test_floor_with_nothing_to_measure_it_on_neither_passes_nor_fails(
        self, script: Any
    ) -> None:
        plates = [_plate("281", 0.8, 0.7, mean_dice_no_cut=None)]

        checks = _by_name(script.check_floors(plates, FLOORS))

        for name in (
            "r309_mean_outline_min",
            "r309_damaged_cut_outline_min",
            "r309_coverage_min_every_section",
            "brains_mean_outline_min",
            "brains_outline_below_v10_max",
            "untouched_plates_cut_on_vs_off_dice_within",
        ):
            assert checks[name].measured is None and checks[name].passed is None, name
            assert checks[name].outcome == "not measured"
        assert checks["allen_mean_dice_min"].passed is True
        assert checks["allen_mean_dice_min"].counted == "mean of the mean Dice of 1 Allen plate"
        assert script.exit_code(list(checks.values()), {}) == 0
        assert [check.outcome for check in script.check_floors([], FLOORS)] == (
            ["not measured"] * len(FLOORS)
        )

    def test_floor_without_a_rule_is_shown_whatever_the_manifest_states_for_it(
        self, script: Any
    ) -> None:
        floors = {**FLOORS, "a_floor_added_since": 0.5, "another_added_since": False}

        checks = _by_name(script.check_floors(_passing_rows(), floors))

        for name in ("a_floor_added_since", "another_added_since"):
            assert checks[name].outcome == "not measured"
            assert checks[name].counted == "this script has no rule for it"

    def test_missing_section_makes_the_run_fail_though_every_floor_holds(self, script: Any) -> None:
        checks = script.check_floors(_passing_rows(), FLOORS)

        assert script.exit_code(checks, {"allen_402": "it was not aligned"}) == 1


class TestTornPlates:
    def test_floors_of_the_torn_plates_measure_the_torn_plates(self, script: Any) -> None:
        checks = _by_name(script.check_floors(_passing_rows(), FLOORS))

        below = checks["torn_mean_dice_cut_below_no_cut_max"]
        assert below.measured == pytest.approx((0.83 + 0.55) / 2 - (0.84 + 0.56) / 2)
        assert (below.bound, below.passed) == ("<= 0.0", True)
        assert below.counted == (
            "mean of the mean Dice without the cut less that with it, over all the torn plates "
            "selected: 2 plates; 0.7000 with the cut, 0.6900 without"
        )
        without = checks["torn_plates_without_cut_max"]
        assert (without.measured, without.bound, without.passed) == (0, "<= 0", True)
        assert without.counted == (
            "torn plates, of 2, whose labels did not come from a registration to the cut "
            "atlas: none"
        )
        on_channel = checks["torn_labels_on_channel_share_max"]
        assert (on_channel.measured, on_channel.bound, on_channel.passed) == (0.07, "<= 0.1", True)
        assert on_channel.counted == (
            "largest share of the pixels of the channel that carry a label, of 2 torn plates, "
            "on torn_402"
        )

    def test_torn_plates_that_score_lower_with_the_cut_than_without_it_fail(
        self, script: Any
    ) -> None:
        rows = [_torn("281", 0.84, 0.83), _torn("402", 0.56, 0.60)]
        name = "torn_mean_dice_cut_below_no_cut_max"

        check = _by_name(script.check_floors(rows, FLOORS))[name]
        allowed = _by_name(script.check_floors(rows, {**FLOORS, name: 0.02}))[name]

        assert check.measured == pytest.approx(0.015) and check.passed is False
        assert allowed.passed is True and allowed.bound == "<= 0.02"

    def test_torn_plate_kept_to_the_whole_atlas_is_counted_and_named(self, script: Any) -> None:
        rows = [
            _torn("281", 0.84, 0.83),
            _torn("362", 0.73, 0.72, candidate="first"),
            _torn("402", 0.56, 0.55, candidate="first", cut_px=0),
        ]
        name = "torn_plates_without_cut_max"

        check = _by_name(script.check_floors(rows, FLOORS))[name]
        allowed = _by_name(script.check_floors(rows, {**FLOORS, name: 2}))[name]

        assert check.measured == 2 and check.passed is False
        assert check.counted.endswith(
            "of 3, whose labels did not come from a registration to "
            "the cut atlas: torn_362, torn_402"
        )
        assert allowed.passed is True

    def test_largest_share_of_a_channel_that_carries_labels_decides_and_its_plate_is_named(
        self, script: Any
    ) -> None:
        rows = [_torn("281", 0.84, 0.83), _torn("382", 0.8, 0.79, labels_on_channel_share=0.31)]

        check = _by_name(script.check_floors(rows, FLOORS))["torn_labels_on_channel_share_max"]

        assert check.measured == 0.31 and check.passed is False
        assert check.counted.endswith("of 2 torn plates, on torn_382")

    def test_torn_plate_without_a_value_fails_the_floor_it_counts_towards(
        self, script: Any
    ) -> None:
        rows = [
            _torn("281", 0.84, 0.83),
            _torn("402", None, 0.55, candidate=None, labels_on_channel_share=None),
        ]

        checks = _by_name(script.check_floors(rows, FLOORS))

        for name in TORN_FLOORS:
            assert checks[name].passed is False, name
            assert checks[name].counted.endswith("; fails for having no value for torn_402")
        assert checks["torn_mean_dice_cut_below_no_cut_max"].measured == pytest.approx(-0.01)

    def test_torn_plates_without_the_second_pass_leave_its_floor_unmeasured(
        self, script: Any
    ) -> None:
        rows = [_torn("281", 0.84, None), _torn("402", 0.56, None)]

        checks = _by_name(script.check_floors(rows, FLOORS))

        below = checks["torn_mean_dice_cut_below_no_cut_max"]
        assert below.measured is None and below.outcome == "not measured"
        assert below.counted.endswith("the pass without the cut was not run or not scored")
        assert checks["torn_plates_without_cut_max"].passed is True

    def test_torn_plates_count_towards_no_floor_of_the_allen_plates(self, script: Any) -> None:
        plates = [_plate("281", 0.80, 0.70), _plate("382", 0.76, 0.72, candidate="cut")]
        # A torn plate that would break every floor of the Allen plates it counted towards.
        torn = _torn(
            "281",
            0.10,
            0.60,
            jaggedness_px=5.0,
            previous_dice=0.9,
            labels_on_channel_share=0.04,
        )

        alone = _by_name(script.check_floors(plates, FLOORS))
        beside = _by_name(script.check_floors([*plates, torn], FLOORS))

        for name in (
            "allen_mean_dice_min",
            "allen_plate_dice_below_v10_max",
            "allen_jaggedness_max_px",
            "cut_fires_on_no_untouched_plate_except",
            "untouched_plates_cut_on_vs_off_dice_within",
        ):
            assert beside[name] == alone[name], name
            assert beside[name].passed is True, name
        assert "selected: 2 plates" in beside["untouched_plates_cut_on_vs_off_dice_within"].counted

    def test_share_of_a_channel_that_carries_labels(self, script: Any) -> None:
        labels = np.zeros((6, 8), np.uint32)
        labels[:, :3] = 315
        channel = np.zeros((6, 8), bool)
        channel[2:4, 1:7] = True

        assert script.labelled_share_of_channel(labels, channel) == pytest.approx(4 / 12)
        assert script.labelled_share_of_channel(np.zeros_like(labels), channel) == 0.0
        with pytest.raises(ValueError, match=r"shape \(6, 8\) but the channel has shape \(6, 7\)"):
            script.labelled_share_of_channel(labels, channel[:, :7])
        with pytest.raises(ValueError, match="marks no pixel"):
            script.labelled_share_of_channel(labels, np.zeros((6, 8), bool))


class TestTables:
    def test_markdown_has_a_row_per_floor_the_flags_the_timing_and_the_sections(
        self, script: Any
    ) -> None:
        rows = _passing_rows()
        rows[3]["check_position"] = True
        checks = script.check_floors(rows, FLOORS)

        page = script.markdown(checks, rows, {"allen_402": "it was not aligned"}, "9 of 98.")

        lines = page.splitlines()
        assert lines[0] == "# Registration fixtures" and lines[2] == "9 of 98."
        assert "| floor | measured | bound | outcome | counted |" in lines
        for name in FLOORS:
            assert sum(line.startswith(f"| {name} |") for line in lines) == 1, name
        assert "| allen_mean_dice_min | 0.7800 | >= 0.77 | pass |" in page
        assert "- `check_folding`: 0 of 9" in lines
        assert "- `check_position`: 1 of 9 (R219_R219_s001)" in lines
        assert "520 s over 9 sections: 57.8 s a section on average, 90.0 s at most." in lines
        assert "- `allen_402`: it was not aligned" in lines
        table = lines[lines.index("## Sections") + 2 :]
        assert table[0] == "| " + " | ".join(script.SECTION_COLUMNS) + " |"
        assert [line.split(" | ")[0] for line in table[2:]] == [f"| {row['key']}" for row in rows]

    def test_section_row_joins_the_manifest_the_scores_and_the_report(self, script: Any) -> None:
        manifest_row = {
            "set": "R309",
            "file": "brains/R309/R309_s004.npz",
            "v10": {"outline": 0.95, "coverage": 0.94},
            "slice": {"ap": 780, "x_angle": -0.24, "y_angle": -2.03, "region": "C"},
        }
        scores = {
            "method": "dense",
            "candidate": "cut",
            "outline": 0.99,
            "coverage": 0.98,
            "check_folding": False,
            "check_position": True,
            "seconds": 71.5,
        }
        report = {"alignment": {"cut_px": 1200, "damage": 0.08}}

        row = script.section_row("R309_R309_s004", manifest_row, scores, report)

        assert list(row) == list(script.SECTION_COLUMNS)
        assert row == {
            "key": "R309_R309_s004",
            "set": "R309",
            "plate": "R309_s004",
            "region": "C",
            "method": "dense",
            "candidate": "cut",
            "cut_px": 1200,
            "damage": 0.08,
            "outline": 0.99,
            "coverage": 0.98,
            "mean_dice": None,
            "mean_dice_no_cut": None,
            "labels_on_channel_share": None,
            "jaggedness_px": None,
            "previous_dice": None,
            "previous_outline": 0.95,
            "check_folding": False,
            "check_position": True,
            "seconds": 71.5,
        }

    def test_row_of_a_torn_plate_has_no_previous_scores_and_the_share_of_its_channel(
        self, script: Any
    ) -> None:
        manifest_row = {
            "set": "torn",
            "file": "torn/281.npz",
            "source": "allen_281",
            "slice": {"ap": 702, "x_angle": 0.0, "y_angle": 0.0, "region": "A"},
        }
        scores = {"candidate": "cut_refit", "mean_dice": 0.86}

        row = script.section_row("torn_281", manifest_row, scores, None, 0.85, 0.04)

        assert list(row) == list(script.SECTION_COLUMNS)
        assert (row["key"], row["set"], row["plate"]) == ("torn_281", "torn", "281")
        assert (row["mean_dice"], row["mean_dice_no_cut"]) == (0.86, 0.85)
        assert row["labels_on_channel_share"] == 0.04
        assert row["previous_dice"] is None and row["previous_outline"] is None


class TestSelection:
    MANIFEST: dict[str, Any] = {
        "sections": {
            "allen_181": {"set": "allen"},
            "allen_201": {"set": "allen"},
            "R219_R219_s001": {"set": "R219"},
            "R309_R309_s001": {"set": "R309"},
            "R309_R309_s002": {"set": "R309"},
        }
    }

    def test_every_section_is_selected_unless_some_are_named(self, script: Any) -> None:
        assert script.select_sections(self.MANIFEST) == list(self.MANIFEST["sections"])

    def test_sets_and_single_sections_add_up_in_the_order_of_the_manifest(
        self, script: Any
    ) -> None:
        selected = script.select_sections(
            self.MANIFEST, sets=["R309"], sections=["R219_R219_s001", "allen_201"]
        )

        assert selected == ["allen_201", "R219_R219_s001", "R309_R309_s001", "R309_R309_s002"]
        assert script.select_sections(self.MANIFEST, sections=["allen_201"]) == ["allen_201"]

    def test_limit_keeps_the_first_of_the_selection(self, script: Any) -> None:
        assert script.select_sections(self.MANIFEST, sets=["allen", "R309"], limit=3) == [
            "allen_181",
            "allen_201",
            "R309_R309_s001",
        ]

    def test_name_the_manifest_does_not_have_is_refused(self, script: Any) -> None:
        with pytest.raises(ValueError, match="no set named R999 .* it has allen, R219, R309"):
            script.select_sections(self.MANIFEST, sets=["R999"])
        with pytest.raises(ValueError, match="no section named allen_999"):
            script.select_sections(self.MANIFEST, sections=["allen_999"])
        with pytest.raises(ValueError, match="limit has to be 1 or more"):
            script.select_sections(self.MANIFEST, limit=0)

    def test_alignment_is_the_slice_the_manifest_states_without_its_offset(
        self, script: Any
    ) -> None:
        row = {
            "slice": {
                "ap": 713,
                "x_angle": -0.24,
                "y_angle": -2.03,
                "region": "C",
                "hemisphere": "L",
                "reference_offset": 35,
                "tilt": "linear",
            }
        }

        alignment = script.alignment_of("R309_R309_s001", row)

        assert alignment.section_name == "R309_R309_s001"
        assert (alignment.ap_position, alignment.x_angle, alignment.y_angle) == (713, -0.24, -2.03)
        assert (alignment.region, alignment.hemisphere) == ("C", "L")
        assert alignment.tilt_model == "linear" and alignment.z_angle == 0.0


class TestOutputDirectory:
    def test_directory_inside_the_belljar_home_or_the_fixtures_is_refused(
        self, script: Any, tmp_path: Path
    ) -> None:
        fixtures = tmp_path / "fixtures" / "registration"
        fixtures.mkdir(parents=True)

        inside_home = script.refuse_output_dir(Path.home() / ".belljar" / "runs" / "one", fixtures)
        inside_fixtures = script.refuse_output_dir(fixtures / "out", fixtures)

        assert inside_home is not None and "lies inside the Belljar home directory" in inside_home
        assert inside_fixtures is not None and "lies inside the fixtures" in inside_fixtures
        assert script.refuse_output_dir(Path.home() / ".belljar", fixtures) is not None
        assert script.refuse_output_dir(tmp_path / "out", fixtures) is None

    def test_run_that_names_such_a_directory_ends_with_2_before_anything_is_written(
        self, script: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        fixtures = tmp_path / "registration"
        fixtures.mkdir()
        row = {"set": "allen", "file": "allen/181.npz", "slice": _slice(452)}
        (fixtures / "manifest.json").write_text(
            json.dumps({"sections": {"allen_181": row}, "floors": {}}), encoding="utf-8"
        )

        code = script.main(
            [
                "--fixtures",
                str(fixtures),
                "--home",
                str(tmp_path / "home"),
                "--output",
                str(fixtures / "out"),
            ]
        )

        assert code == 2
        assert "lies inside the fixtures" in capsys.readouterr().err
        assert sorted(path.name for path in fixtures.iterdir()) == ["manifest.json"]
        assert not (tmp_path / "home").exists()

    def test_run_without_a_manifest_ends_with_2(
        self, script: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code = script.main(["--fixtures", str(tmp_path), "--output", str(tmp_path / "out")])

        assert code == 2
        assert "The fixtures could not be read" in capsys.readouterr().err
        assert not (tmp_path / "out").exists()


class TestFloorsThatCouldNotBeMeasured:
    def test_floor_not_measured_over_the_whole_manifest_fails_and_says_so(
        self, script: Any
    ) -> None:
        plates = [_plate("281", 0.8, 0.7, mean_dice_no_cut=None)]

        checks = _by_name(script.check_floors(plates, FLOORS, whole_manifest=True))

        for name in (
            "r309_mean_outline_min",
            "r309_damaged_cut_outline_min",
            "r309_coverage_min_every_section",
            "brains_mean_outline_min",
            "brains_outline_below_v10_max",
            "untouched_plates_cut_on_vs_off_dice_within",
        ):
            assert checks[name].measured is None and checks[name].passed is False, name
            assert checks[name].outcome == "FAIL"
            assert checks[name].counted.endswith(
                "; fails for not being measured over the whole manifest"
            )
        assert "the pass without the cut was not run or not scored" in (
            checks["untouched_plates_cut_on_vs_off_dice_within"].counted
        )
        assert checks["allen_mean_dice_min"].passed is True
        assert script.exit_code(list(checks.values()), {}) == 1

    def test_floor_without_a_rule_fails_over_the_whole_manifest(self, script: Any) -> None:
        floors = {**FLOORS, "a_floor_added_since": 0.5}

        whole = _by_name(script.check_floors(_passing_rows(), floors, whole_manifest=True))
        part = _by_name(script.check_floors(_passing_rows(), floors))

        assert whole["a_floor_added_since"].outcome == "FAIL"
        assert whole["a_floor_added_since"].counted == (
            "this script has no rule for it; fails for not being measured over the whole manifest"
        )
        assert part["a_floor_added_since"].outcome == "not measured"
        others = [check for name, check in whole.items() if name != "a_floor_added_since"]
        assert [check.outcome for check in others] == ["pass"] * len(FLOORS)

    def test_floor_the_manifest_does_not_state_is_measured_and_fails_over_the_whole_manifest_alone(
        self, script: Any
    ) -> None:
        left_out = ("allen_mean_dice_min", "brains_outline_below_v10_max")
        floors = {name: bound for name, bound in FLOORS.items() if name not in left_out}

        whole = script.check_floors(_passing_rows(), floors, whole_manifest=True)
        part = script.check_floors(_passing_rows(), floors)

        assert [check.name for check in whole] == [*floors, *left_out]
        measured = {
            "allen_mean_dice_min": (
                pytest.approx((0.80 + 0.78 + 0.76) / 3),
                "mean of the mean Dice of 3 Allen plates",
            ),
            "brains_outline_below_v10_max": (
                pytest.approx(0.95 - 0.970),
                "largest shortfall of the outline Dice below that of the previous version, of 4 "
                "sections of the brains; left out for being restricted to a region: 0; the "
                "largest is that of R236_R236_s001",
            ),
        }
        for check in whole[-2:]:
            value, counted = measured[check.name]
            assert (check.measured, check.bound, check.outcome) == (value, "not stated", "FAIL")
            assert check.counted == (
                f"{counted}; the manifest does not state this floor; fails for not being stated "
                "over the whole manifest"
            )
        assert [check.outcome for check in whole[:-2]] == ["pass"] * len(floors)
        assert script.exit_code(whole, {}) == 1
        for check in part[-2:]:
            value, counted = measured[check.name]
            assert (check.measured, check.bound, check.outcome) == (
                value,
                "not stated",
                "not judged",
            )
            assert check.counted == f"{counted}; the manifest does not state this floor"
        assert script.exit_code(part, {}) == 0
        row = script.floors_table(whole)[-1]
        assert row[:4] == ["brains_outline_below_v10_max", "-0.0200", "not stated", "FAIL"]

    def test_unstated_floor_with_nothing_to_measure_it_on_is_shown_without_a_value(
        self, script: Any
    ) -> None:
        floors = {
            name: bound
            for name, bound in FLOORS.items()
            if name not in ("r309_mean_outline_min", "cut_fires_on_no_untouched_plate_except")
        }

        checks = _by_name(script.check_floors([_plate("281", 0.8, 0.7)], floors))

        outline = checks["r309_mean_outline_min"]
        assert (outline.measured, outline.bound, outline.outcome) == (
            None,
            "not stated",
            "not measured",
        )
        assert outline.counted == (
            "mean outline Dice of 0 R309 sections; the manifest does not state this floor"
        )
        # What this floor counts depends on the plates the manifest excepts.
        excepted = checks["cut_fires_on_no_untouched_plate_except"]
        assert (excepted.measured, excepted.outcome) == (None, "not measured")
        assert excepted.counted == "the manifest does not state this floor"

    @pytest.mark.parametrize("whole_manifest", [False, True])
    def test_plate_scored_without_dice_fails_the_floors_it_counts_towards(
        self, script: Any, whole_manifest: bool
    ) -> None:
        rows = [
            _plate("281", 0.9, 0.7),
            _plate("301", None, 0.7, mean_dice_no_cut=None, jaggedness_px=None),
        ]

        checks = _by_name(script.check_floors(rows, FLOORS, whole_manifest))

        mean = checks["allen_mean_dice_min"]
        assert mean.measured == pytest.approx(0.9) and mean.passed is False
        assert mean.counted == (
            "mean of the mean Dice of 1 Allen plate; fails for having no value for allen_301"
        )
        for name in (
            "allen_plate_dice_below_v10_max",
            "allen_jaggedness_max_px",
            "untouched_plates_cut_on_vs_off_dice_within",
        ):
            assert checks[name].passed is False, name
            assert checks[name].counted.endswith("; fails for having no value for allen_301")
        assert checks["cut_fires_on_no_untouched_plate_except"].passed is True
        assert script.exit_code(list(checks.values()), {}) == 1

    def test_section_that_was_not_scored_counts_against_the_floors_of_its_set(
        self, script: Any
    ) -> None:
        manifest_row = {
            "set": "R309",
            "file": "brains/R309/R309_s009.npz",
            "v10": {"outline": 0.95},
            "slice": {"region": "A"},
        }
        rows = [
            _brain("R309", 1, 0.99, 0.9, candidate="cut"),
            script.section_row("R309_R309_s009", manifest_row),
        ]

        checks = _by_name(script.check_floors(rows, FLOORS))

        assert rows[1]["outline"] is None and rows[1]["previous_outline"] == 0.95
        for name in (
            "r309_mean_outline_min",
            "r309_damaged_cut_outline_min",
            "r309_coverage_min_every_section",
            "brains_mean_outline_min",
            "brains_outline_below_v10_max",
        ):
            assert checks[name].passed is False, name
            assert "no value for R309_R309_s009" in checks[name].counted
        # The value over the sections that have one is still shown.
        assert checks["r309_mean_outline_min"].measured == pytest.approx(0.99)

    def test_plate_missing_from_the_pass_without_the_cut_fails_its_floor(self, script: Any) -> None:
        rows = [_plate("281", 0.8, 0.7), _plate("301", 0.8, 0.7, mean_dice_no_cut=None)]

        check = _by_name(script.check_floors(rows, FLOORS))[
            "untouched_plates_cut_on_vs_off_dice_within"
        ]

        assert check.measured == 0 and check.passed is False
        assert "over all the Allen plates selected: 1 plate" in check.counted
        assert check.counted.endswith("; fails for having no value for allen_301")

    def test_plate_whose_candidate_is_not_known_fails_the_floor_of_the_cut(
        self, script: Any
    ) -> None:
        rows = [_plate("281", 0.8, 0.7), _plate("301", 0.8, 0.7, candidate=None)]

        check = _by_name(script.check_floors(rows, FLOORS))[
            "cut_fires_on_no_untouched_plate_except"
        ]

        assert check.measured == 0 and check.passed is False
        assert check.counted.endswith("; fails for having no value for allen_301")


class TestBounds:
    @pytest.mark.parametrize(
        ("beyond", "holds"), [(0.0, True), (1e-12, True), (1e-6, False), (-1e-6, True)]
    )
    def test_shortfall_may_pass_its_allowance_by_rounding_alone(
        self, script: Any, beyond: float, holds: bool
    ) -> None:
        # The plates may be 0.005 below the previous version and the brains not at all.
        plates = [_plate("281", 0.75 - 0.005 - beyond, 0.75)]
        brains = [_brain("R236", 1, 0.96 - beyond, 0.96)]

        checks = _by_name(script.check_floors([*plates, *brains], FLOORS))

        for name in ("allen_plate_dice_below_v10_max", "brains_outline_below_v10_max"):
            assert checks[name].passed is holds, name
            assert f"; {0 if holds else 1} below by more than the allowance" in checks[name].counted
        assert checks["allen_plate_dice_below_v10_max"].measured == pytest.approx(0.005 + beyond)

    @pytest.mark.parametrize("stated", [True, False])
    def test_bound_stated_as_true_or_false_is_not_read_as_a_number(
        self, script: Any, stated: bool
    ) -> None:
        floors = {**FLOORS, "allen_mean_dice_min": stated, "allen_jaggedness_max_px": stated}

        checks = _by_name(script.check_floors(_passing_rows(), floors))

        for name in ("allen_mean_dice_min", "allen_jaggedness_max_px"):
            assert checks[name].measured is None and checks[name].passed is False
            assert checks[name].counted == (
                f"the manifest gives {stated} where a number is expected"
            )
        assert script.exit_code(list(checks.values()), {}) == 1

    @pytest.mark.parametrize(
        ("name", "stated", "expected"),
        [
            ("allen_plate_dice_below_v10_max", True, "a number"),
            ("brains_outline_below_v10_max", "0.0", "a number"),
            ("cut_fires_on_no_untouched_plate_except", "382", "a list of names"),
            ("r309_mean_outline_min", "0.97", "a number"),
            ("brains_mean_outline_min", float("nan"), "a number"),
        ],
    )
    def test_bound_of_another_kind_than_its_floor_takes_fails_the_floor(
        self, script: Any, name: str, stated: Any, expected: str
    ) -> None:
        check = _by_name(script.check_floors(_passing_rows(), {**FLOORS, name: stated}))[name]

        assert check.passed is False
        assert check.counted == f"the manifest gives {stated!r} where {expected} is expected"

    def test_floor_of_the_cut_is_said_to_be_over_all_the_plates(self, script: Any) -> None:
        check = _by_name(script.check_floors(_passing_rows(), FLOORS))[
            "untouched_plates_cut_on_vs_off_dice_within"
        ]

        assert check.counted.startswith(
            "distance between the means of the mean Dice with the cut and without it, over all "
            "the Allen plates selected: 3 plates; "
        )

    def test_no_text_of_the_tables_names_the_previous_version_by_its_number(
        self, script: Any
    ) -> None:
        rows = _passing_rows()
        checks = script.check_floors(rows, FLOORS)
        page = script.markdown(checks, rows, {}, "9 of 98.")

        texts = [check.counted for check in checks] + list(script.SECTION_COLUMNS)

        assert not [text for text in texts if "v10" in text]
        assert "previous_dice" in script.SECTION_COLUMNS
        assert "shortfall of the mean Dice below that of the previous version" in page
        assert "shortfall of the outline Dice below that of the previous version" in page


LOADS: list[str] = []


def _refuse_to_load() -> None:
    LOADS.append("a pickle")
    raise RuntimeError("this pickle was loaded")


class _RaisesWhenLoaded:
    """An object whose pickle raises when it is loaded."""

    def __reduce__(self) -> tuple[Any, tuple[()]]:
        return (_refuse_to_load, ())


PLATES = ("allen_101", "allen_102")
BRAIN_SECTIONS = ("R309_R309_s001", "R309_R309_s002")
TORN_PLATES = ("torn_101",)
SECTIONS = (*PLATES, *BRAIN_SECTIONS, *TORN_PLATES)
# Labels two rows deeper than the hand-drawn ones lie on the last two of these rows.
CHANNEL_ROWS = slice(2, 24)


def _slice(ap: int, region: str = "A") -> dict[str, Any]:
    return {
        "ap": ap,
        "x_angle": 0.0,
        "y_angle": 0.0,
        "region": region,
        "hemisphere": "L",
        "reference_offset": 35,
        "tilt": "linear",
    }


def _write_fixtures(root: Path) -> Path:
    """A fixture folder of two plates, two sections of a brain and a torn plate.

    All are the synthetic cortex.
    """
    folder = root / "registration"
    (folder / "allen").mkdir(parents=True)
    (folder / "brains" / "R309").mkdir(parents=True)
    (folder / "torn").mkdir()
    sections: dict[str, Any] = {}
    for index, key in enumerate(PLATES):
        file = f"allen/{key.removeprefix('allen_')}.npz"
        np.savez(folder / file, tissue=syn.cortex_tissue(), hand_labels=syn.cortex_labels())
        sections[key] = {
            "set": "allen",
            "file": file,
            "v10": {"dice": 0.5},
            "slice": _slice(400 + index),
        }
    for index, key in enumerate(BRAIN_SECTIONS):
        file = f"brains/R309/{key.removeprefix('R309_')}.npz"
        np.savez(folder / file, tissue=syn.cortex_tissue(), tissue_mask=syn.cortex_tissue_mask())
        sections[key] = {
            "set": "R309",
            "file": file,
            "v10": {"outline": 0.9},
            "slice": _slice(700 + index),
        }
    channel = np.zeros(syn.cortex_tissue().shape, bool)
    channel[CHANNEL_ROWS] = True
    for index, key in enumerate(TORN_PLATES):
        file = f"torn/{key.removeprefix('torn_')}.npz"
        np.savez(
            folder / file,
            tissue=syn.cortex_tissue(),
            hand_labels=syn.cortex_labels(),
            channel=channel,
        )
        sections[key] = {"set": "torn", "file": file, "slice": _slice(400 + index)}
    manifest = {"sections": sections, "floors": FLOORS, "tolerances": {}}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def _write_aligned(
    output: Path, group: str, key: str, shift: int = 0, candidate: str = "first"
) -> None:
    """The labels and the report of a section as the align step leaves them, without its images."""
    folder = output / "aligned" / group
    folder.mkdir(parents=True, exist_ok=True)
    tissue, labels = syn.cortex_tissue(), syn.cortex_labels(shift)
    groups = StructureGroups.from_structure_map(syn.synthetic_structure_map())
    measures = section_measures(tissue, labels, tissue_reference_mask(tissue), groups)
    report = {
        "schema": REPORT_SCHEMA,
        "section": key,
        "seconds": 12.5,
        "method": {"name": "dense", "fallback_reason": None},
        "polarity": {"polarity": "fluorescence"},
        "alignment": {"candidate": candidate, "cut_px": 0, "damage": 0.0},
        "measures": measures.to_dict(),
        "measures_mask": MEASURES_MASK,
        "check_folding": False,
        "check_position": False,
    }
    syn.write_label_file(folder / f"Annotation_{key}.tif", labels)
    (folder / f"Report_{key}.json").write_text(json.dumps(report), encoding="utf-8")


def _write_run(output: Path, leave_out: tuple[str, ...] = ()) -> Path:
    """An output directory in which every section but those left out is aligned, in each pass."""
    for key in PLATES:
        if key not in leave_out:
            _write_aligned(output, "allen", key, shift=2)
            _write_aligned(output, "allen_no_cut", key, shift=2)
    for key in BRAIN_SECTIONS:
        if key not in leave_out:
            _write_aligned(output, "brains", key, candidate="cut")
    for key in TORN_PLATES:
        if key not in leave_out:
            _write_aligned(output, "torn", key, shift=2, candidate="cut")
            _write_aligned(output, "torn_no_cut", key, shift=2)
    return output


@pytest.fixture
def fixtures(tmp_path: Path) -> Path:
    return _write_fixtures(tmp_path / "fixtures")


@pytest.fixture
def no_alignment(script: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The synthetic structures in the place of the atlas, and an align step that may not run."""

    class Atlas:
        atlas_name, reference_name, files = "synthetic", "synthetic_reference", ()
        structure_map = syn.synthetic_structure_map()

    def refuse(config: Any) -> None:
        raise AssertionError("no section may be aligned here")

    monkeypatch.setattr(script, "create_atlas_provider", lambda config: Atlas())
    monkeypatch.setattr(script, "AlignStep", refuse)


def _arguments(fixtures: Path, output: Path, *more: str) -> list[str]:
    home = str(fixtures.parent / "home")
    return ["--fixtures", str(fixtures), "--output", str(output), "--home", home, *more]


def _record(
    script: Any, fixtures: Path, exact: bool = False, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    manifest = json.loads((fixtures / "manifest.json").read_text(encoding="utf-8"))
    config = script.run_config(fixtures.parent / "home", exact, overrides)
    atlas = script.create_atlas_provider(config)
    return script.run_record(config, atlas, fixtures, manifest, list(SECTIONS), exact, overrides)


class TestRunRecord:
    def test_record_names_the_switch_the_version_the_files_and_every_section(
        self, script: Any, fixtures: Path
    ) -> None:
        record = _record(script, fixtures, exact=True)

        assert list(record) == [
            "exact",
            "belljar_version",
            "settings",
            "overrides",
            "weights",
            "atlas",
            "sections",
        ]
        assert len(record["settings"]) == 64 and record["overrides"] == {}
        assert record["exact"] is True and record["belljar_version"] == script.belljar.__version__
        assert record["weights"] == [
            {"name": file.name, "file_name": file.file_name, "sha256": file.sha256}
            for file in REGISTRATION_WEIGHTS
        ]
        assert record["atlas"]["name"] == BelljarConfig().atlas.atlas_name
        assert record["atlas"]["files"] == [
            {"name": file.name, "file_name": file.file_name, "sha256": file.sha256}
            for file in (ANNOTATION_2022, AVERAGED_NISSL)
        ]
        assert list(record["sections"]) == list(SECTIONS)
        for identity in record["sections"].values():
            assert list(identity) == ["row", "file"]
            assert all(len(digest) == 64 for digest in identity.values())
        json.dumps(record, allow_nan=False)
        assert not (fixtures.parent / "home").exists()

    def test_same_fixtures_give_the_same_record_and_no_difference(
        self, script: Any, fixtures: Path
    ) -> None:
        record = _record(script, fixtures)

        assert _record(script, fixtures) == record
        assert script.record_differences(json.loads(json.dumps(record)), record) == []

    def test_changed_switch_version_weights_and_atlas_are_each_named(
        self, script: Any, fixtures: Path
    ) -> None:
        record = _record(script, fixtures)
        earlier = json.loads(json.dumps(record))
        earlier["exact"] = True
        earlier["belljar_version"] = "1.9.0"
        earlier["settings"] = "f" * 64
        earlier["weights"][0]["sha256"] = "0" * 64
        earlier["atlas"]["reference"] = "single_brain_nissl"

        differences = script.record_differences(earlier, record)

        assert [line.partition(":")[0] for line in differences] == [
            "exact",
            "belljar_version",
            "settings",
            "weights",
            "atlas",
        ]
        assert differences[0] == "exact: recorded true, now false"
        assert differences[1].startswith('belljar_version: recorded "1.9.0", now ')
        assert differences[2] == f'settings: recorded "{"f" * 64}", now "{record["settings"]}"'
        assert "0" * 64 in differences[3] and REGISTRATION_WEIGHTS[0].sha256 in differences[3]
        assert "single_brain_nissl" in differences[4]

    def test_changed_slice_and_changed_fixture_file_are_named_by_their_section(
        self, script: Any, fixtures: Path
    ) -> None:
        earlier = _record(script, fixtures)
        manifest = json.loads((fixtures / "manifest.json").read_text(encoding="utf-8"))
        manifest["sections"]["allen_102"]["slice"]["ap"] += 1
        (fixtures / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        np.savez(
            fixtures / "brains" / "R309" / "R309_s001.npz",
            tissue=syn.cortex_tissue()[::-1],
            tissue_mask=syn.cortex_tissue_mask(),
        )

        differences = script.record_differences(earlier, _record(script, fixtures))

        assert differences == [
            "section allen_102: its row of the manifest changed",
            "section R309_R309_s001: its fixture file changed",
        ]

    def test_settings_are_those_that_change_a_result_and_not_where_the_files_are(
        self, script: Any, fixtures: Path, tmp_path: Path
    ) -> None:
        manifest = json.loads((fixtures / "manifest.json").read_text(encoding="utf-8"))

        def settings(config: BelljarConfig) -> str:
            atlas = script.create_atlas_provider(config)
            record = script.run_record(config, atlas, fixtures, manifest, list(PLATES), False)
            return record["settings"]

        here = BelljarConfig(home_dir=tmp_path / "one")
        elsewhere = BelljarConfig(home_dir=tmp_path / "another")
        finer = BelljarConfig(home_dir=tmp_path / "one")
        finer.refinement.tile_iterations += 1
        uncut = BelljarConfig(home_dir=tmp_path / "one")
        uncut.atlas_cut.min_damage = 0.5

        assert settings(here) == settings(elsewhere)
        assert len({settings(here), settings(finer), settings(uncut)}) == 3
        stated = script.run_settings(here)
        assert list(stated) == ["config", "config_without_cut", "polarity"]
        assert "home_dir" not in stated["config"] and stated["polarity"] == "fluorescence"
        assert stated["config"]["atlas_cut"]["enabled"] is True
        assert stated["config_without_cut"]["atlas_cut"]["enabled"] is False
        assert str(tmp_path) not in json.dumps(stated)

    def test_sections_of_one_record_alone_are_no_difference(
        self, script: Any, fixtures: Path
    ) -> None:
        record = _record(script, fixtures)
        earlier = json.loads(json.dumps(record))
        del earlier["sections"]["allen_102"]
        earlier["sections"]["allen_999"] = {"row": "0" * 64, "file": "0" * 64}

        assert script.record_differences(earlier, record) == []

    def test_record_that_states_less_is_told_from_this_run_by_what_it_lacks(
        self, script: Any, fixtures: Path
    ) -> None:
        record = _record(script, fixtures)
        earlier = {"exact": False, "belljar_version": record["belljar_version"]}

        differences = script.record_differences(earlier, record)

        assert [line.partition(":")[0] for line in differences] == [
            "settings",
            "weights",
            "atlas",
            "sections",
        ]
        assert differences[0] == "settings: the record does not state the settings of its run"
        assert differences[1].startswith("weights: not recorded, now [")
        assert differences[3] == "sections: not recorded"
        assert script.record_differences([1, 2], record) == [
            "the file does not hold a record of a run"
        ]


class TestSettingsFile:
    def test_overrides_take_the_place_of_the_defaults_they_name(
        self, script: Any, tmp_path: Path
    ) -> None:
        plain = script.run_config(tmp_path, exact=True)
        overridden = script.run_config(
            tmp_path,
            exact=True,
            overrides={
                "atlas_cut": {"polish_both_candidates": True},
                "dense_registration": {"polish_iterations": 7},
            },
        )

        assert plain == BelljarConfig(
            home_dir=tmp_path,
            dense_registration=DenseRegistrationConfig(exact=True),
            align=AlignConfig(fetch_weights=False, classical_fallback=False),
        )
        assert overridden.atlas_cut.polish_both_candidates is True
        assert overridden.atlas_cut.fit_margin == plain.atlas_cut.fit_margin
        assert overridden.dense_registration.polish_iterations == 7
        assert overridden.dense_registration.exact is True
        assert overridden.align == plain.align and overridden.home_dir == tmp_path
        assert script.run_config(tmp_path, exact=True, overrides={}) == plain

    def test_pass_without_the_cut_keeps_the_other_settings_of_the_cut(
        self, script: Any, tmp_path: Path
    ) -> None:
        config = script.run_config(tmp_path, False, {"atlas_cut": {"fit_margin": 0.02}})

        uncut = script.without_cut(config)

        assert uncut.atlas_cut.enabled is False and uncut.atlas_cut.fit_margin == 0.02
        assert config.atlas_cut.enabled is True
        assert uncut.model_copy(update={"atlas_cut": config.atlas_cut}) == config

    @pytest.mark.parametrize(
        ("overrides", "refusal"),
        [
            ({"atlas_cut": {"polish_both": False}}, "atlas_cut.polish_both: there is no such"),
            ({"atlas_cuts": {}}, "atlas_cuts: there is no such setting"),
            ({"atlas_cut": {"fit_margin": 3}}, "atlas_cut.fit_margin: Input should be less"),
            ({"atlas_cut": 3}, "atlas_cut: Input should be a valid dictionary"),
            ({"dense_registration": 3}, "dense_registration: Input should be a valid dict"),
            ({"home_dir": "/elsewhere"}, "home_dir: set by the run itself"),
            (
                {"dense_registration": {"exact": True}, "align": {"fetch_weights": True}},
                "dense_registration.exact, align.fetch_weights: set by the run itself",
            ),
            ({"align": {"classical_fallback": True}}, "align.classical_fallback: set by the"),
        ],
    )
    def test_overrides_that_cannot_be_used_are_refused_by_the_name_of_the_setting(
        self, script: Any, tmp_path: Path, overrides: dict[str, Any], refusal: str
    ) -> None:
        with pytest.raises(ValueError, match=refusal):
            script.run_config(tmp_path, False, overrides)

    def test_overrides_are_part_of_what_identifies_a_run(
        self, script: Any, fixtures: Path, no_alignment: None
    ) -> None:
        plain = _record(script, fixtures)
        overrides = {"atlas_cut": {"polish_both_candidates": True}}
        overridden = _record(script, fixtures, overrides=overrides)
        to_the_default = _record(script, fixtures, overrides={"atlas_cut": {"enabled": True}})

        assert overridden["overrides"] == overrides
        assert overridden["settings"] != plain["settings"]
        (difference,) = script.record_differences(json.loads(json.dumps(plain)), overridden)
        assert difference.startswith("settings: recorded ")
        assert to_the_default["settings"] == plain["settings"]
        assert script.record_differences(json.loads(json.dumps(plain)), to_the_default) == []

    def test_resume_under_other_settings_is_refused(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        output = _write_run(tmp_path / "out")
        record = json.dumps(_record_of_the_synthetic_run(script, fixtures))
        (output / "settings.json").write_text(record, encoding="utf-8")
        settings = tmp_path / "settings.json"
        settings.write_text('{"atlas_cut": {"polish_both_candidates": true}}', encoding="utf-8")

        code = script.main(_arguments(fixtures, output, "--resume", "--settings", str(settings)))

        said = capsys.readouterr().err
        assert code == 2
        assert f"{output} holds another run than this one, by its settings.json" in said
        assert "  settings: recorded " in said
        assert (output / "settings.json").read_text(encoding="utf-8") == record

    def test_run_under_a_settings_file_records_and_names_what_it_overrides(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        overrides = {"atlas_cut": {"polish_both_candidates": True}}
        output = _write_run(tmp_path / "out")
        record = _record_of_the_synthetic_run(script, fixtures, overrides=overrides)
        (output / "settings.json").write_text(json.dumps(record), encoding="utf-8")
        settings = tmp_path / "settings.json"
        settings.write_text(json.dumps(overrides), encoding="utf-8")

        code = script.main(_arguments(fixtures, output, "--resume", "--settings", str(settings)))

        captured = capsys.readouterr()
        assert code == 0, captured.out
        stated = 'Settings overridden: {"atlas_cut": {"polish_both_candidates": true}}.'
        assert stated in captured.err
        assert stated in (output / "floors.md").read_text(encoding="utf-8")
        floors = json.loads((output / "floors.json").read_text(encoding="utf-8"))
        assert floors["record"]["overrides"] == overrides
        assert floors["record"]["settings"] == record["settings"]

    @pytest.mark.parametrize(
        ("content", "refusal"),
        [
            (None, "could not be read"),
            ('{"atlas_cut": {"polish_bo', "could not be read"),
            ("[1, 2]", "holds [1, 2], where a mapping of settings is expected"),
            ('{"atlas_cut": {"polish_both": false}}', "atlas_cut.polish_both: there is no such"),
            ('{"dense_registration": {"exact": true}}', "dense_registration.exact: set by the"),
        ],
    )
    def test_settings_file_that_cannot_be_used_ends_with_2_before_anything_is_written(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        content: str | None,
        refusal: str,
    ) -> None:
        settings = tmp_path / "settings.json"
        if content is not None:
            settings.write_text(content, encoding="utf-8")

        code = script.main(_arguments(fixtures, tmp_path / "out", "--settings", str(settings)))

        said = capsys.readouterr().err
        assert code == 2
        assert said.startswith(f"The settings of {settings} cannot be used: ")
        assert refusal in said
        assert not (tmp_path / "out").exists()

    def test_help_and_the_description_of_the_script_say_what_a_settings_file_holds(
        self, script: Any, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit):
            script.main(["--help"])
        said = " ".join(capsys.readouterr().out.split())

        assert "--settings FILE" in said
        assert '{"atlas_cut": {"polish_both_candidates": true}}' in said
        assert "a resume under other settings is refused" in said
        assert "``--settings FILE`` names a JSON file of settings" in script.__doc__
        assert "--sets torn" in script.__doc__


class TestResume:
    def test_resume_into_aligned_sections_without_a_record_is_refused(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        output = _write_run(tmp_path / "out")

        code = script.main(_arguments(fixtures, output, "--resume"))

        assert code == 2
        assert f"{output} holds aligned sections and no settings.json" in capsys.readouterr().err
        assert not (output / "settings.json").exists() and not (output / "floors.json").exists()

    def test_resume_from_a_record_cut_short_is_refused_without_a_traceback(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        output = _write_run(tmp_path / "out")
        (output / "settings.json").write_text('{"exact": fal', encoding="utf-8")

        code = script.main(_arguments(fixtures, output, "--resume"))

        said = capsys.readouterr().err
        assert code == 2
        assert f"{output / 'settings.json'} could not be read" in said
        assert "a resume needs the record of the run it goes on with" in said
        assert (output / "settings.json").read_text(encoding="utf-8") == '{"exact": fal'

    @pytest.mark.parametrize(
        "recorded", ["another switch", "other settings", "no settings", "less than a run states"]
    )
    def test_resume_of_another_run_is_refused_with_what_differs(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        recorded: str,
    ) -> None:
        output = _write_run(tmp_path / "out")
        earlier = _record_of_the_synthetic_run(script, fixtures)
        earlier_settings = earlier["settings"]
        if recorded == "another switch":
            earlier["exact"] = True
            expected = "exact: recorded true, now false"
        elif recorded == "other settings":
            earlier["settings"] = "f" * 64
            expected = f'settings: recorded "{"f" * 64}", now "{earlier_settings}"'
        elif recorded == "no settings":
            del earlier["settings"]
            expected = "settings: the record does not state the settings of its run"
        else:
            earlier = {"exact": False, "belljar_version": earlier["belljar_version"]}
            expected = "sections: not recorded"
        before = json.dumps(earlier)
        (output / "settings.json").write_text(before, encoding="utf-8")

        code = script.main(_arguments(fixtures, output, "--resume"))

        said = capsys.readouterr().err
        assert code == 2
        assert f"{output} holds another run than this one, by its settings.json" in said
        assert expected in said.splitlines()[-1] or f"  {expected}" in said.splitlines()
        assert (output / "settings.json").read_text(encoding="utf-8") == before
        assert not (output / "floors.json").exists()

    def test_resume_is_refused_for_aligned_sections_the_record_does_not_cover(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        output = _write_run(tmp_path / "out")
        earlier = _record_of_the_synthetic_run(script, fixtures)
        del earlier["sections"]["allen_102"]
        (output / "settings.json").write_text(json.dumps(earlier), encoding="utf-8")

        code = script.main(_arguments(fixtures, output, "--resume"))

        assert code == 2
        assert (
            f"{output} holds aligned files of sections its settings.json does not record: allen_102"
        ) in capsys.readouterr().err

    def test_resume_of_the_same_run_goes_on_and_keeps_the_sections_recorded_before(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        output = _write_run(tmp_path / "out")
        earlier = _record_of_the_synthetic_run(script, fixtures)
        earlier["sections"]["allen_777"] = {"row": "0" * 64, "file": "1" * 64}
        (output / "settings.json").write_text(json.dumps(earlier), encoding="utf-8")

        code = script.main(_arguments(fixtures, output, "--resume"))

        captured = capsys.readouterr()
        assert code == 0, captured.out
        assert captured.err.count("there already: 2 of 2 sections") == 3
        assert captured.err.count("there already: 1 of 1 section") == 2
        record = json.loads((output / "settings.json").read_text(encoding="utf-8"))
        assert sorted(record["sections"]) == sorted([*SECTIONS, "allen_777"])
        floors = json.loads((output / "floors.json").read_text(encoding="utf-8"))
        assert floors["whole_manifest"] is True
        assert floors["record"] == {
            name: value for name, value in record.items() if name != "sections"
        }
        assert [floor["outcome"] for floor in floors["floors"]] == ["pass"] * len(FLOORS)

    def test_manifest_cut_short_ends_with_2_without_a_traceback(
        self, script: Any, fixtures: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        (fixtures / "manifest.json").write_text('{"sections": {"allen_1', encoding="utf-8")

        code = script.main(_arguments(fixtures, tmp_path / "out"))

        said = capsys.readouterr().err
        assert code == 2
        assert f"The fixtures could not be read: {fixtures / 'manifest.json'} could not be" in said
        assert not (tmp_path / "out").exists()

    def test_name_the_manifest_does_not_have_ends_with_2_and_says_which(
        self, script: Any, fixtures: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code = script.main(_arguments(fixtures, tmp_path / "out", "--sets", "R999"))

        assert code == 2
        assert capsys.readouterr().err == (
            "no set named R999 in the manifest; it has allen, R309, torn\n"
        )
        assert not (tmp_path / "out").exists()


class TestManifest:
    def test_manifest_of_the_fixture_folder_has_no_problem(
        self, script: Any, fixtures: Path
    ) -> None:
        manifest = json.loads((fixtures / "manifest.json").read_text(encoding="utf-8"))

        assert script.manifest_problems(manifest) == []
        assert script.manifest_problems(manifest, list(SECTIONS)) == []

    @pytest.mark.parametrize(
        ("manifest", "problems"),
        [
            ([1, 2], ["it does not hold a mapping"]),
            (
                {"sections": [], "tolerances": {}},
                [
                    "sections is [], where a mapping is expected",
                    "floors is missing, where a mapping is expected",
                ],
            ),
            (
                {
                    "sections": {"a": 3, "b": {}, "c": {"set": 7}, "d": {"set": "allen"}},
                    "floors": [],
                },
                [
                    "floors is [], where a mapping is expected",
                    "section a is 3, where a mapping is expected",
                    "section b: set is missing, where a name is expected",
                    "section c: set is 7, where a name is expected",
                ],
            ),
        ],
    )
    def test_manifest_of_another_shape_is_refused_with_what_is_wrong(
        self, script: Any, manifest: Any, problems: list[str]
    ) -> None:
        assert script.manifest_problems(manifest) == problems

    def test_selected_section_with_a_slice_that_cannot_be_read_is_named_with_the_key(
        self, script: Any, fixtures: Path
    ) -> None:
        manifest = json.loads((fixtures / "manifest.json").read_text(encoding="utf-8"))
        rows = manifest["sections"]
        del rows["allen_101"]["slice"]["ap"]
        rows["allen_101"]["slice"]["x_angle"] = "0.5"
        rows["allen_101"]["slice"]["tilt"] = "curved"
        rows["allen_102"]["slice"]["y_angle"] = True
        rows["allen_102"]["slice"]["region"] = 3
        del rows["allen_102"]["slice"]["tilt"]
        rows["R309_R309_s001"]["slice"] = "coronal"
        del rows["R309_R309_s001"]["file"]
        rows["R309_R309_s002"]["v10"] = 0.9
        rows["R309_R309_s002"]["slice"]["hemisphere"] = None

        problems = script.manifest_problems(manifest, [*PLATES, *BRAIN_SECTIONS])

        assert problems == [
            "section allen_101: slice.ap is missing, where a number is expected",
            "section allen_101: slice.x_angle is '0.5', where a number is expected",
            "section allen_101: slice.tilt is 'curved', where rotation or linear is expected",
            "section allen_102: slice.y_angle is True, where a number is expected",
            "section allen_102: slice.region is 3, where a name is expected",
            "section R309_R309_s001: file is missing, where a file name is expected",
            "section R309_R309_s001: slice is 'coronal', where a mapping is expected",
            "section R309_R309_s002: v10 is 0.9, where a mapping is expected",
            "section R309_R309_s002: slice.hemisphere is missing, where a name is expected",
        ]
        # A section that is not selected is not read, and neither are its faults.
        assert script.manifest_problems(manifest, []) == []

    def test_run_over_a_manifest_that_cannot_be_read_ends_with_2_before_anything_is_written(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        manifest = json.loads((fixtures / "manifest.json").read_text(encoding="utf-8"))
        del manifest["sections"]["allen_102"]["slice"]["ap"]
        (fixtures / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        code = script.main(_arguments(fixtures, tmp_path / "out"))
        only_the_other_set = script.main(
            _arguments(fixtures, _write_run(tmp_path / "scored"), "--score-only", "--sets", "R309")
        )

        said = capsys.readouterr().err
        assert code == 2
        assert (
            f"{fixtures / 'manifest.json'} cannot be used:\n"
            "  section allen_102: slice.ap is missing, where a number is expected\n"
        ) in said
        assert not (tmp_path / "out").exists()
        assert only_the_other_set == 0

    def test_manifest_without_its_floors_ends_with_2(
        self, script: Any, fixtures: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        manifest = json.loads((fixtures / "manifest.json").read_text(encoding="utf-8"))
        manifest["floors"] = [0.77]
        (fixtures / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        code = script.main(_arguments(fixtures, tmp_path / "out"))

        assert code == 2
        assert "floors is [0.77], where a mapping is expected" in capsys.readouterr().err
        assert not (tmp_path / "out").exists()

    def test_atlas_that_cannot_be_opened_ends_with_2_and_is_named_as_the_atlas(
        self,
        script: Any,
        fixtures: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        def unreachable(config: Any) -> None:
            raise ConnectionError("no route to the atlas server")

        monkeypatch.setattr(script, "create_atlas_provider", unreachable)

        code = script.main(_arguments(fixtures, tmp_path / "out"))

        said = capsys.readouterr().err
        assert code == 2
        assert said == (
            f"The atlas {BelljarConfig().atlas.atlas_name} could not be opened: "
            "ConnectionError: no route to the atlas server\n"
        )
        assert "fixtures" not in said.split(":")[0]
        assert not (tmp_path / "out").exists()

    def test_fixture_file_that_is_gone_is_reported_as_the_fixtures(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        (fixtures / "allen" / "102.npz").unlink()

        code = script.main(_arguments(fixtures, tmp_path / "out"))

        assert code == 2
        assert "The fixtures could not be read: " in capsys.readouterr().err
        assert not (tmp_path / "out" / "settings.json").exists()


def _record_of_the_synthetic_run(
    script: Any, fixtures: Path, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The record of a run over the fixture folder with the atlas of ``no_alignment``."""
    return json.loads(json.dumps(_record(script, fixtures, overrides=overrides)))


class TestScoreOnly:
    def test_whole_directory_is_scored_without_aligning_or_recording_anything(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        output = _write_run(tmp_path / "out")

        code = script.main(_arguments(fixtures, output, "--score-only"))

        captured = capsys.readouterr()
        assert code == 0, captured.out
        assert "scored without aligning; the record of the run: none." in captured.err
        assert not (output / "settings.json").exists()
        floors = json.loads((output / "floors.json").read_text(encoding="utf-8"))
        assert floors["score_only"] is True and floors["record"] is None
        assert floors["whole_manifest"] is True and floors["failed"] == {}
        assert floors["sections_scored"] == 5
        by_name = {floor["name"]: floor for floor in floors["floors"]}
        assert [floor["outcome"] for floor in by_name.values()] == ["pass"] * len(FLOORS)
        # Labels two rows off the hand-drawn ones, with the cut and without it.
        assert by_name["allen_mean_dice_min"]["measured"] > 0.9
        assert by_name["untouched_plates_cut_on_vs_off_dice_within"]["measured"] == 0
        assert by_name["r309_damaged_cut_outline_min"]["measured"] == pytest.approx(1.0)
        lines = (output / "sections.csv").read_text(encoding="utf-8").splitlines()
        assert lines[0].split(",") == list(script.SECTION_COLUMNS)
        assert [line.split(",")[0] for line in lines[1:]] == list(SECTIONS)
        assert (output / "floors.md").is_file()
        assert (output / "scores" / "brains" / "summary.json").is_file()

    def test_directory_an_earlier_version_aligned_into_scores_as_one_of_this_version(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        now = _write_run(tmp_path / "now")
        then = _write_run(tmp_path / "then")
        label_files = sorted((then / "aligned").rglob("Annotation_*.tif"))
        for path in label_files:
            np.save(path.with_suffix(".npy"), read_labels(path))
            path.unlink()

        codes = [script.main(_arguments(fixtures, run, "--score-only")) for run in (now, then)]

        assert codes == [0, 0], capsys.readouterr().out
        assert len(label_files) > 5
        assert (then / "sections.csv").read_bytes() == (now / "sections.csv").read_bytes()
        measured = [
            [
                (floor["name"], floor["measured"], floor["outcome"])
                for floor in json.loads((run / "floors.json").read_text(encoding="utf-8"))["floors"]
            ]
            for run in (now, then)
        ]
        assert measured[0] == measured[1]

    def test_torn_plate_is_scored_with_the_cut_and_without_it_and_by_the_labels_on_its_channel(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        output = _write_run(tmp_path / "out")

        code = script.main(_arguments(fixtures, output, "--score-only", "--sets", "torn"))

        captured = capsys.readouterr()
        assert code == 0, captured.out
        assert "1 of 5 sections: 0 Allen plates, 1 torn plate and 0 sections of brains" in (
            captured.err
        )
        with (output / "sections.csv").open(encoding="utf-8", newline="") as file:
            (row,) = csv.DictReader(file)
        assert (row["key"], row["set"], row["candidate"]) == ("torn_101", "torn", "cut")
        assert float(row["mean_dice"]) == float(row["mean_dice_no_cut"]) > 0.9
        assert float(row["labels_on_channel_share"]) == pytest.approx(2 / 22)
        assert row["previous_dice"] == ""
        for group in ("torn", "torn_no_cut"):
            summary = json.loads((output / "scores" / group / "summary.json").read_text())
            assert summary["sections"]["scored"] == 1
        floors = json.loads((output / "floors.json").read_text(encoding="utf-8"))
        by_name = {floor["name"]: floor for floor in floors["floors"]}
        assert by_name["torn_mean_dice_cut_below_no_cut_max"]["measured"] == 0
        assert by_name["torn_plates_without_cut_max"]["measured"] == 0
        assert by_name["torn_labels_on_channel_share_max"]["measured"] == pytest.approx(2 / 22)
        assert by_name["torn_labels_on_channel_share_max"]["counted"].endswith(", on torn_101")
        outcomes = {name: floor["outcome"] for name, floor in by_name.items()}
        assert [outcomes.pop(name) for name in TORN_FLOORS] == ["pass"] * 3
        assert set(outcomes.values()) == {"not measured"}

    def test_floors_of_the_torn_plates_the_manifest_does_not_state_are_printed_with_their_values(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        manifest = json.loads((fixtures / "manifest.json").read_text(encoding="utf-8"))
        for name in TORN_FLOORS:
            del manifest["floors"][name]
        (fixtures / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        output = _write_run(tmp_path / "out")

        code = script.main(_arguments(fixtures, output, "--score-only", "--sets", "torn"))

        printed = capsys.readouterr().out
        assert code == 0, printed
        table = {line.split()[0]: line.split()[1:5] for line in printed.splitlines() if line}
        assert table["torn_mean_dice_cut_below_no_cut_max"] == ["0.0000", "not", "stated", "not"]
        assert table["torn_plates_without_cut_max"] == ["0.0000", "not", "stated", "not"]
        assert table["torn_labels_on_channel_share_max"] == ["0.0909", "not", "stated", "not"]
        page = (output / "floors.md").read_text(encoding="utf-8")
        assert "| torn_labels_on_channel_share_max | 0.0909 | not stated | not judged |" in page
        assert script.main(_arguments(fixtures, output, "--score-only")) == 1

    def test_torn_plate_without_its_channel_ends_the_run_and_names_the_file(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        file = fixtures / "torn" / "101.npz"
        np.savez(file, tissue=syn.cortex_tissue(), hand_labels=syn.cortex_labels())
        output = _write_run(tmp_path / "out")

        code = script.main(_arguments(fixtures, output, "--score-only", "--sets", "torn"))

        assert code == 2
        assert (
            f"The pass over torn could not run: {file} holds no channel for the torn plate torn_101"
        ) in capsys.readouterr().err

    @pytest.mark.parametrize("mode", ["--score-only", "--resume"])
    def test_pickle_in_the_directory_is_named_and_never_loaded(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        output = _write_run(tmp_path / "out")
        if mode == "--resume":
            record = json.dumps(_record_of_the_synthetic_run(script, fixtures))
            (output / "settings.json").write_text(record, encoding="utf-8")
        beside = output / "aligned" / "allen" / "Annotation_allen_101.pkl"
        alone = output / "aligned" / "brains" / "Annotation_R309_R309_s009.pkl"
        for path in (beside, alone):
            with open(path, "wb") as file:
                pickle.dump(_RaisesWhenLoaded(), file)
        with pytest.raises(RuntimeError, match="this pickle was loaded"):
            pickle.loads(beside.read_bytes())
        LOADS.clear()

        code = script.main(_arguments(fixtures, output, mode))

        printed = capsys.readouterr().out
        assert code == 0, printed
        assert LOADS == []
        assert f"not read, a pickle: {beside}" in printed.splitlines()
        assert f"not read, a pickle: {alone}" in printed.splitlines()
        floors = json.loads((output / "floors.json").read_text(encoding="utf-8"))
        assert floors["unread_pickles"] == [str(beside), str(alone)]
        assert floors["failed"] == {} and floors["sections_scored"] == 5

    def test_sections_left_by_another_selection_are_listed_and_kept_out_of_the_scores(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        output = _write_run(tmp_path / "out")
        # Labels far off the hand-drawn ones, which would pull the means of the pass down.
        _write_aligned(output, "allen", "allen_old", shift=60)
        _write_aligned(output, "allen_no_cut", "allen_old", shift=60)
        _write_aligned(output, "brains", "R309_R309_s777", shift=60)

        code = script.main(_arguments(fixtures, output, "--score-only"))

        printed = capsys.readouterr().out
        assert code == 0, printed
        assert printed.count("present and not scored") == 1
        assert (
            "present and not scored, for not being selected: allen_old (allen); "
            "R309_R309_s777 (brains); allen_old (allen_no_cut)"
        ) in printed.splitlines()
        for group, selected in (("allen", PLATES), ("brains", BRAIN_SECTIONS)):
            lines = (output / "scores" / group / "sections.csv").read_text().splitlines()
            assert [line.split(",")[0] for line in lines[1:]] == list(selected)
            summary = json.loads((output / "scores" / group / "summary.json").read_text())
            assert summary["sections"]["scored"] == 2 and summary["sections"]["skipped"] == {}
        floors = json.loads((output / "floors.json").read_text(encoding="utf-8"))
        assert floors["present_and_not_scored"] == {
            "allen": ["allen_old"],
            "brains": ["R309_R309_s777"],
            "allen_no_cut": ["allen_old"],
        }
        assert floors["sections_scored"] == 5

    def test_recorded_settings_are_printed_and_compared_with_nothing(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        output = _write_run(tmp_path / "out")
        recorded = '{"exact": true, "belljar_version": "1.0.0"}'
        (output / "settings.json").write_text(recorded, encoding="utf-8")

        code = script.main(_arguments(fixtures, output, "--score-only"))

        assert code == 0
        said = capsys.readouterr().err
        assert f"the record of the run: {recorded}. The settings of the run are not recorded." in (
            said
        )
        assert (output / "settings.json").read_text(encoding="utf-8") == recorded
        floors = json.loads((output / "floors.json").read_text(encoding="utf-8"))
        assert floors["record"] == {"exact": True, "belljar_version": "1.0.0"}

    def test_settings_cut_short_are_said_to_be_unreadable_and_the_run_is_still_scored(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        output = _write_run(tmp_path / "out")
        (output / "settings.json").write_text('{"exact": tr', encoding="utf-8")

        code = script.main(_arguments(fixtures, output, "--score-only"))

        assert code == 0
        assert 'the record of the run: "not readable: ' in capsys.readouterr().err

    def test_sections_without_aligned_files_are_named_and_fail_the_run(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        output = _write_run(tmp_path / "out", leave_out=("allen_102", "R309_R309_s002"))

        code = script.main(_arguments(fixtures, output, "--score-only"))

        printed = capsys.readouterr().out
        assert code == 1
        assert "missing allen_102: it has no aligned files" in printed
        assert "missing R309_R309_s002: it has no aligned files" in printed
        assert "missing allen_102 (without the cut): it has no aligned files" in printed
        floors = json.loads((output / "floors.json").read_text(encoding="utf-8"))
        assert sorted(floors["failed"]) == [
            "R309_R309_s002",
            "allen_102",
            "allen_102 (without the cut)",
        ]
        by_name = {floor["name"]: floor for floor in floors["floors"]}
        assert by_name["allen_mean_dice_min"]["outcome"] == "FAIL"
        assert by_name["allen_mean_dice_min"]["counted"].endswith(
            "; fails for having no value for allen_102"
        )
        assert by_name["r309_mean_outline_min"]["counted"].endswith(
            "; fails for having no value for R309_R309_s002"
        )
        lines = (output / "sections.csv").read_text(encoding="utf-8").splitlines()
        assert [line.split(",")[0] for line in lines[1:]] == list(SECTIONS)
        assert lines[2].startswith("allen_102,allen,102,A,,,,,,,,,,,0.5,,,,")

    def test_whole_pass_that_is_not_there_is_reported_section_by_section(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        output = tmp_path / "out"
        for key in PLATES:
            _write_aligned(output, "allen", key, shift=2)

        code = script.main(_arguments(fixtures, output, "--score-only", "--sets", "allen"))

        printed = capsys.readouterr().out
        assert code == 1
        for key in PLATES:
            assert f"missing {key} (without the cut): it has no aligned files" in printed
        floors = json.loads((output / "floors.json").read_text(encoding="utf-8"))
        assert floors["whole_manifest"] is False
        by_name = {floor["name"]: floor["outcome"] for floor in floors["floors"]}
        # Over a part of the manifest, the floors of the other sets are shown and do not fail.
        assert by_name["allen_mean_dice_min"] == "pass"
        assert by_name["r309_mean_outline_min"] == "not measured"
        assert by_name["untouched_plates_cut_on_vs_off_dice_within"] == "not measured"

    def test_report_cut_short_is_reported_as_a_missing_section_without_a_traceback(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        output = _write_run(tmp_path / "out")
        report = output / "aligned" / "allen" / "Report_allen_101.json"
        report.write_text(report.read_text(encoding="utf-8")[:40], encoding="utf-8")

        code = script.main(_arguments(fixtures, output, "--score-only"))

        printed = capsys.readouterr().out
        assert code == 1
        assert f"missing allen_101: {report} could not be read: " in printed
        assert "missing allen_102" not in printed

    def test_whole_manifest_without_the_cut_pass_fails_the_floor_of_the_cut_as_the_help_says(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        output = _write_run(tmp_path / "out")

        code = script.main(_arguments(fixtures, output, "--score-only", "--no-cut-pass"))

        assert code == 1
        floors = json.loads((output / "floors.json").read_text(encoding="utf-8"))
        outcomes = {floor["name"]: floor["outcome"] for floor in floors["floors"]}
        for cut in ("untouched_plates_cut_on_vs_off_dice_within", TORN_FLOORS[0]):
            assert outcomes.pop(cut) == "FAIL"
        assert set(outcomes.values()) == {"pass"}
        assert floors["failed"] == {} and floors["cut_pass"] is False
        capsys.readouterr()
        with pytest.raises(SystemExit):
            script.main(["--help"])
        said = " ".join(capsys.readouterr().out.split())
        assert (
            "The floors that compare the plates with the cut and without it are then not "
            "measured, which fails a run over the whole manifest."
        ) in said
        assert "A run over the whole manifest with ``--no-cut-pass`` therefore fails" in (
            " ".join(script.__doc__.split())
        )

    def test_directory_that_is_not_there_ends_with_2(
        self,
        script: Any,
        fixtures: Path,
        no_alignment: None,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        code = script.main(_arguments(fixtures, tmp_path / "nowhere", "--score-only"))

        assert code == 2
        assert "--score-only scores an output directory that is there" in capsys.readouterr().err
        assert not (tmp_path / "nowhere").exists()


def test_progress_of_the_align_step_is_said_once_per_message_and_numbered_by_section(
    script: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    progress = script._SaidProgress()

    progress.raise_if_cancelled()
    progress.report(0, 1, "Decoding annotation.nrrd into the cache")
    progress.report(1, 1, "Decoding annotation.nrrd into the cache")
    progress.report(0, 2, "Registering allen_281", section="allen_281")
    progress.report(1, 2, "Registering allen_382", section="allen_382")
    progress.report(2, 2, "Done")

    assert capsys.readouterr().err.splitlines() == [
        "Decoding annotation.nrrd into the cache",
        "[1/2] Registering allen_281",
        "[2/2] Registering allen_382",
        "Done",
    ]
