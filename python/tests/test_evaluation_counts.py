"""Counts of the count step against hand counts, from files of both forms."""

from __future__ import annotations

import csv
import json
import pickle
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from belljar.config import BelljarConfig
from belljar.evaluation.counts import (
    COMPARISON_COLUMNS,
    CountComparison,
    CountTableError,
    compare_counts,
    format_count_comparison,
    read_region_counts,
    write_count_comparison,
)
from belljar.io.count_tables import COLLATED_COLUMNS, COUNT_TABLE_COLUMNS
from belljar.pipeline.collate import CollateStep
from belljar.pipeline.count import CountStep
from belljar.pipeline.params import CollateParams, CountParams
from belljar.pipeline.progress import NoProgress
from belljar.types import DetectionResult
from tests.atlas_source import ArrayAtlas

if TYPE_CHECKING:
    from pathlib import Path

TOP, MIDDLE, BOTTOM = 5, 6, 7
STRUCTURES: dict[int, dict[str, Any]] = {
    TOP: {"name": "Top region", "acronym": "TOP", "id_path": "997/5"},
    MIDDLE: {"name": "Middle region", "acronym": "MID", "id_path": "997/6"},
    BOTTOM: {"name": "Bottom region", "acronym": "BOT", "id_path": "997/7"},
}
SIZE = 60


def _atlas() -> ArrayAtlas:
    volume = np.zeros((2, SIZE, SIZE), dtype=np.uint32)
    return ArrayAtlas(volume.astype(np.uint8), volume, STRUCTURES)


def _box(x: float, y: float) -> list[float]:
    return [x - 2, y - 2, x + 2, y + 2]


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def structure_map() -> dict[int, dict[str, Any]]:
    return _atlas().structure_map


EARLIER_LAYOUT = (
    "s1\nRegion Acronym,Region Name,Area (px),Channel #0,Channel #1\n"
    "MID,Middle region,2400,1,0\nTOP,Top region,1200,2,1\n\n"
    "s2\nRegion Acronym,Region Name,Area (px),Channel #0,Channel #1\n"
    "MID,Middle region,2400,0,2\nTOP,Top region,1200,1,1\n\n"
    "Totals\nRegion Acronym,Region Name,Count\nMID,Middle region,3\nTOP,Top region,5\n\n"
    "Colocalization Matrix (by Section)\n"
    "s1,Channel #0,Channel #1\nChannel #0,100.0,0.0\nChannel #1,0.0,100.0\n"
    "s2,Channel #0,Channel #1\nChannel #0,100.0,0.0\nChannel #1,0.0,100.0\n"
)
"""The counts of the ``count_results`` fixture in the layout of earlier versions."""


@pytest.fixture(scope="module", params=["table", "layout of earlier versions"])
def count_results(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``count_results.csv`` of two sections of two channels, in each of its two layouts.

    The top third of each section is ``TOP`` and the rest ``MID``; no pixel
    is ``BOT``. Over both sections and channels there are 5 cells in ``TOP``
    and 3 in ``MID``.
    """
    root = tmp_path_factory.mktemp("counts")
    if request.param != "table":
        return _write(root / "count_results.csv", EARLIER_LAYOUT)
    annotations, detections = root / "aligned", root / "detections"
    annotations.mkdir()
    detections.mkdir()
    labels = np.zeros((SIZE, SIZE), dtype=np.uint32)
    labels[:20], labels[20:] = TOP, MIDDLE
    cells = {
        "s1": ([_box(10, 5), _box(30, 10), _box(20, 30)], [_box(50, 15)]),
        "s2": ([_box(10, 5)], [_box(40, 8), _box(10, 25), _box(30, 35)]),
    }
    for name, channels in cells.items():
        np.save(annotations / f"Annotation_{name}.npy", labels)
        results = [
            DetectionResult(
                boxes=boxes,
                scores=[0.9] * len(boxes),
                image_width=SIZE,
                image_height=SIZE,
                channel_index=index,
            )
            for index, boxes in enumerate(channels)
        ]
        with open(detections / f"Predictions_{name}.pkl", "wb") as file:
            pickle.dump(results, file)
    result = CountStep(BelljarConfig(), atlas_provider=_atlas()).run(
        NoProgress(),
        CountParams(
            predictions_dir=detections,
            annotations_dir=annotations,
            output_dir=root / "out",
            pixel_size_um=0.65,
        ),
    )
    assert result.success, result.errors
    assert result.metrics["total_detections_assigned"] == 8
    return root / "out" / "count_results.csv"


WITHOUT_HEMISPHERE = ",".join(
    column for column in COUNT_TABLE_COLUMNS if column != "hemisphere"
)
"""The header of a table of the count step written before it told the hemispheres apart."""

class TestReadRegionCounts:
    def test_counts_of_the_count_step_are_read_from_its_own_file(
        self, count_results: Path, structure_map: dict[int, dict[str, Any]]
    ) -> None:
        first_line = count_results.read_text().splitlines()[0]
        assert first_line in ("s1", ",".join(COUNT_TABLE_COLUMNS))

        assert read_region_counts(count_results, structure_map) == {"MID": 3, "TOP": 5}

    def test_output_of_the_collate_step_is_read(
        self, count_results: Path, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        result = CollateStep(BelljarConfig(), atlas_provider=_atlas()).run(
            NoProgress(), CollateParams(input_csv=count_results, output_dir=tmp_path)
        )
        assert result.success, result.errors
        collated = tmp_path / "collated_results.csv"
        assert collated.read_text().splitlines()[0] == ",".join(COLLATED_COLUMNS)

        assert read_region_counts(collated, structure_map) == {"MID": 3, "TOP": 5}

    def test_rows_of_a_region_are_added_up_and_the_cells_outside_the_tissue_left_out(
        self, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        table = _write(
            tmp_path / "count_results.csv",
            WITHOUT_HEMISPHERE + "\n"
            "s1,997,root,root,,0,false,0,4,3600,1521,2629.8\n"
            "s1,997,root,root,,0,false,1,1,3600,1521,657.5\n"
            "s1,5,TOP,Top region,root,1,true,0,4,1200,507,7889.5\n"
            "s1,5,TOP,Top region,root,1,true,1,1,1200,507,1972.4\n"
            "s1,7,BOT,Bottom region,root,1,true,0,0,2400,1014,0\n"
            "s1,7,BOT,Bottom region,root,1,true,1,0,2400,1014,0\n"
            "s1,0,outside,Outside tissue,,,,0,9,0,0,\n"
            "s2,997.0,root,root,,0,false,0,2,3600,1521,1314.9\n"
            "s2,5.0,TOP,Top region,root,1,true,0,2,3600,1521,1314.9\n"
            "s2,0.0,outside,Outside tissue,,,,0,3,0,0,\n",
        )

        assert read_region_counts(table, structure_map) == {"root": 7, "TOP": 7, "BOT": 0}

    def test_region_of_a_table_of_the_step_without_a_count_is_refused_with_its_line(
        self, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        table = _write(
            tmp_path / "count_results.csv",
            WITHOUT_HEMISPHERE + "\ns1,5,TOP,Top region,,1,true,0,,1200,507,\n",
        )

        with pytest.raises(CountTableError, match=r"count_results\.csv, line 2: the count ''"):
            read_region_counts(table, structure_map)

    @pytest.mark.parametrize("rollup", ["full", "one_level"])
    def test_collated_table_of_one_rollup_is_read(
        self, rollup: str, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        collated = _write(
            tmp_path / "collated_results.csv",
            ",".join(COLLATED_COLUMNS) + "\n"
            f"5,TOP,Top region,,1,true,0,2,4,2400,1014,3944.8,{rollup}\n"
            f"5,TOP,Top region,,1,true,1,2,1,2400,1014,986.2,{rollup}\n"
            f"0,outside,Outside tissue,,,,0,2,9,0,0,,{rollup}\n",
        )

        assert read_region_counts(collated, structure_map) == {"TOP": 5}

    def test_collated_table_of_two_rollups_is_refused_and_both_are_named(
        self, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        collated = _write(
            tmp_path / "collated_results.csv",
            ",".join(COLLATED_COLUMNS) + "\n"
            "5,TOP,Top region,,1,true,0,2,4,2400,1014,3944.8,full\n"
            "5,TOP,Top region,,1,true,0,1,3,1200,,,one_level\n",
        )

        with pytest.raises(CountTableError) as refused:
            read_region_counts(collated, structure_map)

        assert str(refused.value).startswith(
            "collated_results.csv mixes counts rolled up in two ways, full and one_level"
        )

    def test_collated_table_of_earlier_versions_is_read_as_a_table_of_one_row_per_region(
        self, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        collated = _write(
            tmp_path / "collated_results.csv",
            "Region Acronym,Region Name,Total Count\nMID,Middle region,3\nTOP,Top region,5\n",
        )

        assert read_region_counts(collated, structure_map) == {"MID": 3, "TOP": 5}

    def test_table_names_its_regions_by_acronym_in_any_case_and_any_column(
        self, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        table = _write(
            tmp_path / "hand.csv",
            "counted by,COUNT, region acronym ,notes\n\nAB,4,TOP,clear\nAB, 2.5 ,New,\n",
        )

        assert read_region_counts(table, structure_map) == {"TOP": 4, "New": 2.5}

    def test_table_names_its_regions_by_id(
        self, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        table = _write(tmp_path / "hand.csv", f"Region ID,Count\n{TOP},4\n{BOTTOM},0\n")

        assert read_region_counts(table, structure_map) == {"TOP": 4, "BOT": 0}

    def test_acronym_is_read_when_a_table_has_both_region_columns(
        self, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        table = _write(tmp_path / "hand.csv", "Region ID,Region Acronym,Count\n999,TOP,4\n")

        assert read_region_counts(table, structure_map) == {"TOP": 4}

    def test_file_saved_with_a_byte_order_mark_is_read(
        self, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        table = tmp_path / "hand.csv"
        table.write_text("Region Acronym,Count\nTOP,4\n", encoding="utf-8-sig")

        assert read_region_counts(table, structure_map) == {"TOP": 4}

    @pytest.mark.parametrize(
        ("header", "missing"),
        [
            ("Acronym,Count", "no column named Region Acronym or Region ID"),
            ("Region Acronym,Cells", "no column named Count or Total Count"),
            (
                "Name,Cells",
                "no column named Region Acronym or Region ID and no column named Count or "
                "Total Count",
            ),
        ],
    )
    def test_table_without_a_column_is_refused_with_what_is_missing(
        self, header: str, missing: str, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        table = _write(tmp_path / "hand.csv", f"{header}\nTOP,4\n")

        with pytest.raises(CountTableError) as refused:
            read_region_counts(table, structure_map)

        assert str(refused.value) == (
            f"hand.csv has {missing}; its columns are {header.replace(',', ', ')}"
        )

    @pytest.mark.parametrize("count", ["many", "", "-1", "nan", "inf"])
    def test_count_that_is_no_number_of_zero_or_more_is_refused_with_its_line(
        self, count: str, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        table = _write(tmp_path / "hand.csv", f"Region Acronym,Count\nTOP,4\nMID,{count}\n")

        with pytest.raises(CountTableError, match=r"hand\.csv, line 3: the count '.*' is not"):
            read_region_counts(table, structure_map)

    def test_region_in_two_rows_is_refused(
        self, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        table = _write(tmp_path / "hand.csv", "Region Acronym,Count\nTOP,4\nMID,1\nTOP,2\n")

        with pytest.raises(CountTableError, match="line 4: the region TOP has a row already"):
            read_region_counts(table, structure_map)

    def test_id_written_with_a_decimal_point_is_read_as_the_whole_number(
        self, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        table = _write(tmp_path / "hand.csv", f"Region ID,Count\n{TOP}.0,4\n{BOTTOM}.00,1\n")

        assert read_region_counts(table, structure_map) == {"TOP": 4, "BOT": 1}

    @pytest.mark.parametrize("stated", ["4242", "TOP", "5.5", "inf", "nan", "4242.0"])
    def test_id_the_atlas_does_not_have_is_refused(
        self, stated: str, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        table = _write(tmp_path / "hand.csv", f"Region ID,Count\n{stated},4\n")

        with pytest.raises(CountTableError) as refused:
            read_region_counts(table, structure_map)

        assert str(refused.value) == (
            f"hand.csv, line 2: the atlas has no structure with the id '{stated}'"
        )

    def test_row_without_a_region_is_refused(
        self, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        table = _write(tmp_path / "hand.csv", "Region Acronym,Count\n,4\n")

        with pytest.raises(CountTableError, match="line 2: the row names no region"):
            read_region_counts(table, structure_map)

    def test_file_without_a_row_is_refused(
        self, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        with pytest.raises(CountTableError, match="empty.csv holds no table of counts"):
            read_region_counts(_write(tmp_path / "empty.csv", "\n\n"), structure_map)

    def test_file_that_is_not_there_raises_the_error_of_the_system(
        self, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        with pytest.raises(FileNotFoundError):
            read_region_counts(tmp_path / "nowhere.csv", structure_map)


class TestCompareCounts:
    @pytest.fixture
    def hand_counts(self, tmp_path: Path) -> Path:
        return _write(
            tmp_path / "hand.csv",
            "Region Acronym,Region Name,Count\nTOP,Top region,4\nMID,Middle region,3\n"
            "BOT,Bottom region,2\n",
        )

    def test_regions_of_both_files_have_both_counts_and_the_errors(
        self, count_results: Path, hand_counts: Path, structure_map: dict[int, dict[str, Any]]
    ) -> None:
        comparison = compare_counts(count_results, hand_counts, structure_map)

        middle, top, bottom = comparison.regions
        assert (middle.acronym, middle.name) == ("MID", "Middle region")
        assert (middle.counted, middle.hand_counted) == (3, 3)
        assert middle.absolute_error == 0 and middle.relative_error == 0
        assert (top.counted, top.hand_counted) == (5, 4)
        assert top.absolute_error == 1 and top.relative_error == pytest.approx(0.25)
        assert top.present_in == "both"
        assert (bottom.acronym, bottom.counted, bottom.hand_counted) == ("BOT", None, 2)
        assert bottom.absolute_error is None and bottom.relative_error is None

    def test_total_adds_up_the_regions_of_both_files(
        self, count_results: Path, hand_counts: Path, structure_map: dict[int, dict[str, Any]]
    ) -> None:
        total = compare_counts(count_results, hand_counts, structure_map).total

        assert (total.acronym, total.counted, total.hand_counted) == ("Total", 8, 7)
        assert total.absolute_error == 1 and total.relative_error == pytest.approx(1 / 7)

    def test_regions_of_one_file_alone_are_named_and_no_count_is_made_up_for_them(
        self, count_results: Path, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        hand_counts = _write(tmp_path / "hand.csv", "Region Acronym,Count\nTOP,4\nBOT,2\nXYZ,1\n")

        comparison = compare_counts(count_results, hand_counts, structure_map)

        assert [region.acronym for region in comparison.regions] == ["TOP", "BOT", "MID", "XYZ"]
        assert comparison.only_counted == ("MID",)
        assert comparison.only_hand_counted == ("BOT", "XYZ")
        by_acronym = {region.acronym: region for region in comparison.regions}
        assert by_acronym["MID"].present_in == "counts" and by_acronym["MID"].hand_counted is None
        assert by_acronym["XYZ"].present_in == "hand counts" and by_acronym["XYZ"].name is None
        assert (comparison.total.counted, comparison.total.hand_counted) == (5, 4)

    def test_hand_count_of_zero_has_no_relative_error(
        self, count_results: Path, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        hand_counts = _write(tmp_path / "hand.csv", "Region Acronym,Count\nTOP,0\n")

        comparison = compare_counts(count_results, hand_counts, structure_map)

        (top, _) = comparison.regions
        assert top.absolute_error == 5 and top.relative_error is None
        assert comparison.total.relative_error is None

    def test_hand_counts_by_id_are_matched_to_the_acronyms_of_the_count_step(
        self, count_results: Path, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        hand_counts = _write(tmp_path / "hand.csv", f"Region ID,Count\n{TOP},5\n{MIDDLE},1\n")

        comparison = compare_counts(count_results, hand_counts, structure_map)

        assert [(region.acronym, region.absolute_error) for region in comparison.regions] == [
            ("MID", 2),
            ("TOP", 0),
        ]

    def test_acronyms_that_differ_in_their_case_are_matched_and_said_to_be(
        self, count_results: Path, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        hand_counts = _write(tmp_path / "hand.csv", "Region Acronym,Count\ntop,4\nMID,3\nBot,1\n")

        comparison = compare_counts(count_results, hand_counts, structure_map)

        middle, top, bottom = comparison.regions
        assert (middle.acronym, middle.hand_acronym, middle.present_in) == ("MID", None, "both")
        assert (top.acronym, top.hand_acronym, top.present_in) == ("TOP", "top", "both")
        assert (top.name, top.counted, top.hand_counted) == ("Top region", 5, 4)
        assert (bottom.acronym, bottom.present_in) == ("Bot", "hand counts")
        assert comparison.matched_whatever_their_case == (top,)
        assert (comparison.total.counted, comparison.total.hand_counted) == (8, 7)
        assert comparison.to_dict()["regions"][1]["hand_acronym"] == "top"
        assert "matched whatever their case: TOP (top by hand)" in (
            format_count_comparison(comparison).splitlines()
        )
        write_count_comparison(comparison, tmp_path / "out.csv")
        with open(tmp_path / "out.csv", newline="", encoding="utf-8") as file:
            rows = list(csv.reader(file))
        assert [row[-1] for row in rows] == ["Hand Acronym", "", "top", "", ""]

    def test_acronym_written_as_the_count_step_writes_it_is_matched_before_another_case(
        self, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        counts = _write(tmp_path / "counts.csv", "Region Acronym,Count\nTOP,5\nMid,3\n")
        hand_counts = _write(
            tmp_path / "hand.csv", "Region Acronym,Count\ntop,1\nTOP,4\nMID,2\nmid,2\n"
        )

        comparison = compare_counts(counts, hand_counts, structure_map)

        by_acronym = {region.acronym: region for region in comparison.regions}
        assert (by_acronym["TOP"].hand_counted, by_acronym["TOP"].hand_acronym) == (4, None)
        assert by_acronym["top"].present_in == "hand counts"
        # Two spellings in the hand counts could be meant by the one of the count step: neither
        # is taken.
        assert by_acronym["Mid"].present_in == "counts"
        assert by_acronym["MID"].present_in == by_acronym["mid"].present_in == "hand counts"
        assert comparison.matched_whatever_their_case == ()
        assert "matched whatever their case" not in format_count_comparison(comparison)

    def test_structures_are_not_asked_for_when_both_files_name_their_regions_by_acronym(
        self, count_results: Path, tmp_path: Path
    ) -> None:
        def refuse() -> dict[int, dict[str, Any]]:
            raise AssertionError("the structures of the atlas are not needed for acronyms")

        hand_counts = _write(
            tmp_path / "hand.csv",
            "Region Acronym,Region Name,Count\nTOP,The top,4\nBOT,The bottom,2\nXYZ,,1\n",
        )

        comparison = compare_counts(count_results, hand_counts, refuse)

        # The names are those the files give: the count step's own where it has one.
        assert [(region.acronym, region.name) for region in comparison.regions] == [
            ("TOP", "Top region"),
            ("BOT", "The bottom"),
            ("MID", "Middle region"),
            ("XYZ", None),
        ]
        assert read_region_counts(hand_counts, refuse) == {"TOP": 4, "BOT": 2, "XYZ": 1}

    def test_structures_are_asked_for_once_when_a_file_names_its_regions_by_id(
        self, count_results: Path, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        asked: list[int] = []

        def load() -> dict[int, dict[str, Any]]:
            asked.append(1)
            return structure_map

        hand_counts = _write(tmp_path / "hand.csv", f"Region ID,Count\n{TOP},4\n{BOTTOM},2\n")

        comparison = compare_counts(count_results, hand_counts, load)

        assert asked == [1]
        assert [(region.acronym, region.name) for region in comparison.regions] == [
            ("TOP", "Top region"),
            ("BOT", "Bottom region"),
            ("MID", "Middle region"),
        ]

    def test_refused_file_is_named(
        self, count_results: Path, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> None:
        hand_counts = _write(tmp_path / "by_hand.csv", "Region,Count\nTOP,4\n")

        with pytest.raises(CountTableError, match=r"^by_hand\.csv has no column named Region A"):
            compare_counts(count_results, hand_counts, structure_map)

    def test_comparison_is_strict_json(
        self, count_results: Path, hand_counts: Path, structure_map: dict[int, dict[str, Any]]
    ) -> None:
        as_dict = compare_counts(count_results, hand_counts, structure_map).to_dict()

        assert json.loads(json.dumps(as_dict, allow_nan=False)) == as_dict
        assert list(as_dict) == ["regions", "total", "only_counted", "only_hand_counted"]
        assert as_dict["regions"][1] == {
            "acronym": "TOP",
            "name": "Top region",
            "counted": 5.0,
            "hand_counted": 4.0,
            "absolute_error": 1.0,
            "relative_error": 0.25,
            "present_in": "both",
            "hand_acronym": None,
        }
        assert as_dict["only_hand_counted"] == ["BOT"]


class TestTotalOfCountsThatIncludeTheRegionsBelow:
    COUNTS = (
        WITHOUT_HEMISPHERE + "\n"
        "s1,997,root,root,,0,false,0,100,4000,1690,59171.6\n"
        "s1,10,A,Area A,root,1,false,0,60,2400,1014,59171.6\n"
        "s1,11,A1,Area A layer 1,A,2,true,0,30,1200,507,59171.6\n"
        "s1,20,B,Area B,root,1,true,0,40,1600,676,59171.6\n"
        "s1,0,outside,Outside tissue,,,,0,7,100,42.25,165680\n"
    )

    def _compare(self, tmp_path: Path, hand_counts: str, counts: str = COUNTS) -> CountComparison:
        def refuse() -> dict[int, dict[str, Any]]:
            raise AssertionError("the regions above a region are read from the table")

        return compare_counts(
            _write(tmp_path / "count_results.csv", counts),
            _write(tmp_path / "hand.csv", hand_counts),
            refuse,
        )

    def test_regions_beside_each_other_are_all_in_the_total(self, tmp_path: Path) -> None:
        total = self._compare(tmp_path, "Region Acronym,Count\nA1,30\nB,40\n").total

        assert (total.counted, total.hand_counted) == (70, 70)

    def test_area_counted_by_hand_without_its_layers_is_in_the_total(self, tmp_path: Path) -> None:
        total = self._compare(tmp_path, "Region Acronym,Count\nA,60\nB,40\n").total

        assert (total.counted, total.hand_counted) == (100, 100)

    def test_regions_below_a_region_compared_are_left_out_of_the_total(
        self, tmp_path: Path
    ) -> None:
        comparison = self._compare(tmp_path, "Region Acronym,Count\nroot,95\nA1,28\nB,41\n")

        assert [region.acronym for region in comparison.regions if region.present_in == "both"] == [
            "A1",
            "B",
            "root",
        ]
        assert (comparison.total.counted, comparison.total.hand_counted) == (100, 95)

    def test_region_is_left_out_whatever_the_case_the_hand_counts_write_it_in(
        self, tmp_path: Path
    ) -> None:
        total = self._compare(tmp_path, "Region Acronym,Count\na,58\na1,28\nB,41\n").total

        assert (total.counted, total.hand_counted) == (100, 99)

    def test_hand_counts_typed_into_a_copy_of_the_table_place_their_regions_too(
        self, tmp_path: Path
    ) -> None:
        counts = "Region Acronym,Count\nroot,100\nA1,30\nB,40\n"

        comparison = compare_counts(
            _write(tmp_path / "counts.csv", counts),
            _write(tmp_path / "hand.csv", self.COUNTS.replace(",100,4000", ",95,4000")),
            {},
        )

        assert (comparison.total.counted, comparison.total.hand_counted) == (100, 95)

    def test_regions_that_hold_their_own_cells_alone_are_all_in_the_total(
        self, tmp_path: Path
    ) -> None:
        collated = (
            ",".join(COLLATED_COLUMNS) + "\n"
            "10,A,Area A,root,1,false,0,1,30,1200,,,one_level\n"
            "11,A1,Area A layer 1,A,2,true,0,1,30,1200,,,one_level\n"
        )

        total = self._compare(tmp_path, "Region Acronym,Count\nA,28\nA1,31\n", collated).total

        assert (total.counted, total.hand_counted) == (60, 59)


class TestOutput:
    @pytest.fixture
    def comparison(
        self, count_results: Path, structure_map: dict[int, dict[str, Any]], tmp_path: Path
    ) -> Any:
        hand_counts = _write(tmp_path / "hand.csv", "Region Acronym,Count\nTOP,4\nBOT,2.5\nMID,3\n")
        return compare_counts(count_results, hand_counts, structure_map)

    def test_csv_has_a_row_per_region_and_the_total_last(
        self, comparison: Any, tmp_path: Path
    ) -> None:
        write_count_comparison(comparison, tmp_path / "count_comparison.csv")

        with open(tmp_path / "count_comparison.csv", newline="", encoding="utf-8") as file:
            header, *rows = list(csv.reader(file))
        assert header == list(COMPARISON_COLUMNS)
        assert header == [
            "Region Acronym",
            "Region Name",
            "Count",
            "Hand Count",
            "Absolute Error",
            "Relative Error",
            "Present In",
            "Hand Acronym",
        ]
        assert rows == [
            ["MID", "Middle region", "3", "3", "0", "0.0", "both", ""],
            ["TOP", "Top region", "5", "4", "1", "0.25", "both", ""],
            ["BOT", "Bottom region", "", "2.5", "", "", "hand counts", ""],
            ["Total", "", "8", "7", "1", repr(1 / 7), "both", ""],
        ]

    def test_table_lists_the_regions_of_both_files_then_those_of_one(self, comparison: Any) -> None:
        lines = format_count_comparison(comparison).splitlines()

        assert lines[0].split("  ")[0] == "Region Acronym"
        assert [line.split()[0] for line in lines[1:4]] == ["MID", "TOP", "Total"]
        assert lines[2].split()[-4:] == ["5", "4", "1", "25.0%"]
        assert lines[3].split()[-4:] == ["8", "7", "1", "14.3%"]
        assert lines[4:] == ["", "2 regions in both files", "only in the hand counts: BOT (2.5)"]
