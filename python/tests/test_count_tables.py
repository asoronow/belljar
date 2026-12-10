"""Count files written as tables and read back, in both layouts."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import pytest

from belljar.io.count_tables import (
    COLLATED_COLUMNS,
    CollatedRow,
    ColocalizationRow,
    CountRow,
    CountTableError,
    density_per_mm2,
    read_count_table,
    write_collated_table,
    write_colocalization_table,
    write_count_table,
)
from tests import count_synthetic as synthetic

if TYPE_CHECKING:
    from pathlib import Path

REGION = CountRow(
    section="s1",
    region_id=11,
    acronym="A1",
    name="Area A, layer 1",
    parent_acronym="A",
    depth=2,
    is_leaf=True,
    channel=1,
    count=3,
    area_px=10000,
    area_um2=10000 * 0.65**2,
)
OUTSIDE = CountRow(
    section="s1",
    region_id=0,
    acronym="outside",
    name="Outside tissue",
    parent_acronym="",
    depth=None,
    is_leaf=None,
    channel=1,
    count=2,
    area_px=0,
    area_um2=0.0,
)


class TestWriting:
    def test_numbers_are_plain_and_what_does_not_apply_is_empty(self, tmp_path: Path) -> None:
        write_count_table(tmp_path / "counts.csv", [REGION, OUTSIDE])

        assert (tmp_path / "counts.csv").read_text(encoding="utf-8").splitlines() == [
            "section,region_id,acronym,name,parent_acronym,depth,is_leaf,hemisphere,channel,"
            "count,area_px,area_um2,density_per_mm2",
            's1,11,A1,"Area A, layer 1",A,2,true,,1,3,10000,4225,710.059171598',
            "s1,0,outside,Outside tissue,,,,,1,2,0,0,",
        ]

    def test_hemisphere_of_a_row_is_written_between_its_region_and_its_channel(
        self, tmp_path: Path
    ) -> None:
        write_count_table(tmp_path / "counts.csv", [dataclasses.replace(REGION, hemisphere="left")])

        assert (tmp_path / "counts.csv").read_text(encoding="utf-8").splitlines()[1] == (
            's1,11,A1,"Area A, layer 1",A,2,true,left,1,3,10000,4225,710.059171598'
        )

    def test_collated_table_has_the_region_columns_then_the_sums_and_the_rollup(
        self, tmp_path: Path
    ) -> None:
        row = CollatedRow(
            region_id=None,
            acronym="OLD",
            name="Gone from the atlas",
            parent_acronym="",
            depth=None,
            is_leaf=None,
            channel=0,
            sections=2,
            count=5,
            area_px=70,
            area_um2=None,
            rollup="one_level",
        )

        write_collated_table(tmp_path / "collated.csv", [row])

        assert list(COLLATED_COLUMNS) == [
            "region_id",
            "acronym",
            "name",
            "parent_acronym",
            "depth",
            "is_leaf",
            "channel",
            "sections",
            "count",
            "area_px",
            "area_um2",
            "density_per_mm2",
            "rollup",
        ]
        assert synthetic.read_table(tmp_path / "collated.csv") == [
            dict(
                zip(
                    COLLATED_COLUMNS,
                    ["", "OLD", "Gone from the atlas", "", "", "", "0", "2", "5", "70", "", ""]
                    + ["one_level"],
                    strict=True,
                )
            )
        ]

    def test_shares_are_of_the_cells_of_each_channel(self, tmp_path: Path) -> None:
        row = ColocalizationRow("s1", 0, 1, "centroid_in_box", None, 8, 4, 2)

        write_colocalization_table(tmp_path / "shared.csv", [row])

        assert (row.share_of_a, row.share_of_b) == (0.25, 0.5)
        assert (tmp_path / "shared.csv").read_text(encoding="utf-8").splitlines()[1] == (
            "s1,0,1,centroid_in_box,,8,4,2,0.25,0.5"
        )

    def test_density_needs_an_area_above_zero(self) -> None:
        assert density_per_mm2(3, 4225.0) == pytest.approx(710.0591716)
        assert density_per_mm2(3, 0.0) is None
        assert density_per_mm2(3, None) is None


class TestReading:
    def test_table_of_the_count_step_reads_back_as_it_was_written(self, tmp_path: Path) -> None:
        exact = CountRow(**{**REGION.__dict__, "area_um2": 4225.0})
        write_count_table(tmp_path / "counts.csv", [exact, OUTSIDE])

        table = read_count_table(tmp_path / "counts.csv")

        assert table.rollup == "full"
        assert table.rows == (exact, OUTSIDE)

    def test_whole_numbers_a_spreadsheet_rewrote_are_read(self, tmp_path: Path) -> None:
        write_count_table(tmp_path / "counts.csv", [REGION])
        path = tmp_path / "counts.csv"
        path.write_text(
            path.read_text(encoding="utf-8").replace(",11,", ",11.0,").replace(",true,", ",TRUE,"),
            encoding="utf-8-sig",
        )

        (row,) = read_count_table(path).rows

        assert (row.region_id, row.is_leaf, row.count) == (11, True, 3)

    def test_layout_of_earlier_versions_is_read_by_its_section_blocks(self, tmp_path: Path) -> None:
        path = tmp_path / "count_results.csv"
        path.write_text(synthetic.EARLIER_LAYOUT, encoding="utf-8")

        table = read_count_table(path)

        assert table.rollup == "one_level"
        assert [(row.section, row.acronym, row.channel, row.count) for row in table.rows] == [
            ("s1", "A", 0, 1),
            ("s1", "A", 1, 0),
            ("s1", "A1", 0, 3),
            ("s1", "A1", 1, 1),
            ("s1", "B", 0, 4),
            ("s1", "B", 1, 1),
            ("s2", "B", 0, 2),
            ("s2", "B", 1, 0),
            ("s2", "OLD", 0, 5),
            ("s2", "OLD", 1, 0),
        ]
        layer = table.rows[2]
        assert (layer.name, layer.area_px, layer.area_um2) == ("Area A, layer 1", 10000, None)
        assert (layer.region_id, layer.parent_acronym, layer.depth, layer.is_leaf) == (
            None,
            "",
            None,
            None,
        )

    @pytest.mark.parametrize(
        "text",
        ["", "Region Acronym,Region Name,Total Count\nA,Area A,3\n", "acronym,count\nA,3\n"],
    )
    def test_file_in_neither_layout_is_refused_by_name(self, tmp_path: Path, text: str) -> None:
        path = tmp_path / "other.csv"
        path.write_text(text, encoding="utf-8")

        with pytest.raises(CountTableError, match=r"^other\.csv is not a count file"):
            read_count_table(path)

    def test_count_that_is_no_whole_number_is_refused_with_its_line(self, tmp_path: Path) -> None:
        write_count_table(tmp_path / "counts.csv", [REGION, OUTSIDE])
        path = tmp_path / "counts.csv"
        path.write_text(path.read_text(encoding="utf-8").replace(",2,0,0,", ",2.5,0,0,"))

        with pytest.raises(CountTableError, match=r"counts\.csv, line 3: count '2\.5' is not a"):
            read_count_table(path)

    def test_count_of_an_earlier_layout_that_is_no_number_is_refused_with_its_line(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "count_results.csv"
        path.write_text(synthetic.EARLIER_LAYOUT.replace("5000,4,1", "5000,four,1"))

        with pytest.raises(
            CountTableError, match=r"count_results\.csv, line 5: Channel #0 'four' is not a number"
        ):
            read_count_table(path)

    def test_row_without_a_count_is_refused(self, tmp_path: Path) -> None:
        write_count_table(tmp_path / "counts.csv", [REGION])
        path = tmp_path / "counts.csv"
        path.write_text(path.read_text(encoding="utf-8").replace(",1,3,10000,", ",1,,10000,"))

        with pytest.raises(CountTableError, match="line 2: the row has no count"):
            read_count_table(path)

    def test_second_row_of_a_section_region_and_channel_is_refused_with_both_lines(
        self, tmp_path: Path
    ) -> None:
        other_channel = CountRow(**{**REGION.__dict__, "channel": 0})
        write_count_table(tmp_path / "counts.csv", [REGION, OUTSIDE, other_channel, REGION])

        with pytest.raises(CountTableError) as refused:
            read_count_table(tmp_path / "counts.csv")

        assert str(refused.value) == (
            "counts.csv, line 5: line 2 has the same section, region, hemisphere and channel"
        )

    def test_rows_of_the_hemispheres_of_a_region_are_added_up_into_the_region(
        self, tmp_path: Path
    ) -> None:
        left = dataclasses.replace(REGION, hemisphere="left", area_um2=4225.0)
        right = dataclasses.replace(left, hemisphere="right", count=4, area_px=500, area_um2=211.25)
        nowhere = dataclasses.replace(left, hemisphere="unknown", count=1, area_px=0, area_um2=0.0)
        other = dataclasses.replace(left, channel=0, count=9)
        outside = dataclasses.replace(OUTSIDE, hemisphere="unknown")
        write_count_table(tmp_path / "counts.csv", [left, other, right, nowhere, outside])

        table = read_count_table(tmp_path / "counts.csv")

        assert table.rows == (
            dataclasses.replace(REGION, count=8, area_px=10500, area_um2=4436.25),
            dataclasses.replace(REGION, channel=0, count=9, area_um2=4225.0),
            OUTSIDE,
        )

    def test_table_written_before_the_hemispheres_were_told_apart_is_read(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "counts.csv").write_text(
            "section,region_id,acronym,name,parent_acronym,depth,is_leaf,channel,count,area_px,"
            "area_um2,density_per_mm2\n"
            's1,11,A1,"Area A, layer 1",A,2,true,1,3,10000,4225,710.059171598\n',
            encoding="utf-8",
        )

        assert read_count_table(tmp_path / "counts.csv").rows == (
            dataclasses.replace(REGION, area_um2=4225.0),
        )

    def test_second_row_of_a_hemisphere_of_a_region_is_refused(self, tmp_path: Path) -> None:
        left = dataclasses.replace(REGION, hemisphere="left")
        right = dataclasses.replace(REGION, hemisphere="right")
        write_count_table(tmp_path / "counts.csv", [left, right, left])

        with pytest.raises(
            CountTableError,
            match="line 4: line 2 has the same section, region, hemisphere and channel",
        ):
            read_count_table(tmp_path / "counts.csv")

    def test_region_with_a_row_whole_and_a_row_of_a_hemisphere_is_refused(
        self, tmp_path: Path
    ) -> None:
        write_count_table(
            tmp_path / "counts.csv", [REGION, dataclasses.replace(REGION, hemisphere="left")]
        )

        with pytest.raises(CountTableError, match="line 3: .* a row without a hemisphere and"):
            read_count_table(tmp_path / "counts.csv")

    def test_hemisphere_the_table_does_not_have_is_refused(self, tmp_path: Path) -> None:
        write_count_table(tmp_path / "counts.csv", [dataclasses.replace(REGION, hemisphere="L")])

        with pytest.raises(CountTableError, match="line 2: hemisphere 'L' is none of left, right"):
            read_count_table(tmp_path / "counts.csv")

    def test_second_row_of_a_region_in_a_block_of_an_earlier_layout_is_refused(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "count_results.csv"
        path.write_text(synthetic.EARLIER_LAYOUT.replace("B,Area B,5000,4,1", "A,Area A,5000,4,1"))

        with pytest.raises(CountTableError, match="line 5: line 3 has the same section, region"):
            read_count_table(path)

    def test_row_with_neither_the_id_nor_the_acronym_of_a_region_is_refused(
        self, tmp_path: Path
    ) -> None:
        nameless = CountRow(**{**REGION.__dict__, "region_id": None, "acronym": ""})
        by_id = CountRow(**{**REGION.__dict__, "acronym": ""})
        by_acronym = CountRow(**{**REGION.__dict__, "region_id": None, "channel": 0})
        write_count_table(tmp_path / "named.csv", [by_id, by_acronym])
        write_count_table(tmp_path / "counts.csv", [by_id, nameless])

        assert len(read_count_table(tmp_path / "named.csv").rows) == 2
        with pytest.raises(CountTableError, match=r"counts\.csv, line 3: the row names no region"):
            read_count_table(tmp_path / "counts.csv")

    def test_count_below_zero_is_refused(self, tmp_path: Path) -> None:
        write_count_table(tmp_path / "counts.csv", [REGION])
        path = tmp_path / "counts.csv"
        path.write_text(path.read_text(encoding="utf-8").replace(",1,3,10000,", ",1,-3,10000,"))

        with pytest.raises(CountTableError, match="line 2: count -3 is below zero"):
            read_count_table(path)
