"""Count files added up over their sections, in the layout of the count step and the earlier one."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from belljar.config import BelljarConfig
from belljar.io.count_tables import COLLATED_COLUMNS, COUNT_TABLE_COLUMNS
from belljar.pipeline.collate import CollateStep, collate_counts
from belljar.pipeline.count import CountStep
from belljar.pipeline.params import CollateParams, CountParams
from belljar.pipeline.progress import NoProgress
from tests import count_synthetic as synthetic

if TYPE_CHECKING:
    from pathlib import Path

    from belljar.types import StepResult

SECOND_SECTION: tuple[dict[int, int], ...] = (
    {synthetic.LAYER_1: 1, synthetic.AREA_B: 2},
    {synthetic.LAYER_2: 2, 0: 4},
)


@pytest.fixture
def counted(tmp_path: Path) -> Path:
    """``count_results.csv`` of two sections of two channels, counted with layers."""
    root = tmp_path / "counted"
    root.mkdir()
    synthetic.write_section(root, "s1")
    synthetic.write_section(root, "s2", synthetic.detections(SECOND_SECTION))
    result = CountStep(BelljarConfig(), atlas_provider=synthetic.atlas()).run(
        NoProgress(),
        CountParams(
            predictions_dir=root / "detections",
            annotations_dir=root / "aligned",
            output_dir=root / "out",
            pixel_size_um=synthetic.PIXEL_SIZE_UM,
            include_layers=True,
        ),
    )
    assert result.success, result.errors
    return root / "out" / "count_results.csv"


@pytest.fixture
def earlier(tmp_path: Path) -> Path:
    path = tmp_path / "earlier_count_results.csv"
    path.write_text(synthetic.EARLIER_LAYOUT, encoding="utf-8")
    return path


def _collate(tmp_path: Path, inputs: list[Path], include_layers: bool = True) -> StepResult:
    return CollateStep(BelljarConfig(), atlas_provider=synthetic.atlas()).run(
        NoProgress(),
        CollateParams(
            input_csv=inputs, output_dir=tmp_path / "results", include_layers=include_layers
        ),
    )


def _collated(tmp_path: Path) -> list[dict[str, str]]:
    return synthetic.read_table(tmp_path / "results" / "collated_results.csv")


def _column(rows: list[dict[str, str]], channel: int, column: str) -> dict[str, str]:
    return {row["acronym"]: row[column] for row in rows if row["channel"] == str(channel)}


class TestTableOfTheCountStep:
    def test_table_has_a_row_per_region_and_channel_summed_over_sections(
        self, counted: Path, tmp_path: Path
    ) -> None:
        result = _collate(tmp_path, [counted])

        assert result.success and result.warnings == []
        path = tmp_path / "results" / "collated_results.csv"
        assert synthetic.header(path) == list(COLLATED_COLUMNS)
        rows = _collated(tmp_path)
        assert [(row["acronym"], row["channel"]) for row in rows] == [
            (acronym, channel)
            for acronym in ("root", "A", "A1", "A2", "B", "outside")
            for channel in ("0", "1")
        ]
        assert {row["sections"] for row in rows} == {"2"}
        assert {row["rollup"] for row in rows} == {"full"}
        assert _column(rows, 0, "count") == {
            "root": "13",
            "A": "7",
            "A1": "4",
            "A2": "2",
            "B": "6",
            "outside": "2",
        }
        assert _column(rows, 1, "count") == {
            "root": "4",
            "A": "3",
            "A1": "1",
            "A2": "2",
            "B": "1",
            "outside": "5",
        }

    def test_areas_are_summed_and_the_density_is_that_of_the_sums(
        self, counted: Path, tmp_path: Path
    ) -> None:
        _collate(tmp_path, [counted])

        rows = _collated(tmp_path)
        assert _column(rows, 0, "area_px")["A1"] == "20000"
        assert _column(rows, 0, "area_um2")["A1"] == "8450"
        assert float(_column(rows, 0, "density_per_mm2")["A1"]) == pytest.approx(4 / (8450 / 1e6))
        assert _column(rows, 0, "area_px")["root"] == "50000"

    def test_region_columns_are_those_of_the_count_table(
        self, counted: Path, tmp_path: Path
    ) -> None:
        _collate(tmp_path, [counted])

        columns = ("region_id", "acronym", "name", "parent_acronym", "depth", "is_leaf")
        counts = {tuple(row[column] for column in columns) for row in synthetic.read_table(counted)}
        collated = {tuple(row[column] for column in columns) for row in _collated(tmp_path)}
        assert collated == counts

    def test_without_layers_their_rows_are_left_out_and_the_area_above_is_a_leaf(
        self, counted: Path, tmp_path: Path
    ) -> None:
        _collate(tmp_path, [counted], include_layers=False)

        rows = _collated(tmp_path)
        assert _column(rows, 0, "count") == {"root": "13", "A": "7", "B": "6", "outside": "2"}
        assert _column(rows, 0, "is_leaf") == {
            "root": "false",
            "A": "true",
            "B": "true",
            "outside": "",
        }

    def test_metrics_count_each_cell_of_a_region_once(self, counted: Path, tmp_path: Path) -> None:
        result = _collate(tmp_path, [counted])

        assert result.metrics == {"total_count": 17, "regions_with_counts": 5}

    def test_two_files_are_added_up_and_their_sections_counted_apart(
        self, counted: Path, tmp_path: Path
    ) -> None:
        again = tmp_path / "second_run.csv"
        again.write_bytes(counted.read_bytes())

        _collate(tmp_path, [counted, again])

        rows = _collated(tmp_path)
        assert {row["sections"] for row in rows} == {"4"}
        assert _column(rows, 0, "count")["root"] == "26"


class TestLayoutOfEarlierVersions:
    def test_rows_are_marked_one_level_and_have_no_physical_units(
        self, earlier: Path, tmp_path: Path
    ) -> None:
        result = _collate(tmp_path, [earlier])

        assert result.success and result.warnings == []
        rows = _collated(tmp_path)
        assert {row["rollup"] for row in rows} == {"one_level"}
        assert {(row["area_um2"], row["density_per_mm2"]) for row in rows} == {("", "")}
        assert [(row["acronym"], row["channel"]) for row in rows] == [
            (acronym, channel) for acronym in ("A", "A1", "B", "OLD") for channel in ("0", "1")
        ]

    def test_counts_and_stated_areas_are_summed_over_the_sections(
        self, earlier: Path, tmp_path: Path
    ) -> None:
        _collate(tmp_path, [earlier])

        rows = _collated(tmp_path)
        assert _column(rows, 0, "count") == {"A": "1", "A1": "3", "B": "6", "OLD": "5"}
        assert _column(rows, 1, "count") == {"A": "0", "A1": "1", "B": "1", "OLD": "0"}
        assert _column(rows, 0, "sections") == {"A": "1", "A1": "1", "B": "2", "OLD": "1"}
        assert _column(rows, 0, "area_px") == {"A": "5000", "A1": "10000", "B": "9000", "OLD": "70"}

    def test_region_columns_come_from_the_atlas_where_it_has_the_acronym(
        self, earlier: Path, tmp_path: Path
    ) -> None:
        _collate(tmp_path, [earlier])

        columns = ("region_id", "acronym", "name", "parent_acronym", "depth", "is_leaf")
        rows = [row for row in _collated(tmp_path) if row["channel"] == "0"]
        assert [tuple(row[column] for column in columns) for row in rows] == [
            ("10", "A", "Area A", "root", "1", "false"),
            ("11", "A1", "Area A, layer 1", "A", "2", "true"),
            ("20", "B", "Area B", "root", "1", "true"),
            ("", "OLD", "Gone from the atlas", "", "", ""),
        ]

    def test_without_layers_their_cells_are_added_to_the_area_above(
        self, earlier: Path, tmp_path: Path
    ) -> None:
        _collate(tmp_path, [earlier], include_layers=False)

        rows = _collated(tmp_path)
        assert _column(rows, 0, "count") == {"A": "4", "B": "6", "OLD": "5"}
        assert _column(rows, 1, "count") == {"A": "1", "B": "1", "OLD": "0"}
        assert _column(rows, 0, "sections")["A"] == "1"
        assert _column(rows, 0, "area_px")["A"] == "5000"

    def test_metrics_add_up_every_row(self, earlier: Path, tmp_path: Path) -> None:
        result = _collate(tmp_path, [earlier])

        assert result.metrics == {"total_count": 17, "regions_with_counts": 4}


class TestMixedLayouts:
    def test_rows_of_the_two_layouts_are_kept_apart_and_the_step_says_so(
        self, counted: Path, earlier: Path, tmp_path: Path
    ) -> None:
        result = _collate(tmp_path, [earlier, counted])

        assert result.success
        (warning,) = result.warnings
        assert "one_level" in warning and "two layouts" in warning
        rows = _collated(tmp_path)
        assert [row["rollup"] for row in rows] == ["full"] * 12 + ["one_level"] * 8
        area_b = [row for row in rows if row["acronym"] == "B" and row["channel"] == "0"]
        assert [(row["rollup"], row["count"], row["sections"]) for row in area_b] == [
            ("full", "6", "2"),
            ("one_level", "6", "2"),
        ]
        assert result.metrics == {"total_count": 34, "regions_with_counts": 9}


class TestRefusals:
    @pytest.mark.parametrize("text", ["", "Region Acronym,Region Name,Total Count\nA,Area A,3\n"])
    def test_file_that_is_no_count_file_fails_the_step_and_leaves_no_table(
        self, tmp_path: Path, text: str
    ) -> None:
        path = tmp_path / "other.csv"
        path.write_text(text, encoding="utf-8")

        result = _collate(tmp_path, [path])

        assert result.success is False
        assert result.errors[0].startswith("other.csv is not a count file")
        assert list((tmp_path / "results").iterdir()) == []

    def test_count_file_without_a_row_fails_the_step_and_leaves_no_table(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "count_results.csv"
        path.write_text(",".join(COUNT_TABLE_COLUMNS) + "\n", encoding="utf-8")

        result = _collate(tmp_path, [path])

        assert result.success is False
        assert result.errors == ["No region has a row in count_results.csv"]
        assert list((tmp_path / "results").iterdir()) == []

    def test_file_given_twice_fails_the_step_however_its_path_is_written(
        self, counted: Path, tmp_path: Path
    ) -> None:
        roundabout = counted.parent / ".." / counted.parent.name / counted.name

        result = _collate(tmp_path, [counted, roundabout])

        assert result.success is False
        assert result.errors == [f"A count file is given twice: {counted.resolve()}"]
        assert list((tmp_path / "results").iterdir()) == []

    def test_missing_files_are_named_before_the_step_runs(self, tmp_path: Path) -> None:
        there = tmp_path / "there.csv"
        there.write_text(synthetic.EARLIER_LAYOUT, encoding="utf-8")
        absent = tmp_path / "absent.csv"

        params = CollateParams(input_csv=[there, absent], output_dir=tmp_path)

        assert params.input_errors() == [f"Input CSV does not exist: {absent}"]
        assert CollateParams(input_csv=[], output_dir=tmp_path).input_errors() == [
            "No input CSV was given"
        ]

    def test_one_file_may_be_given_alone(self, earlier: Path, tmp_path: Path) -> None:
        params = CollateParams.model_validate({"input_csv": str(earlier), "output_dir": "/o"})

        assert params.input_csvs == [earlier]
        assert params.input_errors() == []


def test_collate_counts_returns_the_rows_it_would_write(earlier: Path) -> None:
    structures: dict[int, dict[str, Any]] = synthetic.STRUCTURES

    rows = collate_counts([earlier], structures, include_layers=True)

    assert [(row.acronym, row.channel, row.count) for row in rows][:2] == [("A", 0, 1), ("A", 1, 0)]
    assert rows[0].density_per_mm2 is None
