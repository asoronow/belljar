"""The tables of the count step over a section whose counts and areas add up by hand."""

from __future__ import annotations

import json
import os
import pickle
import tracemalloc
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import tifffile
from pydantic import ValidationError

from belljar.config import BelljarConfig
from belljar.io.count_tables import (
    COLOCALIZATION_COLUMNS,
    COUNT_TABLE_COLUMNS,
    read_count_table,
)
from belljar.io.label_files import LabelDescription, encode_label_file, read_labels
from belljar.pipeline.collate import CollateStep
from belljar.pipeline.count import CountStep, check_one_image
from belljar.pipeline.params import IOU_THRESHOLD_FLOOR, CollateParams, CountParams
from belljar.pipeline.progress import NoProgress, StepCancelled
from belljar.types import DetectionResult, StepResult
from tests import count_synthetic as synthetic
from tests.progress_recording import RecordingProgress, Report

if TYPE_CHECKING:
    from pathlib import Path


def _run(root: Path, progress: Any = None, **params: Any) -> StepResult:
    return CountStep(BelljarConfig(), atlas_provider=synthetic.atlas()).run(
        progress or NoProgress(),
        CountParams.model_validate(
            {
                "predictions_dir": root / "detections",
                "annotations_dir": root / "aligned",
                "output_dir": root / "out",
                "pixel_size_um": synthetic.PIXEL_SIZE_UM,
                **params,
            }
        ),
    )


def _counts(root: Path) -> list[dict[str, str]]:
    return synthetic.read_table(root / "out" / "count_results.csv")


def _by_region(rows: list[dict[str, str]], channel: int, column: str) -> dict[str, str]:
    return {row["acronym"]: row[column] for row in rows if row["channel"] == str(channel)}


@pytest.fixture
def section(tmp_path: Path) -> Path:
    synthetic.write_section(tmp_path, "s1")
    return tmp_path


class TestTable:
    def test_table_has_one_header_and_a_row_per_section_region_and_channel(
        self, section: Path
    ) -> None:
        synthetic.write_section(section, "s2")

        result = _run(section, include_layers=True)

        assert result.success and result.warnings == []
        assert synthetic.header(section / "out" / "count_results.csv") == list(COUNT_TABLE_COLUMNS)
        assert list(COUNT_TABLE_COLUMNS) == [
            "section",
            "region_id",
            "acronym",
            "name",
            "parent_acronym",
            "depth",
            "is_leaf",
            "hemisphere",
            "channel",
            "count",
            "area_px",
            "area_um2",
            "density_per_mm2",
        ]
        rows = _counts(section)
        assert [(row["section"], row["acronym"], row["channel"]) for row in rows] == [
            (name, acronym, channel)
            for name in ("s1", "s2")
            for acronym in ("root", "A", "A1", "A2", "B", "outside")
            for channel in ("0", "1")
        ]

    def test_region_columns_place_each_region_in_the_atlas(self, section: Path) -> None:
        _run(section, include_layers=True)

        rows = [row for row in _counts(section) if row["channel"] == "0"]
        columns = ("region_id", "acronym", "name", "parent_acronym", "depth", "is_leaf")
        assert [tuple(row[column] for column in columns) for row in rows] == [
            ("997", "root", "root", "", "0", "false"),
            ("10", "A", "Area A", "root", "1", "false"),
            ("11", "A1", "Area A, layer 1", "A", "2", "true"),
            ("12", "A2", "Area A, layer 2", "A", "2", "true"),
            ("20", "B", "Area B", "root", "1", "true"),
            ("0", "outside", "Outside tissue", "", "", ""),
        ]

    def test_region_without_tissue_in_the_section_has_no_row(self, tmp_path: Path) -> None:
        image = synthetic.labels()
        image[image == synthetic.AREA_B] = 0
        cells = ({synthetic.LAYER_1: 1},)
        synthetic.write_section(tmp_path, "s1", synthetic.detections(cells), image)

        _run(tmp_path, include_layers=True)

        assert [row["acronym"] for row in _counts(tmp_path)] == ["root", "A", "A1", "A2", "outside"]
        assert _by_region(_counts(tmp_path), 0, "count")["A2"] == "0"


class TestRollUp:
    def test_cell_counts_for_its_region_and_every_region_above(self, section: Path) -> None:
        _run(section, include_layers=True)

        rows = _counts(section)
        assert _by_region(rows, 0, "count") == {
            "root": "10",
            "A": "6",
            "A1": "3",
            "A2": "2",
            "B": "4",
            "outside": "2",
        }
        assert _by_region(rows, 1, "count") == {
            "root": "2",
            "A": "1",
            "A1": "1",
            "A2": "0",
            "B": "1",
            "outside": "1",
        }

    def test_pixel_counts_for_its_region_and_every_region_above(self, section: Path) -> None:
        _run(section, include_layers=True)

        assert _by_region(_counts(section), 1, "area_px") == {
            "root": "25000",
            "A": "20000",
            "A1": "10000",
            "A2": "5000",
            "B": "5000",
            "outside": "5000",
        }

    @pytest.mark.parametrize("include_layers", [True, False])
    def test_parent_holds_the_sum_of_its_children(
        self, section: Path, include_layers: bool
    ) -> None:
        _run(section, include_layers=include_layers)

        for channel in (0, 1):
            count = {k: int(v) for k, v in _by_region(_counts(section), channel, "count").items()}
            area = {k: int(v) for k, v in _by_region(_counts(section), channel, "area_px").items()}
            assert count["root"] == count["A"] + count["B"]
            assert area["root"] == area["A"] + area["B"]
        # Channel 1 has no cell on a pixel labelled with area A itself.
        if include_layers:
            assert count["A"] == count["A1"] + count["A2"]

    def test_without_layers_their_cells_and_pixels_are_those_of_the_area(
        self, section: Path
    ) -> None:
        _run(section, include_layers=False)

        rows = _counts(section)
        assert _by_region(rows, 0, "count") == {"root": "10", "A": "6", "B": "4", "outside": "2"}
        assert _by_region(rows, 0, "area_px") == {
            "root": "25000",
            "A": "20000",
            "B": "5000",
            "outside": "5000",
        }
        assert _by_region(rows, 0, "is_leaf") == {
            "root": "false",
            "A": "true",
            "B": "true",
            "outside": "",
        }

    def test_cells_outside_the_tissue_are_in_no_region(self, section: Path) -> None:
        result = _run(section)

        rows = _counts(section)
        cells = sum(sum(per_label.values()) for per_label in synthetic.CELLS)
        outside = sum(int(row["count"]) for row in rows if row["region_id"] == "0")
        roots = sum(int(row["count"]) for row in rows if row["depth"] == "0")
        assert (cells, outside, roots) == (15, 3, 12)
        assert result.metrics == {
            "sections_counted": 1,
            "total_detections_assigned": 12,
            "detections_outside_tissue": 3,
        }

    @pytest.mark.parametrize(
        ("centre", "on_image"),
        [
            ((synthetic.WIDTH - 0.5, 50.0), True),
            ((synthetic.WIDTH - 1.0, synthetic.HEIGHT - 0.25), True),
            ((0.0, 0.0), True),
            ((float(synthetic.WIDTH), 50.0), False),
            ((50.0, float(synthetic.HEIGHT)), False),
            ((synthetic.WIDTH + 40.0, 50.0), False),
            ((-0.5, 50.0), False),
            ((50.0, -3.0), False),
        ],
    )
    def test_cell_is_on_the_image_when_its_centre_rounds_down_onto_a_pixel_and_outside_otherwise(
        self, tmp_path: Path, centre: tuple[float, float], on_image: bool
    ) -> None:
        image = np.full((synthetic.HEIGHT, synthetic.WIDTH), synthetic.AREA_B, dtype=np.uint32)
        results = synthetic.detections(({synthetic.AREA_B: 2},))
        results[0].boxes.append(synthetic.box(*centre))
        results[0].scores.append(0.9)
        synthetic.write_section(tmp_path, "s1", results, image)

        result = _run(tmp_path)

        count = _by_region(_counts(tmp_path), 0, "count")
        assert (count["B"], count["root"], count["outside"]) == (
            ("3", "3", "0") if on_image else ("2", "2", "1")
        )
        assert _by_region(_counts(tmp_path), 0, "area_px")["outside"] == "0"
        assert result.metrics["detections_outside_tissue"] == (0 if on_image else 1)

    def test_cells_on_a_label_the_atlas_does_not_name_are_warned_of(self, tmp_path: Path) -> None:
        image = synthetic.labels()
        image[image == synthetic.AREA_B] = 4242
        synthetic.write_section(tmp_path, "s1", image=image)

        result = _run(tmp_path)

        assert result.success
        assert result.warnings == [
            "s1: 5 cells and 5000 pixels are on labels the atlas does not name and count "
            "for no region: 4242"
        ]
        assert _by_region(_counts(tmp_path), 0, "count") == {"root": "6", "A": "6", "outside": "2"}
        assert result.metrics["total_detections_assigned"] == 7


class TestPhysicalUnits:
    def test_region_of_100_by_100_pixels_at_0_65_um_is_4225_um2(self, section: Path) -> None:
        _run(section, include_layers=True)

        rows = _counts(section)
        assert _by_region(rows, 0, "area_px")["A1"] == "10000"
        assert _by_region(rows, 0, "area_um2")["A1"] == "4225"

    def test_density_is_cells_per_square_millimetre(self, section: Path) -> None:
        _run(section, include_layers=True)

        density = _by_region(_counts(section), 0, "density_per_mm2")
        assert float(density["A1"]) == pytest.approx(3 / (4225 / 1e6))
        assert float(density["root"]) == pytest.approx(10 / (25000 * 0.65**2 / 1e6))
        assert float(density["A1"]) == pytest.approx(710.0591716)

    def test_density_of_an_area_of_zero_is_empty(self, tmp_path: Path) -> None:
        image = np.full((synthetic.HEIGHT, synthetic.WIDTH), synthetic.AREA_B, dtype=np.uint32)
        synthetic.write_section(tmp_path, "s1", image=image)

        _run(tmp_path)

        (outside, _) = (row for row in _counts(tmp_path) if row["acronym"] == "outside")
        assert (outside["count"], outside["area_px"], outside["area_um2"]) == ("0", "0", "0")
        assert outside["density_per_mm2"] == ""

    def test_areas_are_in_pixels_of_the_image_the_cells_were_detected_on(
        self, tmp_path: Path
    ) -> None:
        coarse = synthetic.labels()[::2, ::2]
        predictions, annotations = synthetic.write_section(tmp_path, "s1")
        (annotations / "Annotation_s1.tif").unlink()
        np.save(annotations / "Annotation_s1.npy", coarse)

        _run(tmp_path)

        area = {k: int(v) for k, v in _by_region(_counts(tmp_path), 0, "area_px").items()}
        assert coarse.shape == (synthetic.HEIGHT // 2, synthetic.WIDTH // 2)
        assert area["root"] + area["outside"] == synthetic.HEIGHT * synthetic.WIDTH

    @pytest.mark.parametrize("stated", [{}, {"pixel_size_um": None}])
    def test_missing_pixel_size_is_refused(self, stated: dict[str, Any]) -> None:
        with pytest.raises(ValidationError) as refused:
            CountParams.model_validate(
                {"predictions_dir": "/p", "annotations_dir": "/a", "output_dir": "/o", **stated}
            )

        assert "pixel_size_um" in str(refused.value)

    @pytest.mark.parametrize("size", [0, -0.65, float("nan"), float("inf"), "wide"])
    def test_pixel_size_that_is_not_a_finite_number_above_zero_is_refused(self, size: Any) -> None:
        with pytest.raises(ValidationError) as refused:
            CountParams.model_validate(
                {
                    "predictions_dir": "/p",
                    "annotations_dir": "/a",
                    "output_dir": "/o",
                    "pixel_size_um": size,
                }
            )

        assert [error["loc"] for error in refused.value.errors()] == [("pixel_size_um",)]


class TestColocalizationTable:
    def test_table_has_a_row_per_section_and_ordered_pair_of_channels(self, section: Path) -> None:
        _run(section)

        path = section / "out" / "colocalization.csv"
        assert synthetic.header(path) == list(COLOCALIZATION_COLUMNS)
        assert list(COLOCALIZATION_COLUMNS) == [
            "section",
            "channel_a",
            "channel_b",
            "method",
            "threshold",
            "count_a",
            "count_b",
            "colocalized",
            "share_of_a",
            "share_of_b",
        ]
        # The first cells of a band are at the same place in both channels: one in layer
        # 1, one in area B and one outside the tissue.
        assert synthetic.read_table(path) == [
            {
                "section": "s1",
                "channel_a": "0",
                "channel_b": "1",
                "method": "centroid_distance",
                "threshold": "10",
                "count_a": "12",
                "count_b": "3",
                "colocalized": "6",
                "share_of_a": "0.5",
                "share_of_b": "2",
            },
            {
                "section": "s1",
                "channel_a": "1",
                "channel_b": "0",
                "method": "centroid_distance",
                "threshold": "10",
                "count_a": "3",
                "count_b": "12",
                "colocalized": "3",
                "share_of_a": "1",
                "share_of_b": "0.25",
            },
        ]

    def test_method_and_threshold_of_the_request_are_used_and_written(self, section: Path) -> None:
        _run(section, colocalization_method="iou", colocalization_threshold=0.9)

        first, second = synthetic.read_table(section / "out" / "colocalization.csv")
        assert (first["method"], first["threshold"], first["colocalized"]) == ("iou", "0.9", "3")
        assert (second["method"], second["threshold"], second["colocalized"]) == ("iou", "0.9", "3")

    def test_method_without_a_threshold_leaves_the_cell_empty(self, section: Path) -> None:
        _run(section, colocalization_method="centroid_in_box")

        first, _ = synthetic.read_table(section / "out" / "colocalization.csv")
        assert (first["method"], first["threshold"], first["colocalized"]) == (
            "centroid_in_box",
            "",
            "3",
        )

    def test_share_of_a_channel_without_cells_is_empty(self, tmp_path: Path) -> None:
        synthetic.write_section(tmp_path, "s1", synthetic.detections(({synthetic.LAYER_1: 2}, {})))

        _run(tmp_path)

        first, second = synthetic.read_table(tmp_path / "out" / "colocalization.csv")
        assert (first["count_b"], first["colocalized"]) == ("0", "0")
        assert (first["share_of_a"], first["share_of_b"]) == ("0", "")
        assert (second["share_of_a"], second["share_of_b"]) == ("", "0")

    def test_one_channel_leaves_the_table_with_its_header_alone(self, tmp_path: Path) -> None:
        synthetic.write_section(tmp_path, "s1", synthetic.detections(synthetic.CELLS[:1]))

        assert _run(tmp_path).success
        assert synthetic.read_table(tmp_path / "out" / "colocalization.csv") == []

    @pytest.mark.parametrize(
        "request_",
        [
            {"colocalization_method": "nearest"},
            {"colocalization_method": "centroid_in_box", "colocalization_threshold": 3},
            {"colocalization_method": "iou", "colocalization_threshold": 1},
            {"colocalization_method": "iou", "colocalization_threshold": 0.049},
            {"colocalization_threshold": 0},
            {"colocalization_threshold": float("nan")},
        ],
    )
    def test_method_or_threshold_that_does_not_fit_is_refused(
        self, request_: dict[str, Any]
    ) -> None:
        with pytest.raises(ValidationError):
            CountParams.model_validate(
                {
                    "predictions_dir": "/p",
                    "annotations_dir": "/a",
                    "output_dir": "/o",
                    "pixel_size_um": 0.65,
                    **request_,
                }
            )

    def test_iou_threshold_at_its_floor_is_taken(self) -> None:
        params = CountParams(
            predictions_dir="/p",
            annotations_dir="/a",
            output_dir="/o",
            pixel_size_um=0.65,
            colocalization_method="iou",
            colocalization_threshold=IOU_THRESHOLD_FLOOR,
        )

        assert params.colocalization_threshold_in_use == 0.05


class TestRun:
    @pytest.fixture
    def sections(self, tmp_path: Path) -> Path:
        for name in ("s1", "s2", "s3"):
            synthetic.write_section(tmp_path, name)
        return tmp_path

    def test_each_section_is_reported_and_both_tables_are_in_place_whole(
        self, sections: Path
    ) -> None:
        progress = RecordingProgress()

        result = _run(sections, progress)

        assert result.success
        assert result.output_path == str(sections / "out" / "count_results.csv")
        assert progress.reports == [
            *(Report(index, 3, f"Counting s{index + 1}", f"s{index + 1}") for index in range(3)),
            Report(3, 3, "Writing output"),
            Report(3, 3, "Done"),
        ]
        assert sorted(path.name for path in (sections / "out").iterdir()) == [
            "colocalization.csv",
            "count_results.csv",
        ]

    def test_run_cancelled_while_it_counts_leaves_no_file(self, sections: Path) -> None:
        progress = RecordingProgress(cancel_at="s2")

        with pytest.raises(StepCancelled):
            _run(sections, progress)

        assert progress.sections == ["s1", "s2"]
        assert list((sections / "out").iterdir()) == []

    def test_run_cancelled_after_the_last_section_leaves_no_file(self, sections: Path) -> None:
        with pytest.raises(StepCancelled):
            _run(sections, RecordingProgress(cancel_at="s3"))

        assert list((sections / "out").iterdir()) == []

    def test_metrics_are_strict_json(self, sections: Path) -> None:
        metrics = _run(sections).metrics

        assert json.loads(json.dumps(metrics, allow_nan=False)) == {
            "sections_counted": 3,
            "total_detections_assigned": 36,
            "detections_outside_tissue": 9,
        }
        assert all(type(value) is int for value in metrics.values())

    def test_section_whose_channels_state_two_image_sizes_is_left_out_with_a_warning(
        self, sections: Path
    ) -> None:
        results = synthetic.detections()
        results[1].image_width = synthetic.WIDTH * 2
        synthetic.write_detections(sections / "detections", "s2", results)

        result = _run(sections)

        assert result.success
        assert result.warnings == [
            "Failed to count s2: the channels do not state one image size: 300x100, 600x100"
        ]
        assert {row["section"] for row in _counts(sections)} == {"s1", "s3"}

    def test_run_that_counts_no_section_fails_and_leaves_the_tables_of_an_earlier_run(
        self, sections: Path
    ) -> None:
        assert _run(sections).success
        tables = {path.name: path.read_bytes() for path in (sections / "out").iterdir()}
        for name in ("s1", "s2", "s3"):
            results = synthetic.detections()
            results[1].image_width = synthetic.WIDTH * 2
            synthetic.write_detections(sections / "detections", name, results)
        synthetic.write_detections(sections / "detections", "s4", [])
        synthetic.write_labels(sections / "aligned", "s4", synthetic.labels())

        result = _run(sections)

        assert result.success is False
        assert result.errors == [
            "No section could be counted. "
            "s1: the channels do not state one image size: 300x100, 600x100; "
            "s2: the channels do not state one image size: 300x100, 600x100; "
            "s3: the channels do not state one image size: 300x100, 600x100; and 1 more"
        ]
        assert len(result.warnings) == 4
        assert {path.name: path.read_bytes() for path in (sections / "out").iterdir()} == tables

    def test_run_that_counts_no_section_writes_no_table(self, tmp_path: Path) -> None:
        synthetic.write_section(tmp_path, "s1", results=[])

        result = _run(tmp_path)

        assert result.success is False
        assert result.errors == [
            "No section could be counted. s1: the channels do not state one image size: none"
        ]
        assert list((tmp_path / "out").iterdir()) == []

    def test_section_without_a_channel_is_left_out_with_a_warning(self, sections: Path) -> None:
        synthetic.write_detections(sections / "detections", "s1", list[DetectionResult]())

        result = _run(sections)

        assert result.warnings == [
            "Failed to count s1: the channels do not state one image size: none"
        ]
        assert result.metrics["sections_counted"] == 2


RAN: list[str] = []


def _run_carried(what: str) -> str:
    RAN.append(what)
    return what


class Carrier:
    """Pickles as a call, as a file made to run code does."""

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (_run_carried, ("carried",))


class TestFilesOfEarlierVersions:
    @staticmethod
    def _earlier(root: Path, name: str, labels_as: str = "npy") -> None:
        """Write a section as an earlier version did: pickled detections, labels as an array."""
        (root / "detections").mkdir(exist_ok=True)
        (root / "aligned").mkdir(exist_ok=True)
        with open(root / "detections" / f"Predictions_{name}.pkl", "wb") as file:
            pickle.dump(synthetic.detections(), file)
        if labels_as == "npy":
            np.save(root / "aligned" / f"Annotation_{name}.npy", synthetic.labels())
        else:
            with open(root / "aligned" / f"Annotation_{name}.pkl", "wb") as file:
                pickle.dump(synthetic.labels(), file)

    @pytest.mark.parametrize("labels_as", ["npy", "pkl"])
    def test_section_of_an_earlier_version_is_counted_as_one_of_this_version(
        self, tmp_path: Path, labels_as: str
    ) -> None:
        (tmp_path / "now").mkdir()
        (tmp_path / "then").mkdir()
        synthetic.write_section(tmp_path / "now", "s1")
        self._earlier(tmp_path / "then", "s1", labels_as)

        assert _run(tmp_path / "now").success and _run(tmp_path / "then").success

        for table in ("count_results.csv", "colocalization.csv"):
            assert (tmp_path / "then" / "out" / table).read_bytes() == (
                tmp_path / "now" / "out" / table
            ).read_bytes()

    def test_file_of_this_version_is_read_where_a_section_has_both(self, tmp_path: Path) -> None:
        synthetic.write_section(tmp_path, "s1")
        (tmp_path / "detections" / "Predictions_s1.pkl").write_bytes(b"not read")
        (tmp_path / "aligned" / "Annotation_s1.npy").write_bytes(b"not read")
        (tmp_path / "aligned" / "Annotation_s1.pkl").write_bytes(b"not read")

        result = _run(tmp_path)

        assert result.success and result.warnings == []

    @pytest.mark.parametrize("which", ["detections", "aligned"])
    def test_pickle_that_carries_a_call_leaves_its_section_out_and_the_call_is_not_made(
        self, tmp_path: Path, which: str
    ) -> None:
        self._earlier(tmp_path, "s1", "pkl")
        self._earlier(tmp_path, "s2", "pkl")
        name = "Predictions_s2.pkl" if which == "detections" else "Annotation_s2.pkl"
        (tmp_path / which / name).write_bytes(pickle.dumps([Carrier()]))
        RAN.clear()

        result = _run(tmp_path)

        assert RAN == []
        assert result.success
        (warning,) = result.warnings
        assert warning.startswith(f"Failed to count s2: {name} is a pickle that names ")
        assert "which is not read" in warning
        assert {row["section"] for row in _counts(tmp_path)} == {"s1"}

    def test_array_file_that_holds_a_pickle_is_not_read(self, tmp_path: Path) -> None:
        self._earlier(tmp_path, "s1")
        hidden = np.empty(1, dtype=object)
        hidden[0] = Carrier()
        np.save(tmp_path / "aligned" / "Annotation_s1.npy", hidden, allow_pickle=True)
        RAN.clear()

        result = _run(tmp_path)

        assert RAN == [] and result.success is False


class TestBoxesThatAreNotBoxes:
    def test_section_with_a_box_stated_the_wrong_way_round_is_left_out_with_a_warning(
        self, tmp_path: Path
    ) -> None:
        synthetic.write_section(tmp_path, "s1")
        _, annotations = synthetic.write_section(tmp_path, "s2")
        stated = json.loads((tmp_path / "detections" / "s1.json").read_text(encoding="utf-8"))
        left, top, right, bottom = stated["channels"][0]["boxes"][0]
        stated["channels"][0]["boxes"][0] = [right, top, left, bottom]
        (tmp_path / "detections" / "s2.json").write_text(json.dumps(stated), encoding="utf-8")

        result = _run(tmp_path)

        assert result.success
        (warning,) = result.warnings
        assert warning.startswith("Failed to count s2: s2.json holds a channel that is not")
        assert "edges the wrong way round" in warning
        assert {row["section"] for row in _counts(tmp_path)} == {"s1"}


class TestOneImage:
    """The labels and the cells of a section have to be of the same image."""

    @staticmethod
    def _cells(width: int, height: int) -> list[DetectionResult]:
        return [DetectionResult([[1.0, 1.0, 3.0, 3.0]], [0.9], width, height)]

    def test_label_file_made_for_an_image_of_another_shape_leaves_its_section_out(
        self, tmp_path: Path
    ) -> None:
        synthetic.write_section(tmp_path, "s1")
        _, annotations = synthetic.write_section(tmp_path, "s2")
        synthetic.write_labels(annotations, "s2", synthetic.labels()[:, ::2])

        result = _run(tmp_path)

        assert result.success
        assert result.warnings == [
            "Failed to count s2: Annotation_s2.tif was made for an image of 150 by 100 pixels "
            "and s2.json holds the cells of an image of 300 by 100, which is of another shape: "
            "they are not of the same image"
        ]
        assert {row["section"] for row in _counts(tmp_path)} == {"s1"}

    def test_label_file_made_on_a_smaller_copy_of_the_image_counts_as_array_labels_do(
        self, tmp_path: Path
    ) -> None:
        coarse = synthetic.labels()[::2, ::2]
        for name in ("described", "bare"):
            (tmp_path / name).mkdir()
            _, annotations = synthetic.write_section(tmp_path / name, "s1", image=coarse)
        (tmp_path / "bare" / "aligned" / "Annotation_s1.tif").unlink()
        np.save(tmp_path / "bare" / "aligned" / "Annotation_s1.npy", coarse)

        results = [_run(tmp_path / name) for name in ("described", "bare")]

        assert [result.warnings for result in results] == [[], []]
        assert (tmp_path / "described" / "out" / "count_results.csv").read_bytes() == (
            tmp_path / "bare" / "out" / "count_results.csv"
        ).read_bytes()

    @pytest.mark.parametrize(
        ("image", "one_image"),
        [
            ((12145, 12661), True),
            ((12145, 12660), True),
            ((607, 633), True),
            ((12661, 12145), False),
            ((12145, 12000), False),
        ],
    )
    def test_size_a_label_file_states_is_held_against_the_image_of_the_cells(
        self, tmp_path: Path, image: tuple[int, int], one_image: bool
    ) -> None:
        labels = synthetic.write_labels(tmp_path, "s1", np.zeros((633, 607), np.uint32))
        files = (tmp_path / "s1.json", self._cells(*image), labels, read_labels(labels))

        if one_image:
            check_one_image(*files)
        else:
            with pytest.raises(
                ValueError,
                match=r"Annotation_s1\.tif was made for an image of 607 by 633 pixels and "
                rf"s1\.json holds the cells of an image of {image[0]} by {image[1]}",
            ):
                check_one_image(*files)

    def test_labels_of_another_shape_than_the_size_their_file_states_are_refused(
        self, tmp_path: Path
    ) -> None:
        described = LabelDescription("synthetic_atlas", None, 12000, 9000, "W")
        path = tmp_path / "Annotation_s1.tif"
        path.write_bytes(encode_label_file(np.zeros((100, 100), np.uint32), described))

        with pytest.raises(
            ValueError,
            match="Annotation_s1.tif holds labels of 100 by 100 pixels and was made for an image "
            "of 12000 by 9000 pixels, which is of another shape",
        ):
            check_one_image(tmp_path / "s1.json", self._cells(12000, 9000), path, read_labels(path))

    @pytest.mark.parametrize("shape", [(1, 1), (1, 3), (15, 400), (400, 15), (16,), (20, 20, 3)])
    def test_array_that_is_no_label_image_of_a_section_pairs_with_nothing(
        self, tmp_path: Path, shape: tuple[int, ...]
    ) -> None:
        files = (tmp_path / "s1.pkl", self._cells(300, 100), tmp_path / "Annotation_s1.pkl")

        with pytest.raises(ValueError, match="at least 16 pixels a side"):
            check_one_image(*files, np.zeros(shape, np.uint32))

    @pytest.mark.parametrize("shape", [(50, 150), (33, 100), (34, 101), (200, 600), (201, 599)])
    def test_labels_that_state_no_size_are_counted_at_any_scale_of_the_image(
        self, tmp_path: Path, shape: tuple[int, int]
    ) -> None:
        predictions, annotations = synthetic.write_section(tmp_path, "s1")
        (annotations / "Annotation_s1.tif").unlink()
        np.save(annotations / "Annotation_s1.npy", np.full(shape, synthetic.AREA_B, np.uint32))

        result = _run(tmp_path)

        assert result.success and result.warnings == []
        area = {k: int(v) for k, v in _by_region(_counts(tmp_path), 0, "area_px").items()}
        assert area["B"] + area["outside"] == synthetic.HEIGHT * synthetic.WIDTH
        assert area["B"] > 0.9 * synthetic.HEIGHT * synthetic.WIDTH

    @pytest.mark.parametrize("suffix", ["npy", "pkl", "tif"])
    def test_labels_of_another_shape_than_the_image_leave_their_section_out(
        self, tmp_path: Path, suffix: str
    ) -> None:
        synthetic.write_section(tmp_path, "s1")
        _, annotations = synthetic.write_section(tmp_path, "s2")
        (annotations / "Annotation_s2.tif").unlink()
        square = np.full((100, 100), synthetic.AREA_B, np.uint32)
        if suffix == "npy":
            np.save(annotations / "Annotation_s2.npy", square)
        elif suffix == "pkl":
            (annotations / "Annotation_s2.pkl").write_bytes(pickle.dumps(square))
        else:
            tifffile.imwrite(annotations / "Annotation_s2.tif", square)

        result = _run(tmp_path)

        assert result.warnings == [
            f"Failed to count s2: Annotation_s2.{suffix} is 100 by 100 pixels and s2.json holds "
            "the cells of an image of 300 by 100, which is of another shape: they are not of "
            "the same image"
        ]
        assert {row["section"] for row in _counts(tmp_path)} == {"s1"}

    @pytest.mark.parametrize(
        ("labels", "image", "one_image"),
        [
            ((633, 607), (12145, 12661), True),
            ((633, 607), (12145, 12660), True),
            ((633, 607), (12661, 12145), False),
            ((633, 607), (12145, 12000), False),
            ((9000, 12000), (12000, 9000), True),
            ((9000, 12000), (9000, 12000), False),
            ((100, 99), (100, 99), False),
            ((99, 100), (100, 99), True),
            ((100, 100), (100, 99), True),
            ((100, 100), (100, 98), False),
            ((16, 48), (300, 100), True),
            ((30, 30), (300, 100), False),
        ],
    )
    def test_shape_is_that_of_the_image_within_a_pixel_of_rounding_at_one_scale(
        self, tmp_path: Path, labels: tuple[int, int], image: tuple[int, int], one_image: bool
    ) -> None:
        held = np.broadcast_to(np.uint32(0), labels)
        files = (tmp_path / "s1.pkl", self._cells(*image), tmp_path / "Annotation_s1.pkl", held)

        if one_image:
            check_one_image(*files)
        else:
            with pytest.raises(ValueError, match="they are not of the same image"):
                check_one_image(*files)


class TestPixelCentres:
    """A pixel of the image reads the pixel of the labels its centre falls in."""

    SCALE = 20
    # Labels 30 wide and 20 high, in four quarters, for an image 600 wide and 400 high.
    LEFT, TOP = 15, 10

    @classmethod
    def _labels(cls) -> np.ndarray:
        labels = np.empty((20, 30), np.uint32)
        labels[: cls.TOP, : cls.LEFT] = synthetic.LAYER_1
        labels[: cls.TOP, cls.LEFT :] = synthetic.LAYER_2
        labels[cls.TOP :, : cls.LEFT] = synthetic.AREA_A
        labels[cls.TOP :, cls.LEFT :] = synthetic.AREA_B
        return labels

    @pytest.mark.parametrize("described", [True, False], ids=["label file", "array file"])
    @pytest.mark.parametrize(
        ("pixel", "acronym"),
        [
            ((299, 199), "A1"),
            ((300, 199), "A2"),
            ((299, 200), "A"),
            ((300, 200), "B"),
            ((290, 190), "A1"),
            ((310, 210), "B"),
            ((0, 0), "A1"),
            ((599, 0), "A2"),
            ((0, 399), "A"),
            ((599, 399), "B"),
            ((599, 199), "A2"),
            ((299, 399), "A"),
        ],
    )
    def test_cell_a_pixel_inside_a_boundary_of_labels_a_twentieth_the_size_is_in_its_region(
        self, tmp_path: Path, pixel: tuple[int, int], acronym: str, described: bool
    ) -> None:
        column, row = pixel
        cell = DetectionResult(
            [[column + 0.5 - 3, row + 0.5 - 3, column + 0.5 + 3, row + 0.5 + 3]], [0.9], 600, 400
        )
        _, annotations = synthetic.write_section(tmp_path, "s1", [cell], self._labels())
        if not described:
            (annotations / "Annotation_s1.tif").unlink()
            np.save(annotations / "Annotation_s1.npy", self._labels())

        result = _run(tmp_path, include_layers=True)

        assert result.success and result.warnings == []
        count = _by_region(_counts(tmp_path), 0, "count")
        leaves = {name: count[name] for name in ("A1", "A2", "B")}
        own_a = int(count["A"]) - int(count["A1"]) - int(count["A2"])
        assert {**leaves, "A": str(own_a)} == {
            name: "1" if name == acronym else "0" for name in ("A1", "A2", "A", "B")
        }
        assert count["outside"] == "0"

    def test_area_of_a_label_is_the_image_pixels_whose_centres_fall_on_it(
        self, tmp_path: Path
    ) -> None:
        cells = [DetectionResult([], [], 600, 400)]
        synthetic.write_section(tmp_path, "s1", cells, self._labels())

        assert _run(tmp_path, include_layers=True).success

        area = {k: int(v) for k, v in _by_region(_counts(tmp_path), 0, "area_px").items()}
        assert (area["A1"], area["A2"], area["B"]) == (300 * 200,) * 3
        assert area["A"] == 3 * 300 * 200 and area["root"] == 600 * 400
        assert area["outside"] == 0

    @pytest.mark.parametrize(("width", "height"), [(601, 399), (45, 30), (31, 21), (30, 20)])
    def test_areas_add_up_to_the_image_at_a_scale_that_is_no_whole_number(
        self, tmp_path: Path, width: int, height: int
    ) -> None:
        cells = [DetectionResult([[1.0, 1.0, 3.0, 3.0]], [0.9], width, height)]
        synthetic.write_section(tmp_path, "s1", cells, self._labels())
        (tmp_path / "aligned" / "Annotation_s1.tif").unlink()
        np.save(tmp_path / "aligned" / "Annotation_s1.npy", self._labels())

        assert _run(tmp_path).success

        area = {k: int(v) for k, v in _by_region(_counts(tmp_path), 0, "area_px").items()}
        assert area["root"] + area["outside"] == width * height

    def test_image_of_a_million_pixels_a_side_is_counted_without_laying_the_labels_out(
        self, tmp_path: Path
    ) -> None:
        side = 1_000_000
        corner = [side - 4.0, side - 4.0, side - 1.0, side - 1.0]
        cells = [DetectionResult([corner], [0.9], side, side)]
        _, annotations = synthetic.write_section(tmp_path, "s1", cells, self._labels())
        (annotations / "Annotation_s1.tif").unlink()
        np.save(annotations / "Annotation_s1.npy", np.full((20, 20), synthetic.AREA_B, np.uint32))
        tracemalloc.start()

        result = _run(tmp_path)

        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert result.success and peak < 64 << 20
        (row,) = (row for row in _counts(tmp_path) if row["acronym"] == "B")
        assert (row["count"], row["area_px"]) == ("1", str(side * side))


class TestStaleArrayLabels:
    def test_array_labels_older_than_other_files_of_their_alignment_are_counted_with_a_warning(
        self, tmp_path: Path
    ) -> None:
        _, annotations = synthetic.write_section(tmp_path, "s1")
        (annotations / "Annotation_s1.tif").unlink()
        np.save(annotations / "Annotation_s1.npy", synthetic.labels())
        os.utime(annotations / "Annotation_s1.npy", (1_000_000, 1_000_000))
        for name in ("Report_s1.json", "Atlas_s1.png", "Report_s10.json", "Notes_s1.txt"):
            (annotations / name).write_bytes(b"")
        os.utime(annotations / "Atlas_s1.png", (500_000, 500_000))

        result = _run(tmp_path)

        assert result.success
        assert result.warnings == [
            "s1: Annotation_s1.npy is older than Report_s1.json beside it; the labels counted "
            "are not those of the alignment that wrote those files"
        ]
        assert {row["section"] for row in _counts(tmp_path)} == {"s1"}

    def test_array_labels_as_new_as_the_files_beside_them_are_counted_without_a_warning(
        self, tmp_path: Path
    ) -> None:
        _, annotations = synthetic.write_section(tmp_path, "s1")
        (annotations / "Annotation_s1.tif").unlink()
        (annotations / "Report_s1.json").write_bytes(b"")
        os.utime(annotations / "Report_s1.json", (1_000_000, 1_000_000))
        np.save(annotations / "Annotation_s1.npy", synthetic.labels())

        assert _run(tmp_path).warnings == []


class TestHemispheres:
    """Cells and areas counted for each side of the atlas the labels state."""

    @staticmethod
    def _sides(split: int = 120) -> np.ndarray:
        """Left of column ``split`` on the left, the rest on the right; one corner on no side."""
        sides = np.full((synthetic.HEIGHT, synthetic.WIDTH), 2, np.uint8)
        sides[:, :split] = 1
        sides[:4, 260:] = 0
        return sides

    @staticmethod
    def _by_side(rows: list[dict[str, str]], channel: int, column: str) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for row in rows:
            if row["channel"] == str(channel):
                found.setdefault(row["acronym"], []).append(f"{row['hemisphere']} {row[column]}")
        return found

    def _run_with_sides(self, tmp_path: Path, **params: Any) -> list[dict[str, str]]:
        tmp_path.mkdir(exist_ok=True)
        synthetic.write_section(tmp_path, "s1")
        synthetic.write_labels(tmp_path / "aligned", "s1", synthetic.labels(), self._sides())
        result = _run(tmp_path, **params)
        assert result.success and result.warnings == []
        return _counts(tmp_path)

    def test_region_has_a_row_for_each_side_and_one_for_no_side_where_something_is_on_it(
        self, tmp_path: Path
    ) -> None:
        rows = self._run_with_sides(tmp_path, include_layers=True)

        # Layer 1 is left of column 100 and layer 2 from 100 to 150, with its cells at 125.
        assert self._by_side(rows, 0, "count") == {
            "root": ["left 3", "right 7"],
            "A": ["left 3", "right 3"],
            "A1": ["left 3", "right 0"],
            "A2": ["left 0", "right 2"],
            "B": ["left 0", "right 4"],
            "outside": ["left 0", "right 2", "unknown 0"],
        }
        assert self._by_side(rows, 0, "area_px") == {
            "root": ["left 12000", "right 13000"],
            "A": ["left 12000", "right 8000"],
            "A1": ["left 10000", "right 0"],
            "A2": ["left 2000", "right 3000"],
            "B": ["left 0", "right 5000"],
            "outside": ["left 0", "right 4840", "unknown 160"],
        }

    @pytest.mark.parametrize("include_layers", [True, False])
    def test_sides_of_a_region_add_up_to_what_the_region_holds_without_them(
        self, tmp_path: Path, include_layers: bool
    ) -> None:
        with_sides = self._run_with_sides(tmp_path / "sides", include_layers=include_layers)
        (tmp_path / "alone").mkdir()
        synthetic.write_section(tmp_path / "alone", "s1")
        assert _run(tmp_path / "alone", include_layers=include_layers).success
        alone = _counts(tmp_path / "alone")

        assert {row["hemisphere"] for row in alone} == {"unknown"}
        for column in ("count", "area_px"):
            added: dict[tuple[str, str], int] = {}
            for row in with_sides:
                key = (row["acronym"], row["channel"])
                added[key] = added.get(key, 0) + int(row[column])
            assert added == {(row["acronym"], row["channel"]): int(row[column]) for row in alone}
        whole = read_count_table(tmp_path / "sides" / "out" / "count_results.csv")
        assert whole == read_count_table(tmp_path / "alone" / "out" / "count_results.csv")

    def test_side_is_read_under_the_centre_of_a_pixel_as_the_label_is(self, tmp_path: Path) -> None:
        labels = np.full((20, 30), synthetic.AREA_B, np.uint32)
        sides = np.full((20, 30), 2, np.uint8)
        sides[:, :15] = 1
        cells = [
            DetectionResult(
                [synthetic.box(299.5, 100.5), synthetic.box(300.5, 100.5)], [0.9, 0.9], 600, 400
            )
        ]
        synthetic.write_section(tmp_path, "s1", cells, labels)
        synthetic.write_labels(tmp_path / "aligned", "s1", labels, sides)

        assert _run(tmp_path).success

        rows = _counts(tmp_path)
        assert self._by_side(rows, 0, "count")["B"] == ["left 1", "right 1"]
        assert self._by_side(rows, 0, "area_px")["B"] == ["left 120000", "right 120000"]

    def test_cell_that_is_not_on_the_image_is_outside_and_on_no_side(self, tmp_path: Path) -> None:
        cells = [
            DetectionResult(
                [synthetic.box(50.0, 10.0), synthetic.box(5000.0, 10.0)],
                [0.9, 0.9],
                synthetic.WIDTH,
                synthetic.HEIGHT,
            )
        ]
        sides = np.ones((synthetic.HEIGHT, synthetic.WIDTH), np.uint8)
        synthetic.write_section(tmp_path, "s1", cells)
        synthetic.write_labels(tmp_path / "aligned", "s1", synthetic.labels(), sides)

        assert _run(tmp_path).success

        count = self._by_side(_counts(tmp_path), 0, "count")
        assert count["outside"] == ["left 0", "right 0", "unknown 1"]
        assert count["A"] == ["left 1", "right 0"]

    def test_labels_of_an_array_file_are_of_no_known_side(self, tmp_path: Path) -> None:
        _, annotations = synthetic.write_section(tmp_path, "s1")
        (annotations / "Annotation_s1.tif").unlink()
        np.save(annotations / "Annotation_s1.npy", synthetic.labels())

        assert _run(tmp_path).success

        assert {row["hemisphere"] for row in _counts(tmp_path)} == {"unknown"}

    def test_collated_counts_are_those_of_the_regions_whole(self, tmp_path: Path) -> None:
        self._run_with_sides(tmp_path / "sides")
        (tmp_path / "alone").mkdir()
        synthetic.write_section(tmp_path / "alone", "s1")
        assert _run(tmp_path / "alone").success

        collated = []
        for root in (tmp_path / "sides", tmp_path / "alone"):
            result = CollateStep(BelljarConfig(), atlas_provider=synthetic.atlas()).run(
                NoProgress(),
                CollateParams(input_csv=root / "out" / "count_results.csv", output_dir=root),
            )
            assert result.success, result.errors
            collated.append((root / "collated_results.csv").read_text())

        assert collated[0] == collated[1]
