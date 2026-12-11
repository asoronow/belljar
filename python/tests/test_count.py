"""Cells counted by region: the step and its tables, the sides, shared cells, and collation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from belljar.atlas.section_slice import slice_for_alignment
from belljar.config import BelljarConfig
from belljar.detection.colocalization import as_boxes, colocalized
from belljar.io.count_tables import (
    COLLATED_COLUMNS,
    COLOCALIZATION_COLUMNS,
    COUNT_TABLE_COLUMNS,
    CountRow,
    write_count_table,
)
from belljar.io.label_files import LabelDescription, encode_label_file
from belljar.pipeline.collate import CollateStep
from belljar.pipeline.count import CountStep, SectionPairingError, pair_section_files
from belljar.pipeline.params import (
    COLOCALIZATION_THRESHOLDS,
    CollateParams,
    ColocalizationMethod,
    CountParams,
)
from belljar.pipeline.progress import NoProgress
from belljar.registration.preprocessing import resize_nearest_neighbor
from belljar.types import DetectionResult, SliceAlignment, StepResult
from tests import count_synthetic as synthetic
from tests.atlas_source import ArrayAtlas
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


class TestPhysicalUnits:
    def test_region_of_100_by_100_pixels_at_0_65_um_is_4225_um2(self, section: Path) -> None:
        _run(section, include_layers=True)

        rows = _counts(section)
        assert _by_region(rows, 0, "area_px")["A1"] == "10000"
        assert _by_region(rows, 0, "area_um2")["A1"] == "4225"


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

    def test_section_whose_labels_and_cells_are_not_of_one_image_is_left_out_with_a_warning(
        self, sections: Path
    ) -> None:
        results = synthetic.detections()
        for channel in results:
            channel.image_height = synthetic.HEIGHT * 3
        synthetic.write_detections(sections / "detections", "s2", results)

        result = _run(sections)

        assert result.success
        assert result.warnings == [
            "Failed to count s2: Annotation_s2.tif was made for an image of 300 by 100 pixels "
            "and s2.json holds the cells of an image of 300 by 300, which is of another shape: "
            "they are not of the same image"
        ]
        assert {row["section"] for row in _counts(sections)} == {"s1", "s3"}
        assert result.metrics["sections_counted"] == 2


ROOT, OUTER, ON_LEFT, MIDLINE, ON_RIGHT = 997, 40, 10, 30, 20
STRUCTURES: dict[int, dict[str, Any]] = {
    ROOT: {"name": "root", "acronym": "root", "id_path": "997"},
    OUTER: {"name": "Outer area", "acronym": "OUT", "id_path": "997/40"},
    ON_LEFT: {"name": "Area of the low columns", "acronym": "LOW", "id_path": "997/10"},
    MIDLINE: {"name": "Midline area", "acronym": "MID", "id_path": "997/30"},
    ON_RIGHT: {"name": "Area of the high columns", "acronym": "HIGH", "id_path": "997/20"},
}
DEPTH, HEIGHT = 30, 20
SCALE = 4
# Columns of the brain, from its low edge: an outer area, an area one side alone has, the
# midline area, the area the other side alone has, the outer area again.
BANDS = (OUTER,) * 10 + (ON_LEFT,) * 10 + (MIDLINE,) * 10 + (ON_RIGHT,) * 10 + (OUTER,) * 10


def _atlas() -> ArrayAtlas:
    """A brain 50 columns wide, whose sides meet at column 25."""
    row = np.array(BANDS, dtype=np.uint32)
    annotation = np.broadcast_to(row, (DEPTH, HEIGHT, len(row))).copy()
    return ArrayAtlas((annotation > 0).astype(np.uint8) * 200, annotation, STRUCTURES)


def _alignment(**stated: Any) -> SliceAlignment:
    values: dict[str, Any] = {
        "section_name": "s1",
        "ap_position": 15.0,
        "x_angle": 0.0,
        "y_angle": 0.0,
        **stated,
    }
    return SliceAlignment(**values)


def _cell(column: float, row: float = 10.0) -> list[float]:
    """A box whose centre is at a place of the atlas slice, in pixels of the image."""
    x, y = column * SCALE, row * SCALE
    return [x - 1.0, y - 1.0, x + 1.0, y + 1.0]


def _counted(
    tmp_path: Path,
    atlas: ArrayAtlas,
    alignment: SliceAlignment,
    cells: list[list[float]],
    *,
    with_sides: bool = True,
    blank: int = 0,
    cerebrum: list[str] | None = None,
) -> list[dict[str, str]]:
    """Count cells on a section that is the atlas slice of an alignment, four times its size.

    The image has ``blank`` columns of the slice with no tissue on its left,
    so the section does not lie in its middle.
    """
    cut = slice_for_alignment(atlas, alignment, cerebrum)
    apart = np.pad(np.stack([cut.labels, cut.sides]), ((0, 0), (0, 0), (blank, 0)))
    height, width = (side * SCALE for side in apart.shape[1:])
    labels = resize_nearest_neighbor(apart[0], (width, height))
    sides = resize_nearest_neighbor(apart[1].astype(np.uint8), (width, height))
    if not with_sides:
        sides = None
    for folder in ("detections", "aligned"):
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
    found = [DetectionResult(cells, [0.9] * len(cells), width, height)]
    synthetic.write_detections(tmp_path / "detections", "s1", found)
    described = LabelDescription("array_atlas", None, width, height, alignment.hemisphere)
    (tmp_path / "aligned" / "Annotation_s1.tif").write_bytes(
        encode_label_file(labels, described, sides)
    )
    result = CountStep(BelljarConfig(), atlas_provider=atlas).run(
        NoProgress(),
        CountParams(
            predictions_dir=tmp_path / "detections",
            annotations_dir=tmp_path / "aligned",
            output_dir=tmp_path / "out",
            pixel_size_um=1.0,
        ),
    )
    assert result.success and result.warnings == []
    return synthetic.read_table(tmp_path / "out" / "count_results.csv")


def _of(rows: list[dict[str, str]], column: str) -> dict[tuple[str, str], int]:
    return {(row["acronym"], row["hemisphere"]): int(row[column]) for row in rows}


class TestHalfSections:
    @pytest.mark.parametrize(
        ("hemisphere", "kept", "other"), [("L", "left", "right"), ("R", "right", "left")]
    )
    def test_every_cell_and_all_area_of_a_half_are_on_the_side_of_the_image_it_keeps(
        self, tmp_path: Path, hemisphere: str, kept: str, other: str
    ) -> None:
        atlas = _atlas()
        half = atlas.hemisphere_annotation(hemisphere).shape[2]
        cells = [_cell(column + 0.5) for column in range(half)]

        rows = _counted(tmp_path, atlas, _alignment(hemisphere=hemisphere), cells)

        count, area = _of(rows, "count"), _of(rows, "area_px")
        assert {side for _, side in count} == {"left", "right"}
        assert all(number == 0 for (_, side), number in count.items() if side == other)
        assert all(number == 0 for (_, side), number in area.items() if side == other)
        assert count["root", kept] + count["outside", kept] == half
        assert area["root", kept] + area["outside", kept] == half * HEIGHT * SCALE * SCALE


class TestWholeSections:
    def test_cell_on_the_left_of_the_image_is_left_in_a_region_that_side_of_the_slice_has(
        self, tmp_path: Path
    ) -> None:
        cells = [_cell(15.5), _cell(16.5), _cell(38.5)]

        rows = _counted(tmp_path, _atlas(), _alignment(), cells)

        count, area = _of(rows, "count"), _of(rows, "area_px")
        assert (count["LOW", "left"], count["LOW", "right"]) == (2, 0)
        assert (count["HIGH", "left"], count["HIGH", "right"]) == (0, 1)
        assert area["LOW", "right"] == 0 and area["HIGH", "left"] == 0
        assert area["LOW", "left"] == area["HIGH", "right"] == 10 * HEIGHT * SCALE * SCALE


def test_structures_outside_the_region_of_a_section_hold_no_cell_and_no_area(
    tmp_path: Path,
) -> None:
    cells = [_cell(5.5), _cell(15.5), _cell(45.5)]
    partial = _alignment(region="NC")

    rows = _counted(tmp_path, _atlas(), partial, cells, cerebrum=[str(OUTER)])

    count, area = _of(rows, "count"), _of(rows, "area_px")
    assert not any(acronym == "OUT" for acronym, _ in count)
    assert count["LOW", "left"] == 1
    assert count["outside", "left"] + count["outside", "right"] == 2
    assert area["root", "left"] + area["root", "right"] == 30 * HEIGHT * SCALE * SCALE


def _found(
    a: list[list[float]],
    b: list[list[float]],
    method: ColocalizationMethod,
    threshold: float | None = None,
    pixel_size_um: float = 1.0,
) -> list[bool]:
    if threshold is None:
        threshold = COLOCALIZATION_THRESHOLDS.get(method)
    return colocalized(as_boxes(a), as_boxes(b), method, threshold, pixel_size_um).tolist()


def _iou(a: list[float], b: list[float]) -> float:
    """The overlap of two boxes over the area both cover, as earlier versions computed it."""
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0]) + 1) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1]) + 1
    )
    area_a = (a[2] - a[0] + 1) * (a[3] - a[1] + 1)
    area_b = (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
    return overlap / (area_a + area_b - overlap)


def _centre(box: list[float]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _holds(point: tuple[float, float], box: list[float]) -> bool:
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def test_shared_cells_are_those_of_comparing_every_cell_with_every_other() -> None:
    rng = np.random.default_rng(7)

    def boxes(number: int) -> list[list[float]]:
        corner = rng.uniform(0, 400, size=(number, 2))
        size = rng.uniform(1, 40, size=(number, 2))
        return np.hstack([corner, corner + size]).round(1).tolist()

    a, b = boxes(300), boxes(300)
    pixel_size_um = 0.5

    def expected(rule) -> list[bool]:
        return [any(rule(one, other) for other in b) for one in a]

    def near(one: list[float], other: list[float]) -> bool:
        (x, y), (u, v) = _centre(one), _centre(other)
        return float(np.hypot(x - u, y - v)) * pixel_size_um <= 10.0

    def in_box(one: list[float], other: list[float]) -> bool:
        return _holds(_centre(one), other) or _holds(_centre(other), one)

    assert _found(a, b, "centroid_distance", pixel_size_um=pixel_size_um) == expected(near)
    assert _found(a, b, "centroid_in_box") == expected(in_box)
    for threshold in (0.05, 0.3, 0.5, 0.9):
        assert _found(a, b, "iou", threshold=threshold) == expected(
            lambda one, other, threshold=threshold: _iou(one, other) > threshold
        )


def _touch(directory, names):
    directory.mkdir()
    for name in names:
        (directory / name).write_bytes(b"")
    return directory


def test_pair_section_files_returns_pairs_in_stem_order(tmp_path):
    stems = ["s05", "s01", "s03", "s02", "s04"]
    pred_dir = _touch(tmp_path / "pred", [f"{s}.json" for s in stems])
    ann_dir = _touch(tmp_path / "ann", [f"{s}.npy" for s in stems])

    pairs = pair_section_files(pred_dir, ann_dir)

    assert [stem for stem, _, _ in pairs] == ["s01", "s02", "s03", "s04", "s05"]
    assert [p.name for _, p, _ in pairs] == [f"s0{i}.json" for i in range(1, 6)]
    assert [a.name for _, _, a in pairs] == [f"s0{i}.npy" for i in range(1, 6)]


def test_pair_section_files_rejects_orphan_and_never_pairs_by_position(tmp_path):
    stems = ["s01", "s02", "s03", "s04", "s05"]
    pred_dir = _touch(tmp_path / "pred", [f"{s}.json" for s in stems + ["orphan"]])
    ann_dir = _touch(tmp_path / "ann", [f"{s}.npy" for s in stems])

    with pytest.raises(SectionPairingError) as excinfo:
        pair_section_files(pred_dir, ann_dir)

    assert "orphan" in str(excinfo.value)
    assert "s01" not in str(excinfo.value)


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
    result = _run(root, include_layers=True)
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
        assert _by_region(rows, 0, "count") == {
            "root": "13",
            "A": "7",
            "A1": "4",
            "A2": "2",
            "B": "6",
            "outside": "2",
        }
        assert _by_region(rows, 1, "count") == {
            "root": "4",
            "A": "3",
            "A1": "1",
            "A2": "2",
            "B": "1",
            "outside": "5",
        }


class TestLayoutOfEarlierVersions:
    def test_counts_and_stated_areas_are_summed_over_the_sections(
        self, earlier: Path, tmp_path: Path
    ) -> None:
        _collate(tmp_path, [earlier])

        rows = _collated(tmp_path)
        assert _by_region(rows, 0, "count") == {"A": "1", "A1": "3", "B": "6", "OLD": "5"}
        assert _by_region(rows, 1, "count") == {"A": "0", "A1": "1", "B": "1", "OLD": "0"}
        assert _by_region(rows, 0, "sections") == {"A": "1", "A1": "1", "B": "2", "OLD": "1"}
        areas = _by_region(rows, 0, "area_px")
        assert areas == {"A": "5000", "A1": "10000", "B": "9000", "OLD": "70"}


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
