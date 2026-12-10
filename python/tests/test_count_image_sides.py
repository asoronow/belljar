"""Counts by the side of the image, from an atlas slice through a label file to the table."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from belljar.atlas.section_slice import slice_for_alignment
from belljar.config import BelljarConfig
from belljar.io.label_files import LabelDescription, encode_label_file
from belljar.pipeline.count import CountStep
from belljar.pipeline.params import CountParams
from belljar.pipeline.progress import NoProgress
from belljar.registration.preprocessing import resize_nearest_neighbor
from belljar.types import DetectionResult, SliceAlignment
from tests import count_synthetic as synthetic
from tests.atlas_source import ArrayAtlas

if TYPE_CHECKING:
    from pathlib import Path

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
) -> list[dict[str, str]]:
    """Count cells on a section that is the atlas slice of an alignment, four times its size.

    The image has ``blank`` columns of the slice with no tissue on its left,
    so the section does not lie in its middle.
    """
    cut = slice_for_alignment(atlas, alignment)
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

    def test_half_on_the_right_holds_the_area_the_high_columns_alone_have(
        self, tmp_path: Path
    ) -> None:
        rows = _counted(tmp_path, _atlas(), _alignment(hemisphere="R"), [_cell(12.5)])

        count = _of(rows, "count")
        assert count["HIGH", "right"] == 1 and ("LOW", "right") not in count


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

    def test_midline_area_is_split_between_the_sides_as_the_plane_of_the_atlas_splits_it(
        self, tmp_path: Path
    ) -> None:
        cells = [_cell(column + 0.5) for column in range(20, 30)]

        rows = _counted(tmp_path, _atlas(), _alignment(), cells)

        count, area = _of(rows, "count"), _of(rows, "area_px")
        half = 5 * HEIGHT * SCALE * SCALE
        assert (area["MID", "left"], area["MID", "right"]) == (half, half)
        assert (count["MID", "left"], count["MID", "right"]) == (5, 5)
        assert area["OUT", "left"] == area["OUT", "right"] == 2 * half

    def test_midline_area_off_the_plane_is_split_in_proportion(self, tmp_path: Path) -> None:
        atlas = _atlas()
        annotation = atlas.annotation
        # Three columns of the midline area on the low side of the plane and seven on the high.
        annotation[:, :, 20:22], annotation[:, :, 30:32] = ON_LEFT, MIDLINE
        annotation[:, :, 48:50], annotation[:, :, 0:2] = OUTER, OUTER
        assert atlas.mirror_plane == 25.0

        rows = _counted(tmp_path, atlas, _alignment(), [])

        area = _of(rows, "area_px")
        assert area["MID", "left"] == 3 * HEIGHT * SCALE * SCALE
        assert area["MID", "right"] == 7 * HEIGHT * SCALE * SCALE

    def test_sides_of_every_region_add_up_to_the_region(self, tmp_path: Path) -> None:
        atlas = _atlas()
        cells = [_cell(column) for column in np.arange(0.5, 50, 1.5).tolist()]

        apart = _counted(tmp_path / "apart", atlas, _alignment(), cells)
        whole = _counted(tmp_path / "whole", atlas, _alignment(), cells, with_sides=False)

        assert {row["hemisphere"] for row in whole} == {"unknown"}
        for column in ("count", "area_px"):
            added: dict[str, int] = {}
            for (acronym, _), number in _of(apart, column).items():
                added[acronym] = added.get(acronym, 0) + number
            assert added == {acronym: number for (acronym, _), number in _of(whole, column).items()}


class TestTiltedCuts:
    """The sides meet where the plane of the atlas falls in the image, not in its middle."""

    @pytest.mark.parametrize(
        "tilted",
        [
            {"x_angle": 6.0, "y_angle": 8.0, "tilt_model": "linear"},
            {"x_angle": 4.0, "y_angle": 12.0, "tilt_model": "rotation"},
        ],
        ids=["linear", "rotation"],
    )
    def test_cell_between_the_middle_of_the_image_and_the_plane_of_the_atlas_is_on_its_side(
        self, tmp_path: Path, tilted: dict[str, Any]
    ) -> None:
        atlas, alignment, blank = _atlas(), _alignment(**tilted), 12
        row = slice_for_alignment(atlas, alignment).labels[10]
        midline = np.flatnonzero(row == MIDLINE)
        # The midline area lies evenly about the plane, which is where the sides meet.
        plane = blank + (midline[0] + midline[-1] + 1) / 2
        middle = (blank + row.size) / 2
        assert plane - middle >= 5
        between = [_cell(middle + 1.5), _cell(plane - 1.5)]

        rows = _counted(tmp_path, atlas, alignment, [*between, _cell(plane + 1.5)], blank=blank)

        count, area = _of(rows, "count"), _of(rows, "area_px")
        assert (count["root", "left"], count["root", "right"]) == (2, 1)
        # A tilted plane is read at the nearest voxel, which rounds a pixel or two to one side.
        assert area["MID", "left"] == pytest.approx(area["MID", "right"], rel=0.02)
        assert area["LOW", "right"] == 0 and area["HIGH", "left"] == 0
        assert area["LOW", "left"] == pytest.approx(area["HIGH", "right"], rel=0.02)
        assert area["LOW", "left"] > 0
