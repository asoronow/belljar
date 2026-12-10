"""The plane between the two sides of an atlas, and the side of every pixel of a slice."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from belljar.atlas.section_slice import slice_for_alignment
from belljar.atlas.sides import mirror_plane, side_of_columns
from belljar.io.label_files import LEFT_SIDE, RIGHT_SIDE, UNKNOWN_SIDE
from belljar.types import SliceAlignment
from tests.atlas_source import ArrayAtlas

STRUCTURES = {
    label: {"name": f"structure {label}", "id_path": f"997/{label}"} for label in range(1, 60)
}


def _half(depth: int = 30, height: int = 20, width: int = 25) -> np.ndarray:
    return np.random.default_rng(0).integers(1, 50, (depth, height, width)).astype(np.uint32)


def _mirrored(left_margin: int = 0, right_margin: int = 0, middle: int = 0) -> np.ndarray:
    """A brain that is its own mirror image, with empty columns beside it."""
    half = _half()
    depth, height, _ = half.shape
    parts = [
        np.zeros((depth, height, left_margin), np.uint32),
        half,
        np.full((depth, height, middle), 55, np.uint32),
        half[:, :, ::-1],
        np.zeros((depth, height, right_margin), np.uint32),
    ]
    return np.concatenate(parts, axis=2)


def _atlas(annotation: np.ndarray) -> ArrayAtlas:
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


class TestMirrorPlane:
    @pytest.mark.parametrize(
        ("margins", "plane"),
        [((0, 0), 25.0), ((3, 0), 28.0), ((0, 3), 25.0), ((1, 0), 26.0), ((0, 1), 25.0)],
    )
    def test_plane_is_where_the_annotation_mirrors_onto_itself(
        self, margins: tuple[int, int], plane: float
    ) -> None:
        annotation = _mirrored(*margins)

        assert mirror_plane(annotation, (0, 29)) == plane

    def test_plane_runs_through_the_middle_of_a_column_of_a_brain_with_one_in_its_middle(
        self,
    ) -> None:
        assert mirror_plane(_mirrored(middle=1), (0, 29)) == 25.5

    def test_annotation_that_mirrors_onto_itself_nowhere_has_its_plane_in_the_middle(self) -> None:
        half = _half()
        named_apart = np.concatenate([half, half[:, :, ::-1] + 100], axis=2)
        one_side = np.concatenate([half, np.zeros_like(half)[:, :, :24]], axis=2)

        assert mirror_plane(named_apart, (0, 29)) == 25.0
        assert mirror_plane(one_side, (0, 29)) == 24.5

    def test_plane_is_found_once_for_an_atlas(self) -> None:
        atlas = _atlas(_mirrored(3, 0))

        assert atlas.mirror_plane == 28.0
        assert atlas.__dict__["mirror_plane"] == 28.0


class TestSideOfColumns:
    def test_columns_below_the_plane_are_left_and_a_column_it_runs_through_too(self) -> None:
        assert side_of_columns(5, 2.0).tolist() == [1, 1, 2, 2, 2]
        assert side_of_columns(5, 2.5).tolist() == [1, 1, 1, 2, 2]
        assert (LEFT_SIDE, RIGHT_SIDE, UNKNOWN_SIDE) == (1, 2, 0)

    def test_half_is_named_by_the_side_of_a_slice_its_columns_lie_on(self) -> None:
        atlas = _atlas(_mirrored(3, 0))

        assert atlas.hemisphere_sides("W").tolist() == [1] * 28 + [2] * 25
        assert atlas.hemisphere_sides("L").tolist() == [1] * 26
        assert atlas.hemisphere_sides("R").tolist() == [2] * 27
        assert atlas.hemisphere_annotation("L").shape[2] == 26
        np.testing.assert_array_equal(
            atlas.hemisphere_annotation("R"), atlas.annotation[:, :, 26:]
        )


class TestSidesOfASlice:
    @pytest.mark.parametrize("tilt_model", ["rotation", "linear"])
    def test_untilted_slice_has_the_side_of_each_column(self, tilt_model: str) -> None:
        atlas = _atlas(_mirrored(3, 0))

        cut = slice_for_alignment(atlas, _alignment(tilt_model=tilt_model))

        assert cut.sides.shape == cut.labels.shape and cut.sides.dtype == np.uint8
        assert (cut.sides[:, :28] == LEFT_SIDE).all() and (cut.sides[:, 28:] == RIGHT_SIDE).all()

    @pytest.mark.parametrize(("hemisphere", "side"), [("L", LEFT_SIDE), ("R", RIGHT_SIDE)])
    def test_slice_of_a_half_is_on_the_side_of_the_image_the_half_is_named_by(
        self, hemisphere: str, side: int
    ) -> None:
        atlas = _atlas(_mirrored())

        cut = slice_for_alignment(atlas, _alignment(hemisphere=hemisphere))

        assert cut.sides.shape == cut.labels.shape == (20, 25)
        assert (cut.sides == side).all()
        whole = slice_for_alignment(atlas, _alignment()).labels
        np.testing.assert_array_equal(
            cut.labels, whole[:, :25] if hemisphere == "L" else whole[:, 25:]
        )

    def test_slice_turned_in_its_plane_has_the_side_of_the_column_each_pixel_was_read_from(
        self,
    ) -> None:
        annotation = _mirrored()
        columns = np.broadcast_to(np.arange(1, 51, dtype=np.uint32), annotation.shape).copy()
        atlas = _atlas(columns)
        alignment = _alignment(z_angle=30.0)

        cut = slice_for_alignment(atlas, alignment)

        # The annotation holds the number of its column plus one, and the plane of an
        # annotation that mirrors nowhere is the middle.
        assert atlas.mirror_plane == 25.0
        np.testing.assert_array_equal(cut.sides == LEFT_SIDE, cut.labels <= 25)

    def test_pixel_a_linear_slice_reads_past_the_volume_has_no_side(self) -> None:
        atlas = _atlas(_mirrored())

        cut = slice_for_alignment(
            atlas, _alignment(ap_position=25.0, x_angle=45.0, tilt_model="linear")
        )

        assert (cut.sides[:, :5] == LEFT_SIDE).all()
        assert (cut.sides[:, 5:] == UNKNOWN_SIDE).all()
        assert not cut.labels[cut.sides == UNKNOWN_SIDE].any()

    def test_side_volume_takes_no_memory_of_the_size_of_the_atlas(self) -> None:
        atlas = _atlas(_mirrored())
        sides = atlas.hemisphere_sides("W")

        volume = np.broadcast_to(sides, atlas.annotation.shape)

        assert np.shares_memory(volume, sides) and volume.strides[:2] == (0, 0)
