"""Cutting the atlas: both tilt models, and the slice, sides and paint an alignment states."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from belljar.atlas.intensity import rescale_slice
from belljar.atlas.painted_reference import paint_reference
from belljar.atlas.section_slice import AtlasSlice, slice_for_alignment
from belljar.atlas.sides import mirror_plane
from belljar.atlas.slicer import (
    slice_3d_volume,
    slice_3d_volume_linear,
    slice_atlas_and_annotation,
    slice_atlas_and_annotation_linear,
)
from belljar.io.label_files import LEFT_SIDE, RIGHT_SIDE
from belljar.types import SliceAlignment
from tests.atlas_source import ArrayAtlas

SHAPE = (40, 30, 20)
CEREBRUM, BRAINSTEM = 600, 700
STRUCTURES = {
    CEREBRUM: {"name": "Cerebrum part", "id_path": "997/567/600"},
    BRAINSTEM: {"name": "Brain stem part", "id_path": "997/343/700"},
}
CEREBRUM_PARENTS = ["567"]
SIDE_STRUCTURES = {
    label: {"name": f"structure {label}", "id_path": f"997/{label}"} for label in range(1, 60)
}
TUBEROMAMMILLARY, PARAFLOCCULUS = 1, 1025


@pytest.fixture(scope="module")
def atlas() -> ArrayAtlas:
    """An atlas whose grey levels rise with depth, row and column, cerebrum above brain stem."""
    depth, row, column = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1], 0 : SHAPE[2]]
    reference = (20 + 3 * depth + 2 * row + column).astype(np.uint8)
    annotation = np.where(row < 12 + depth // 4, CEREBRUM, BRAINSTEM).astype(np.uint32)
    annotation[:, :, 0] = 0
    reference[annotation == 0] = 0
    return ArrayAtlas(reference, annotation, STRUCTURES)


def _alignment(**changes: object) -> SliceAlignment:
    values: dict[str, object] = {
        "section_name": "s0",
        "ap_position": 14.0,
        "x_angle": 3.0,
        "y_angle": -2.0,
        **changes,
    }
    return SliceAlignment(**values)  # type: ignore[arg-type]


def _flat(**changes: object) -> SliceAlignment:
    return _alignment(**{"ap_position": 15.0, "x_angle": 0.0, "y_angle": 0.0, **changes})


def _addressed_volume() -> np.ndarray:
    """A volume in which every voxel holds its own depth, row and column."""
    depth, row, column = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1], 0 : SHAPE[2]]
    return (depth * 10_000 + row * 100 + column).astype(np.uint32)


def _as_the_desktop_app_samples(
    volume: np.ndarray, z_position: float, x_angle: float, y_angle: float
) -> np.ndarray:
    x, y = np.meshgrid(np.arange(volume.shape[2]), np.arange(volume.shape[1]))
    z = (z_position + x * np.tan(np.deg2rad(x_angle)) + y * np.tan(np.deg2rad(y_angle))).astype(
        np.float32
    )
    return map_coordinates(volume, np.array([z, y, x]), order=0)


def _mirrored(left_margin: int = 0, right_margin: int = 0) -> np.ndarray:
    """A brain that is its own mirror image, with empty columns beside it."""
    half = np.random.default_rng(0).integers(1, 50, (30, 20, 25)).astype(np.uint32)
    parts = [
        np.zeros((30, 20, left_margin), np.uint32),
        half,
        half[:, :, ::-1],
        np.zeros((30, 20, right_margin), np.uint32),
    ]
    return np.concatenate(parts, axis=2)


def _side_atlas(annotation: np.ndarray) -> ArrayAtlas:
    return ArrayAtlas((annotation > 0).astype(np.uint8) * 200, annotation, SIDE_STRUCTURES)


class TestSlicer:
    def test_zero_angles_returns_flat_slice(self, synthetic_atlas: np.ndarray) -> None:
        """With no rotation, the slice should be a clean axial cut."""
        for z_pos in [10, 50, 90]:
            result = slice_3d_volume(synthetic_atlas, z_pos, 0, 0, 0, order=0)
            expected = synthetic_atlas[z_pos]
            np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        ("position", "x_angle", "y_angle"),
        [(12, 0.0, 0.0), (20, -0.24, -2.03), (7.3, 11.0, -6.5)],
    )
    def test_linear_slice_is_what_the_desktop_app_samples(
        self, position: float, x_angle: float, y_angle: float
    ) -> None:
        volume = _addressed_volume() + 1

        tilted = slice_3d_volume_linear(volume, position, x_angle, y_angle)

        np.testing.assert_array_equal(
            tilted, _as_the_desktop_app_samples(volume, position, x_angle, y_angle)
        )

    @pytest.mark.parametrize(("x_angle", "y_angle"), [(0.0, 0.0), (6.0, -4.0)])
    def test_rotation_model_carries_ids_above_two_to_the_24th_exactly(
        self, x_angle: float, y_angle: float
    ) -> None:
        ids = (2**24 + 1, 2**24 + 2, 2**24 + 3, 484682520, 2**32 - 1)
        annotation = np.zeros(SHAPE, np.uint32)
        band = np.arange(SHAPE[1]) * len(ids) // SHAPE[1]
        for plane in range(SHAPE[0]):
            annotation[plane] = np.roll(np.array(ids, dtype=np.uint32), plane)[band][:, np.newaxis]
        atlas = np.full(SHAPE, 100, np.uint8)

        _, sliced = slice_atlas_and_annotation(atlas, annotation, 20, x_angle, y_angle, 2.0)

        assert sliced.dtype == np.uint32
        assert set(np.unique(sliced)) == set(ids)
        if x_angle == 0.0 and y_angle == 0.0:
            np.testing.assert_array_equal(
                slice_3d_volume(annotation, 20, order=0), annotation[20]
            )


class TestSliceForAlignment:
    def test_alignment_in_the_rotation_model_is_cut_by_the_rotation_slicer(
        self, atlas: ArrayAtlas
    ) -> None:
        cut = slice_for_alignment(atlas, _alignment(z_angle=1.5))

        reference, labels = slice_atlas_and_annotation(
            atlas.reference, atlas.annotation, 14, 3.0, -2.0, 1.5
        )
        assert isinstance(cut, AtlasSlice)
        np.testing.assert_array_equal(cut.reference, rescale_slice(reference))
        np.testing.assert_array_equal(cut.labels, labels)
        assert cut.reference.dtype == np.uint8 and cut.labels.dtype == np.uint32

    def test_alignment_in_the_linear_model_is_cut_by_the_linear_slicer(
        self, atlas: ArrayAtlas
    ) -> None:
        cut = slice_for_alignment(atlas, _alignment(ap_position=14.3, tilt_model="linear"))

        reference, labels = slice_atlas_and_annotation_linear(
            atlas.reference, atlas.annotation, 14.3, 3.0, -2.0
        )
        np.testing.assert_array_equal(cut.reference, rescale_slice(reference))
        np.testing.assert_array_equal(cut.labels, labels)
        assert cut.reference.dtype == np.uint8 and cut.labels.dtype == np.uint32

    @pytest.mark.parametrize("tilt_model", ["rotation", "linear"])
    def test_left_hemisphere_is_cut_from_the_left_half_of_the_volumes(
        self, atlas: ArrayAtlas, tilt_model: str
    ) -> None:
        left = slice_for_alignment(atlas, _alignment(hemisphere="L", tilt_model=tilt_model))
        whole = slice_for_alignment(atlas, _alignment(hemisphere="W", tilt_model=tilt_model))

        half = ArrayAtlas(atlas.reference[:, :, :10], atlas.annotation[:, :, :10], STRUCTURES)
        of_the_half = slice_for_alignment(half, _alignment(tilt_model=tilt_model))
        assert whole.labels.shape == SHAPE[1:]
        assert left.labels.shape == (SHAPE[1], SHAPE[2] // 2)
        np.testing.assert_array_equal(left.labels, of_the_half.labels)
        np.testing.assert_array_equal(left.reference, of_the_half.reference)

    @pytest.mark.parametrize(
        ("region", "kept", "erased"), [("C", CEREBRUM, BRAINSTEM), ("NC", BRAINSTEM, CEREBRUM)]
    )
    @pytest.mark.parametrize("tilt_model", ["rotation", "linear"])
    def test_region_keeps_its_structures_and_erases_the_others(
        self, atlas: ArrayAtlas, tilt_model: str, region: str, kept: int, erased: int
    ) -> None:
        everything = slice_for_alignment(atlas, _alignment(tilt_model=tilt_model))

        cut = slice_for_alignment(
            atlas, _alignment(tilt_model=tilt_model, region=region), CEREBRUM_PARENTS
        )

        inside, outside = everything.labels == kept, everything.labels == erased
        assert inside.any() and outside.any()
        np.testing.assert_array_equal(cut.labels, np.where(inside, kept, 0))
        np.testing.assert_array_equal(cut.reference[inside], everything.reference[inside])
        assert everything.reference[outside].any() and not cut.reference[outside].any()
        assert cut.reference.dtype == np.uint8 and cut.labels.dtype == np.uint32

    def test_region_of_a_half_is_that_half_of_the_region(self, atlas: ArrayAtlas) -> None:
        whole = slice_for_alignment(atlas, _flat(region="NC"), CEREBRUM_PARENTS)

        right = slice_for_alignment(atlas, _flat(region="NC", hemisphere="R"), CEREBRUM_PARENTS)

        assert right.labels.any()
        np.testing.assert_array_equal(right.labels, whole.labels[:, SHAPE[2] // 2 :])

    @pytest.mark.parametrize("position", [-1.0, 40.0])
    def test_position_outside_the_atlas_is_refused_in_the_rotation_model(
        self, atlas: ArrayAtlas, position: float
    ) -> None:
        assert atlas.ap_range == (0, 39)
        named = rf"the position {position} of s0 in an atlas whose planes run from 0 to 39"

        with pytest.raises(ValueError, match=f"{named} lies outside the atlas"):
            slice_for_alignment(atlas, _alignment(ap_position=position))

    @pytest.mark.parametrize("tilt_model", ["rotation", "linear"])
    def test_reference_slice_is_painted_from_the_labels_and_stretched(
        self, tilt_model: str
    ) -> None:
        annotation = np.zeros((12, 30, 570), dtype=np.uint32)
        annotation[:, 4:26, 2:142] = TUBEROMAMMILLARY
        annotation[:, 4:26, 142:285] = PARAFLOCCULUS
        annotation[:, :, 285:] = annotation[:, :, :285][:, :, ::-1]
        structures = {
            TUBEROMAMMILLARY: {"name": "One", "id_path": "997/567/1"},
            PARAFLOCCULUS: {"name": "Other", "id_path": "997/343/1025"},
        }
        atlas = ArrayAtlas(
            np.zeros(annotation.shape, np.uint8), annotation, structures, reference_name="painted"
        )

        cut = slice_for_alignment(atlas, _flat(ap_position=5.0, tilt_model=tilt_model))

        np.testing.assert_array_equal(cut.labels, atlas.annotation[5])
        painted = paint_reference(cut.labels, atlas.structure_map, cut.pixel_um)
        np.testing.assert_array_equal(cut.reference, rescale_slice(painted))
        assert cut.reference.dtype == np.uint8
        assert (cut.reference[cut.labels == 0] == 0).all()
        assert len(np.unique(cut.reference[cut.labels > 0])) > 2


class TestSides:
    @pytest.mark.parametrize(
        ("margins", "plane"), [((0, 0), 25.0), ((3, 0), 28.0), ((0, 3), 25.0)]
    )
    def test_plane_is_where_the_annotation_mirrors_onto_itself(
        self, margins: tuple[int, int], plane: float
    ) -> None:
        annotation = _mirrored(*margins)

        assert mirror_plane(annotation, (0, 29)) == plane

    def test_half_is_named_by_the_side_of_a_slice_its_columns_lie_on(self) -> None:
        atlas = _side_atlas(_mirrored(3, 0))

        assert atlas.hemisphere_sides("W").tolist() == [1] * 28 + [2] * 25
        assert atlas.hemisphere_sides("L").tolist() == [1] * 26
        assert atlas.hemisphere_sides("R").tolist() == [2] * 27
        assert atlas.hemisphere_annotation("L").shape[2] == 26
        np.testing.assert_array_equal(
            atlas.hemisphere_annotation("R"), atlas.annotation[:, :, 26:]
        )

    @pytest.mark.parametrize("tilt_model", ["rotation", "linear"])
    def test_untilted_slice_has_the_side_of_each_column(self, tilt_model: str) -> None:
        atlas = _side_atlas(_mirrored(3, 0))

        cut = slice_for_alignment(atlas, _flat(tilt_model=tilt_model))

        assert cut.sides.shape == cut.labels.shape and cut.sides.dtype == np.uint8
        assert (cut.sides[:, :28] == LEFT_SIDE).all() and (cut.sides[:, 28:] == RIGHT_SIDE).all()
