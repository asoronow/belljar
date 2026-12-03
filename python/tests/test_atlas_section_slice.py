"""The atlas slice an alignment states: hemisphere, plane, stretch and region, in that order."""

from __future__ import annotations

import numpy as np
import pytest

from belljar.atlas.intensity import rescale_slice
from belljar.atlas.section_slice import HEMISPHERES, REGIONS, AtlasSlice, slice_for_alignment
from belljar.atlas.slicer import slice_atlas_and_annotation, slice_atlas_and_annotation_linear
from belljar.types import SliceAlignment
from tests.atlas_source import ArrayAtlas

SHAPE = (40, 30, 20)
CEREBRUM, BRAINSTEM = 600, 700
STRUCTURES = {
    CEREBRUM: {"name": "Cerebrum part", "id_path": "997/567/600"},
    BRAINSTEM: {"name": "Brain stem part", "id_path": "997/343/700"},
}
CEREBRUM_PARENTS = ["567"]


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


class TestPlane:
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

    def test_position_in_the_rotation_model_is_rounded_to_a_whole_plane(
        self, atlas: ArrayAtlas
    ) -> None:
        rounded = slice_for_alignment(atlas, _alignment(ap_position=13.6))

        at_the_plane = slice_for_alignment(atlas, _alignment(ap_position=14.0))
        np.testing.assert_array_equal(rounded.labels, at_the_plane.labels)
        np.testing.assert_array_equal(rounded.reference, at_the_plane.reference)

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

    def test_same_numbers_are_another_slice_in_each_model(self, atlas: ArrayAtlas) -> None:
        rotation = slice_for_alignment(atlas, _alignment(x_angle=8.0, y_angle=6.0))
        linear = slice_for_alignment(
            atlas, _alignment(x_angle=8.0, y_angle=6.0, tilt_model="linear")
        )

        assert (rotation.labels != linear.labels).any()

    def test_in_plane_rotation_is_refused_in_the_linear_model(self, atlas: ArrayAtlas) -> None:
        with pytest.raises(ValueError, match="s0.*linear tilt model.*z_angle of 2.0"):
            slice_for_alignment(atlas, _alignment(tilt_model="linear", z_angle=2.0))

    def test_unknown_tilt_model_is_refused(self, atlas: ArrayAtlas) -> None:
        with pytest.raises(ValueError, match="s0 names the tilt model 'sheared'"):
            slice_for_alignment(atlas, _alignment(tilt_model="sheared"))


class TestHemisphere:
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

    def test_unknown_hemisphere_is_refused(self, atlas: ArrayAtlas) -> None:
        assert HEMISPHERES == ("W", "L")
        with pytest.raises(ValueError, match="s0 names the hemisphere 'R'.*W, L"):
            slice_for_alignment(atlas, _alignment(hemisphere="R"))


class TestRegion:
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

    def test_reference_is_stretched_by_the_whole_slice_before_the_region_is_cut_out(
        self, atlas: ArrayAtlas
    ) -> None:
        everything = slice_for_alignment(atlas, _alignment(tilt_model="linear"))

        cut = slice_for_alignment(
            atlas, _alignment(tilt_model="linear", region="C"), CEREBRUM_PARENTS
        )

        inside = cut.labels > 0
        np.testing.assert_array_equal(cut.reference[inside], everything.reference[inside])
        unstretched, _ = slice_atlas_and_annotation_linear(
            atlas.reference, atlas.annotation, 14.0, 3.0, -2.0
        )
        stretched_after = rescale_slice(np.where(inside, unstretched, 0))
        assert (stretched_after[inside] != cut.reference[inside]).any()

    def test_cerebrum_is_the_default_one_when_no_parents_are_given(self) -> None:
        _, row, column = np.mgrid[0:6, 0:8, 0:8]
        annotation = np.where(row < 4, CEREBRUM, BRAINSTEM).astype(np.uint32)
        reference = (40 + 20 * row + column).astype(np.uint8)
        atlas = ArrayAtlas(reference, annotation, STRUCTURES)

        cut = slice_for_alignment(
            atlas, _alignment(ap_position=3, x_angle=0, y_angle=0, region="C")
        )

        assert (cut.labels[:4] == CEREBRUM).all() and not cut.labels[4:].any()

    def test_unknown_region_is_refused(self, atlas: ArrayAtlas) -> None:
        assert REGIONS == ("A", "C", "NC")
        with pytest.raises(ValueError, match="s0 names the region 'X'.*A, C, NC"):
            slice_for_alignment(atlas, _alignment(region="X"))
