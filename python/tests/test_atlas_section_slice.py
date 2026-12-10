"""The atlas slice an alignment states: hemisphere, plane, stretch and region, in that order."""

from __future__ import annotations

import numpy as np
import pytest

from belljar.atlas.intensity import rescale_slice
from belljar.atlas.section_slice import HEMISPHERES, REGIONS, AtlasSlice, slice_for_alignment
from belljar.atlas.slicer import slice_atlas_and_annotation, slice_atlas_and_annotation_linear
from belljar.types import PositionAtlas, SliceAlignment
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


class TestLabelledPlanes:
    @staticmethod
    def _with_brain(planes: slice) -> ArrayAtlas:
        annotation = np.zeros(SHAPE, np.uint32)
        annotation[planes, 4:8, 4:8] = CEREBRUM
        return ArrayAtlas(np.zeros(SHAPE, np.uint8), annotation, STRUCTURES)

    def test_brain_lies_between_the_first_and_the_last_plane_that_hold_a_label(self) -> None:
        assert self._with_brain(slice(3, SHAPE[0] - 5)).labelled_planes == (3, SHAPE[0] - 6)

    def test_brain_that_fills_the_volume_ends_with_it(self, atlas: ArrayAtlas) -> None:
        assert atlas.labelled_planes == (0, SHAPE[0] - 1)

    def test_brain_of_one_plane_starts_and_ends_on_it(self) -> None:
        assert self._with_brain(slice(7, 8)).labelled_planes == (7, 7)

    def test_atlas_without_a_label_is_refused(self) -> None:
        with pytest.raises(ValueError, match="holds no label"):
            _ = self._with_brain(slice(0, 0)).labelled_planes

    def test_positions_are_counted_in_its_planes_between_the_ends_of_its_brain(self) -> None:
        atlas = self._with_brain(slice(3, SHAPE[0] - 5))

        assert atlas.positions == PositionAtlas("array_atlas", SHAPE[0], 3, SHAPE[0] - 6)

    @pytest.mark.parametrize(
        ("planes", "said"),
        [(slice(0, 0), "holds no label"), (slice(7, 8), "holds labels on plane 7 alone")],
        ids=["no label", "one plane"],
    )
    def test_atlas_without_a_length_of_brain_has_no_positions_and_is_named(
        self, planes: slice, said: str
    ) -> None:
        with pytest.raises(ValueError, match=f"the atlas array_atlas {said}"):
            _ = self._with_brain(planes).positions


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

    @pytest.mark.parametrize("tilt_model", ["rotation", "linear"])
    def test_slice_carries_the_size_of_a_pixel_of_its_atlas(
        self, atlas: ArrayAtlas, monkeypatch: pytest.MonkeyPatch, tilt_model: str
    ) -> None:
        assert slice_for_alignment(atlas, _alignment(tilt_model=tilt_model)).pixel_um == 10.0

        monkeypatch.setattr(ArrayAtlas, "resolution", property(lambda self: (20.0, 20.0, 20.0)))

        assert slice_for_alignment(atlas, _alignment(tilt_model=tilt_model)).pixel_um == 20.0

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
        assert HEMISPHERES == ("W", "L", "R")
        with pytest.raises(ValueError, match="s0 names the hemisphere 'X'.*W, L, R"):
            slice_for_alignment(atlas, _alignment(hemisphere="X"))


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


class TestSliceWithoutAtlas:
    """A position, a plane or a region that leaves nothing of the atlas in the slice."""

    @pytest.fixture(scope="class")
    def short_brain(self) -> ArrayAtlas:
        """An atlas whose first and last five planes are empty, brain stem alone before plane 10."""
        _, row, column = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1], 0 : SHAPE[2]]
        annotation = np.where(row < 12, CEREBRUM, BRAINSTEM).astype(np.uint32)
        annotation[:10][annotation[:10] == CEREBRUM] = BRAINSTEM
        annotation[:5] = 0
        annotation[-5:] = 0
        reference = np.where(annotation > 0, 60 + 4 * row + column, 0).astype(np.uint8)
        return ArrayAtlas(reference, annotation, STRUCTURES)

    @pytest.mark.parametrize("tilt_model", ["rotation", "linear"])
    @pytest.mark.parametrize("position", [float("nan"), float("inf"), float("-inf")])
    def test_position_that_is_not_a_finite_number_is_refused(
        self, atlas: ArrayAtlas, tilt_model: str, position: float
    ) -> None:
        with pytest.raises(ValueError, match=r"of s0 .* from 0 to 39 is not a finite number"):
            slice_for_alignment(atlas, _alignment(ap_position=position, tilt_model=tilt_model))

    @pytest.mark.parametrize("tilt_model", ["rotation", "linear"])
    def test_angle_that_is_not_a_finite_number_is_refused(
        self, atlas: ArrayAtlas, tilt_model: str
    ) -> None:
        with pytest.raises(ValueError, match="angles .* of s0 are not finite numbers"):
            slice_for_alignment(atlas, _alignment(y_angle=float("nan"), tilt_model=tilt_model))

    @pytest.mark.parametrize("position", [-1.0, -0.4, 39.4, 40.0, 5000.0])
    def test_position_outside_the_atlas_is_refused_in_the_rotation_model(
        self, atlas: ArrayAtlas, position: float
    ) -> None:
        assert atlas.ap_range == (0, 39)
        named = rf"the position {position} of s0 in an atlas whose planes run from 0 to 39"

        with pytest.raises(ValueError, match=f"{named} lies outside the atlas"):
            slice_for_alignment(atlas, _alignment(ap_position=position))

    @pytest.mark.parametrize("position", [0.0, 39.0])
    def test_first_and_last_plane_of_the_atlas_are_cut(
        self, atlas: ArrayAtlas, position: float
    ) -> None:
        flat = _alignment(ap_position=position, x_angle=0.0, y_angle=0.0)

        cut = slice_for_alignment(atlas, flat)

        np.testing.assert_array_equal(cut.labels, atlas.annotation[int(position)])

    @pytest.mark.parametrize("position", [-3.0, 45.0])
    def test_plane_outside_the_atlas_is_refused_in_the_linear_model(
        self, atlas: ArrayAtlas, position: float
    ) -> None:
        flat = _alignment(ap_position=position, x_angle=0.0, y_angle=0.0, tilt_model="linear")
        named = rf"the position {position} of s0 in an atlas whose planes run from 0 to 39"

        with pytest.raises(ValueError, match=f"{named}, .* linear tilt model, .* misses the brain"):
            slice_for_alignment(atlas, flat)

    def test_position_before_the_atlas_whose_tilt_reaches_into_it_is_cut_in_the_linear_model(
        self, atlas: ArrayAtlas
    ) -> None:
        # The position is that of the first row, and the plane gains half a plane per row.
        tilted = _alignment(ap_position=-2.0, x_angle=0.0, y_angle=26.565, tilt_model="linear")

        cut = slice_for_alignment(atlas, tilted)

        assert not cut.labels[:4].any() and cut.labels[4:].any()

    @pytest.mark.parametrize("tilt_model", ["rotation", "linear"])
    def test_plane_that_misses_the_brain_is_refused(
        self, short_brain: ArrayAtlas, tilt_model: str
    ) -> None:
        empty = _alignment(ap_position=2.0, x_angle=0.0, y_angle=0.0, tilt_model=tilt_model)
        in_the_brain = _alignment(ap_position=20.0, x_angle=0.0, y_angle=0.0, tilt_model=tilt_model)

        with pytest.raises(
            ValueError,
            match=rf"position 2.0 of s0 .* from 0 to 39, .* {tilt_model} tilt model, .* misses",
        ):
            slice_for_alignment(short_brain, empty)
        assert slice_for_alignment(short_brain, in_the_brain).labels.any()

    @pytest.mark.parametrize("tilt_model", ["rotation", "linear"])
    def test_region_the_plane_does_not_cross_is_refused(
        self, short_brain: ArrayAtlas, tilt_model: str
    ) -> None:
        flat = {"ap_position": 7.0, "x_angle": 0.0, "y_angle": 0.0, "tilt_model": tilt_model}

        with pytest.raises(
            ValueError, match=r"position 7.0 of s0 .* no structure of the region 'C'"
        ):
            slice_for_alignment(short_brain, _alignment(**flat, region="C"), CEREBRUM_PARENTS)
        brain_stem = slice_for_alignment(
            short_brain, _alignment(**flat, region="NC"), CEREBRUM_PARENTS
        )
        assert set(np.unique(brain_stem.labels)) == {BRAINSTEM}
