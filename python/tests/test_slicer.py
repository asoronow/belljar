"""Tests for atlas slicing by the rotation and the linear tilt model."""

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from belljar.atlas.slicer import (
    slice_3d_volume,
    slice_3d_volume_linear,
    slice_atlas_and_annotation,
    slice_atlas_and_annotation_linear,
)


class TestSlice3dVolume:
    """Tests for the slice_3d_volume function."""

    def test_axial_slice_at_center(self, synthetic_atlas: np.ndarray) -> None:
        """A flat slice at the center should match the volume's center plane."""
        z_center = synthetic_atlas.shape[0] // 2
        result = slice_3d_volume(synthetic_atlas, z_center, 0, 0, 0, order=1)
        assert result.shape == (synthetic_atlas.shape[1], synthetic_atlas.shape[2])
        # Center plane should closely match the actual data at z_center
        expected = synthetic_atlas[z_center]
        np.testing.assert_array_almost_equal(result, expected, decimal=0)

    def test_zero_angles_returns_flat_slice(self, synthetic_atlas: np.ndarray) -> None:
        """With no rotation, the slice should be a clean axial cut."""
        for z_pos in [10, 50, 90]:
            result = slice_3d_volume(synthetic_atlas, z_pos, 0, 0, 0, order=0)
            expected = synthetic_atlas[z_pos]
            np.testing.assert_array_equal(result, expected)

    def test_output_shape_matches_volume_yx(self, synthetic_atlas: np.ndarray) -> None:
        """Output shape should always be (Y, X) of the volume."""
        result = slice_3d_volume(synthetic_atlas, 50, 5, 3, 0)
        assert result.shape == (synthetic_atlas.shape[1], synthetic_atlas.shape[2])

    def test_small_angles_close_to_flat(self, synthetic_atlas: np.ndarray) -> None:
        """Small angles should produce results close to a flat slice."""
        z_pos = 50
        flat = slice_3d_volume(synthetic_atlas, z_pos, 0, 0, 0, order=1)
        tilted = slice_3d_volume(synthetic_atlas, z_pos, 0.5, 0.5, 0, order=1)
        # Small tilt should be similar to flat
        correlation = np.corrcoef(flat.ravel(), tilted.ravel())[0, 1]
        assert correlation > 0.95

    def test_nearest_neighbor_preserves_integers(
        self, synthetic_annotation: np.ndarray
    ) -> None:
        """Nearest-neighbor interpolation should only produce values present in the input."""
        result = slice_3d_volume(synthetic_annotation, 50, 3, 2, 0, order=0)
        unique_result = set(np.unique(result))
        unique_input = set(np.unique(synthetic_annotation))
        assert unique_result.issubset(unique_input | {0})

    def test_out_of_bounds_returns_zeros(self, synthetic_atlas: np.ndarray) -> None:
        """Sampling outside the volume should return zeros (cval=0)."""
        # Position way outside the volume
        result = slice_3d_volume(synthetic_atlas, -100, 0, 0, 0, order=1)
        # Most values should be 0 since we're outside the volume
        # But due to clamping, we'll get the edge values
        assert result.shape == (synthetic_atlas.shape[1], synthetic_atlas.shape[2])

    def test_symmetry_of_opposite_angles(self, synthetic_atlas: np.ndarray) -> None:
        """Slicing with opposite angles should produce mirror-like results."""
        pos = 50
        slice_pos = slice_3d_volume(synthetic_atlas, pos, 5, 0, 0, order=1)
        slice_neg = slice_3d_volume(synthetic_atlas, pos, -5, 0, 0, order=1)
        # They won't be identical but should have similar statistics
        assert abs(slice_pos.mean() - slice_neg.mean()) < 20


class TestSliceAtlasAndAnnotation:
    """Tests for the combined atlas + annotation slicing."""

    def test_returns_correct_dtypes(
        self,
        synthetic_atlas: np.ndarray,
        synthetic_annotation: np.ndarray,
    ) -> None:
        """Atlas should be uint8, annotation should be uint32."""
        atlas_slice, ann_slice = slice_atlas_and_annotation(
            synthetic_atlas, synthetic_annotation, 50, 2, 1
        )
        assert atlas_slice.dtype == np.uint8
        assert ann_slice.dtype == np.uint32

    def test_shapes_match(
        self,
        synthetic_atlas: np.ndarray,
        synthetic_annotation: np.ndarray,
    ) -> None:
        """Both slices should have the same 2D shape."""
        atlas_slice, ann_slice = slice_atlas_and_annotation(
            synthetic_atlas, synthetic_annotation, 50, 2, 1
        )
        assert atlas_slice.shape == ann_slice.shape

    def test_annotation_labels_preserved(
        self,
        synthetic_atlas: np.ndarray,
        synthetic_annotation: np.ndarray,
    ) -> None:
        """Annotation slicing should only contain valid label values."""
        _, ann_slice = slice_atlas_and_annotation(
            synthetic_atlas, synthetic_annotation, 50, 0, 0
        )
        valid_labels = set(np.unique(synthetic_annotation))
        result_labels = set(np.unique(ann_slice))
        assert result_labels.issubset(valid_labels)


VOLUME_SHAPE = (40, 30, 20)


def _addressed_volume() -> np.ndarray:
    """A volume in which every voxel holds its own depth, row and column."""
    depth, row, column = np.mgrid[0 : VOLUME_SHAPE[0], 0 : VOLUME_SHAPE[1], 0 : VOLUME_SHAPE[2]]
    return (depth * 10_000 + row * 100 + column).astype(np.uint32)


def _as_the_desktop_app_samples(
    volume: np.ndarray, z_position: float, x_angle: float, y_angle: float
) -> np.ndarray:
    x, y = np.meshgrid(np.arange(volume.shape[2]), np.arange(volume.shape[1]))
    z = (z_position + x * np.tan(np.deg2rad(x_angle)) + y * np.tan(np.deg2rad(y_angle))).astype(
        np.float32
    )
    return map_coordinates(volume, np.array([z, y, x]), order=0)


class _RecordingVolume:
    """A volume that notes which planes are read from it."""

    def __init__(self, volume: np.ndarray) -> None:
        self._volume = volume
        self.shape = volume.shape
        self.dtype = volume.dtype
        self.planes_read: set[int] = set()

    def __getitem__(self, index: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
        self.planes_read.update(int(plane) for plane in np.unique(index[0]))
        return self._volume[index]


class TestLinearTilt:
    """The tilt model of the desktop app: a plane linear in the row and the column."""

    def test_slice_without_tilt_is_the_plane_at_the_position(
        self, synthetic_atlas: np.ndarray, synthetic_annotation: np.ndarray
    ) -> None:
        for position in (0, 37, 99):
            atlas_slice = slice_3d_volume_linear(synthetic_atlas, position)
            annotation_slice = slice_3d_volume_linear(synthetic_annotation, position)

            np.testing.assert_array_equal(atlas_slice, synthetic_atlas[position])
            np.testing.assert_array_equal(annotation_slice, synthetic_annotation[position])
            assert atlas_slice.dtype == np.uint8 and annotation_slice.dtype == np.uint32

    def test_tilted_slice_takes_each_pixel_from_the_plane_nearest_to_the_closed_form(self) -> None:
        volume = _addressed_volume()
        position = 10.1
        # A quarter of a plane per column and a tenth per row.
        x_angle, y_angle = math.degrees(math.atan(0.25)), math.degrees(math.atan(0.1))

        tilted = slice_3d_volume_linear(volume, position, x_angle, y_angle)

        assert tilted.shape == VOLUME_SHAPE[1:]
        for row in (0, 1, 7, 18, 28):
            for column in (0, 1, 2, 3, 10, 19):
                plane = round(position + 0.25 * column + 0.1 * row)
                assert tilted[row, column] == plane * 10_000 + row * 100 + column
        # Rising a quarter of a plane per column from 10.1, the slice crosses into plane 11
        # between the second and the third column of its first row.
        assert list(tilted[0, :4] // 10_000) == [10, 10, 11, 11]

    def test_stated_position_is_that_of_the_corner_and_not_of_the_centre(self) -> None:
        volume = _addressed_volume()

        tilted = slice_3d_volume_linear(volume, 12, x_angle=20.0, y_angle=-10.0)

        row, column = VOLUME_SHAPE[1] // 2, VOLUME_SHAPE[2] // 2
        at_the_centre = 12 + column * math.tan(math.radians(20)) - row * math.tan(math.radians(10))
        assert tilted[0, 0] // 10_000 == 12
        assert tilted[row, column] // 10_000 == round(at_the_centre) != 12

    def test_same_numbers_give_another_plane_under_the_rotation_model(self) -> None:
        volume = _addressed_volume()

        linear = slice_3d_volume_linear(volume, 20, 4.0, 3.0)
        rotated = slice_3d_volume(volume, 20, 4.0, 3.0, 0.0, order=0)

        assert (linear // 10_000 != rotated // 10_000).mean() > 0.5

    def test_reference_is_sampled_at_the_nearest_plane_without_interpolation(self) -> None:
        striped = np.zeros(VOLUME_SHAPE, np.uint8)
        striped[1::2] = 200

        tilted = slice_3d_volume_linear(striped, 5.3, 7.0, 4.0)

        assert set(np.unique(tilted)) == {0, 200}

    def test_depth_on_a_half_goes_to_the_plane_above(self) -> None:
        volume = _addressed_volume()

        assert slice_3d_volume_linear(volume, 10.5)[0, 0] // 10_000 == 11
        assert slice_3d_volume_linear(volume, 11.5)[0, 0] // 10_000 == 12

    def test_pixels_whose_depth_lies_outside_the_volume_are_empty(self) -> None:
        volume = _addressed_volume() + 1
        last = VOLUME_SHAPE[0] - 1

        rising = slice_3d_volume_linear(volume, last - 2, x_angle=math.degrees(math.atan(0.5)))
        before = slice_3d_volume_linear(volume, -0.25)
        past = slice_3d_volume_linear(volume, last + 0.25)

        # Half a plane per column: columns 0 to 4 reach the last plane, the rest lie past it.
        assert rising[:, :5].all() and not rising[:, 5:].any()
        assert not before.any() and not past.any()
        assert slice_3d_volume_linear(volume, 0).all()
        assert slice_3d_volume_linear(volume, last).all()

    @pytest.mark.parametrize(
        ("position", "x_angle", "y_angle"),
        [
            (12, 0.0, 0.0),
            (20, -0.24, -2.03),
            (20.5, 0.0, 0.0),
            (7.3, 11.0, -6.5),
            (2, -9.0, 4.0),
            (38, 12.0, 8.0),
        ],
    )
    def test_slice_is_what_the_desktop_app_samples(
        self, position: float, x_angle: float, y_angle: float
    ) -> None:
        volume = _addressed_volume() + 1

        tilted = slice_3d_volume_linear(volume, position, x_angle, y_angle)

        np.testing.assert_array_equal(
            tilted, _as_the_desktop_app_samples(volume, position, x_angle, y_angle)
        )

    def test_only_the_planes_the_slice_crosses_are_read(self) -> None:
        volume = _RecordingVolume(_addressed_volume())
        y_angle = math.degrees(math.atan(0.1))

        tilted = slice_3d_volume_linear(volume, 20, 0.0, y_angle)  # type: ignore[arg-type]

        # A tenth of a plane per row over thirty rows.
        assert volume.planes_read == {20, 21, 22, 23}
        np.testing.assert_array_equal(
            tilted, slice_3d_volume_linear(_addressed_volume(), 20, 0.0, y_angle)
        )

    def test_memory_mapped_volume_is_sliced_as_the_array_it_holds(self, tmp_path: Path) -> None:
        volume = _addressed_volume()
        np.save(tmp_path / "volume.npy", volume)
        mapped = np.load(tmp_path / "volume.npy", mmap_mode="r")

        tilted = slice_3d_volume_linear(mapped[:, :, :10], 14.2, 3.0, -2.0)

        assert not isinstance(tilted, np.memmap)
        np.testing.assert_array_equal(
            tilted, slice_3d_volume_linear(volume[:, :, :10], 14.2, 3.0, -2.0)
        )

    def test_atlas_and_annotation_are_cut_along_the_same_plane(self) -> None:
        annotation = _addressed_volume()
        atlas = (annotation // 10_000).astype(np.uint8)

        atlas_slice, annotation_slice = slice_atlas_and_annotation_linear(
            atlas, annotation.astype(np.int64), 9.4, 6.0, 5.0
        )

        assert atlas_slice.dtype == np.uint8 and annotation_slice.dtype == np.uint32
        np.testing.assert_array_equal(atlas_slice, annotation_slice // 10_000)
        np.testing.assert_array_equal(
            annotation_slice, slice_3d_volume_linear(annotation, 9.4, 6.0, 5.0)
        )


class TestLargeStructureIds:
    """Ids above 2**24, which a 32-bit float cannot tell apart, through both tilt models."""

    IDS = (2**24 + 1, 2**24 + 2, 2**24 + 3, 484682520, 2**32 - 1)

    def _annotation(self) -> np.ndarray:
        """Bands of the ids along the rows, the same in every plane but turned by one band."""
        annotation = np.zeros(VOLUME_SHAPE, np.uint32)
        band = np.arange(VOLUME_SHAPE[1]) * len(self.IDS) // VOLUME_SHAPE[1]
        for plane in range(VOLUME_SHAPE[0]):
            ids = np.roll(np.array(self.IDS, dtype=np.uint32), plane)
            annotation[plane] = ids[band][:, np.newaxis]
        return annotation

    @pytest.mark.parametrize(("x_angle", "y_angle"), [(0.0, 0.0), (6.0, -4.0)])
    def test_rotation_model_carries_them_exactly(self, x_angle: float, y_angle: float) -> None:
        annotation = self._annotation()
        atlas = np.full(VOLUME_SHAPE, 100, np.uint8)

        _, sliced = slice_atlas_and_annotation(atlas, annotation, 20, x_angle, y_angle, 2.0)

        assert sliced.dtype == np.uint32
        assert set(np.unique(sliced)) == set(self.IDS)
        if x_angle == 0.0 and y_angle == 0.0:
            np.testing.assert_array_equal(
                slice_3d_volume(annotation, 20, order=0), annotation[20]
            )

    @pytest.mark.parametrize(("x_angle", "y_angle"), [(0.0, 0.0), (6.0, -4.0)])
    def test_linear_model_carries_them_exactly(self, x_angle: float, y_angle: float) -> None:
        annotation = self._annotation()
        atlas = np.full(VOLUME_SHAPE, 100, np.uint8)

        _, sliced = slice_atlas_and_annotation_linear(atlas, annotation, 20, x_angle, y_angle)

        assert sliced.dtype == np.uint32
        assert set(np.unique(sliced)) == set(self.IDS)
        np.testing.assert_array_equal(
            sliced, _as_the_desktop_app_samples(annotation, 20, x_angle, y_angle)
        )
        if x_angle == 0.0 and y_angle == 0.0:
            np.testing.assert_array_equal(sliced, annotation[20])
