"""Label resampling, voting and transform measures on transforms known in closed form."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
import SimpleITK as sitk

from belljar.registration import labels as labels_module
from belljar.registration.labels import (
    OUTSIDE_ATLAS,
    dense_map,
    displacement_field,
    folding_share,
    map_folding_share,
    resample_labels,
    sample_labels,
    smooth_labels,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

TISSUE_SHAPE = (120, 150)
ATLAS_SHAPE = (90, 100)

DISC_CENTRE = (52.0, 44.0)
DISC_RADIUS = 25.0
DISC_ID = 484682520

SCALE = 0.7
ANGLE = math.radians(12.0)
TRANSLATION = (4.5, -3.25)

LARGE_IDS = (2**24 + 1, 2**24 + 2, 2**24 + 3, 484682520, 2**32 - 1)


def _similarity() -> sitk.AffineTransform:
    """Tissue point -> atlas point: a rotation by ``ANGLE``, scaled by ``SCALE``, then shifted."""
    transform = sitk.AffineTransform(2)
    cos, sin = SCALE * math.cos(ANGLE), SCALE * math.sin(ANGLE)
    transform.SetMatrix([cos, -sin, sin, cos])
    transform.SetTranslation(TRANSLATION)
    return transform


def _atlas_points(shape: tuple[int, int]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Where the similarity sends every tissue pixel, worked out by hand."""
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float64)
    cos, sin = SCALE * math.cos(ANGLE), SCALE * math.sin(ANGLE)
    return cos * x - sin * y + TRANSLATION[0], sin * x + cos * y + TRANSLATION[1]


def _disc_labels() -> NDArray[np.uint32]:
    y, x = np.mgrid[0 : ATLAS_SHAPE[0], 0 : ATLAS_SHAPE[1]]
    inside = np.hypot(x - DISC_CENTRE[0], y - DISC_CENTRE[1]) < DISC_RADIUS
    return np.where(inside, DISC_ID, 0).astype(np.uint32)


def _wave_transform(shape: tuple[int, int]) -> sitk.DisplacementFieldTransform:
    """Shift x by a wave along x and y by a wave along y, steep enough to fold in patches."""
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float64)
    displacement = np.stack(
        [14.0 * np.sin(2 * math.pi * x / 61.0), 9.0 * np.sin(2 * math.pi * (x + y) / 47.0)],
        axis=-1,
    )
    transform = sitk.DisplacementFieldTransform(2)
    transform.SetDisplacementField(sitk.GetImageFromArray(displacement, isVector=True))
    return transform


def _fold_transform(shape: tuple[int, int], columns: slice) -> sitk.DisplacementFieldTransform:
    """Mirror a band of columns about its centre, which reverses the x axis inside it."""
    displacement = np.zeros((*shape, 2), np.float64)
    x = np.arange(shape[1], dtype=np.float64)[columns]
    displacement[:, columns, 0] = -2.0 * (x - x.mean())
    transform = sitk.DisplacementFieldTransform(2)
    transform.SetDisplacementField(sitk.GetImageFromArray(displacement, isVector=True))
    return transform


def test_resampled_boundary_lies_within_a_pixel_of_the_analytic_one() -> None:
    resampled = resample_labels(_disc_labels(), _similarity(), TISSUE_SHAPE)

    atlas_x, atlas_y = _atlas_points(TISSUE_SHAPE)
    # A similarity scales every length by SCALE, so a distance in the atlas divided by SCALE is
    # the distance in the tissue.
    signed_distance = (
        np.hypot(atlas_x - DISC_CENTRE[0], atlas_y - DISC_CENTRE[1]) - DISC_RADIUS
    ) / SCALE
    clear = np.abs(signed_distance) > 1.0

    assert resampled.shape == TISSUE_SHAPE
    assert resampled.dtype == np.uint32
    assert set(np.unique(resampled)) == {0, DISC_ID}
    assert (signed_distance < -1.0).sum() > 1000
    np.testing.assert_array_equal(resampled[clear] == DISC_ID, signed_distance[clear] < 0)


def test_resampling_keeps_ids_a_float_cannot_hold() -> None:
    labels = np.array(LARGE_IDS, np.uint32).reshape(1, -1).repeat(4, axis=0)

    resampled = resample_labels(labels, sitk.Transform(2, sitk.sitkIdentity), labels.shape)

    np.testing.assert_array_equal(resampled, labels)


def test_resampling_fills_pixels_mapped_outside_the_atlas_with_zero() -> None:
    shift = sitk.TranslationTransform(2, (1000.0, 0.0))

    resampled = resample_labels(_disc_labels(), shift, TISSUE_SHAPE)

    assert not resampled.any()


def test_displacement_field_holds_the_shift_of_every_tissue_pixel_in_double_precision() -> None:
    shifts = displacement_field(_similarity(), TISSUE_SHAPE)

    atlas_x, atlas_y = _atlas_points(TISSUE_SHAPE)
    y, x = np.mgrid[0 : TISSUE_SHAPE[0], 0 : TISSUE_SHAPE[1]]
    assert shifts.shape == (*TISSUE_SHAPE, 2)
    assert shifts.dtype == np.float64
    np.testing.assert_allclose(x + shifts[..., 0], atlas_x, rtol=0, atol=1e-10)
    np.testing.assert_allclose(y + shifts[..., 1], atlas_y, rtol=0, atol=1e-10)


def test_dense_map_holds_the_atlas_point_of_every_tissue_pixel() -> None:
    mapped = dense_map(_similarity(), TISSUE_SHAPE)

    atlas_x, atlas_y = _atlas_points(TISSUE_SHAPE)
    assert mapped.shape == (*TISSUE_SHAPE, 2)
    assert mapped.dtype == np.float32
    np.testing.assert_allclose(mapped[..., 0], atlas_x, atol=1e-4)
    np.testing.assert_allclose(mapped[..., 1], atlas_y, atol=1e-4)


def test_sampling_through_the_dense_map_matches_resampling() -> None:
    labels = _disc_labels()
    transform = _similarity()

    sampled = sample_labels(labels, dense_map(transform, TISSUE_SHAPE))
    resampled = resample_labels(labels, transform, TISSUE_SHAPE)

    np.testing.assert_array_equal(sampled, resampled)
    assert sampled.dtype == labels.dtype


def test_sampled_ids_above_two_to_the_24_are_exact() -> None:
    labels = np.array(LARGE_IDS, np.uint32).reshape(1, -1).repeat(3, axis=0)
    y, x = np.mgrid[0 : labels.shape[0], 0 : labels.shape[1]].astype(np.float32)
    identity = np.stack([x, y], axis=-1)

    sampled = sample_labels(labels, identity)

    np.testing.assert_array_equal(sampled, labels)
    assert np.float32(LARGE_IDS[0]) != LARGE_IDS[0]


def test_sampling_rounds_to_the_nearest_atlas_pixel_and_zeroes_what_falls_outside() -> None:
    labels = np.array([[11, 12, 13], [21, 22, 23]], np.uint32)
    positions = np.array(
        [[[0.4, 0.4], [1.6, 0.6], [2.4, 1.4]], [[-0.6, 0.0], [3.0, 1.0], [1.0, 2.0]]],
        np.float32,
    )

    sampled = sample_labels(labels, positions)

    np.testing.assert_array_equal(sampled, [[11, 23, 23], [0, 0, 0]])


def test_sampling_rejects_a_map_that_is_not_two_coordinates_per_pixel() -> None:
    with pytest.raises(ValueError, match=r"\(height, width, 2\)"):
        sample_labels(_disc_labels(), np.zeros((4, 4, 3), np.float32))


def test_vote_never_invents_an_id() -> None:
    rng = np.random.default_rng(3)
    ids = np.array([0, 7, 2**24 + 5, 484682520], np.uint32)
    coarse = rng.integers(0, len(ids), size=(12, 15))
    labels = ids[np.kron(coarse, np.ones((8, 8), np.int64))]

    smoothed = smooth_labels(labels, 1.5)

    assert smoothed.dtype == labels.dtype
    assert smoothed.shape == labels.shape
    assert set(np.unique(smoothed)) <= set(ids.tolist())
    assert (smoothed != labels).any()


def test_vote_removes_single_pixel_steps_from_a_straight_edge() -> None:
    clean = np.full((40, 60), 5, np.uint32)
    clean[20:] = 9
    stepped = clean.copy()
    stepped[19, 10:60:7] = 9
    stepped[20, 13:60:7] = 5

    smoothed = smooth_labels(stepped, 1.5)

    assert (stepped != clean).sum() == 15
    np.testing.assert_array_equal(smoothed, clean)


def test_vote_with_no_width_returns_a_copy_of_the_labels() -> None:
    labels = _disc_labels()
    labels[10, 10] = 3

    unvoted = smooth_labels(labels, 0.0)

    np.testing.assert_array_equal(unvoted, labels)
    assert not np.shares_memory(unvoted, labels)


def test_fill_value_for_pixels_outside_the_atlas_is_public() -> None:
    assert OUTSIDE_ATLAS == 0
    assert "OUTSIDE_ATLAS" in labels_module.__all__


def test_smooth_transform_does_not_fold() -> None:
    assert folding_share(_similarity(), TISSUE_SHAPE) == 0.0


def test_mirrored_band_counts_as_folded() -> None:
    transform = _fold_transform(TISSUE_SHAPE, slice(60, 90))

    share = folding_share(transform, TISSUE_SHAPE)

    # The determinant comes from central differences, so the two outermost columns of the band
    # see the jump at its edge instead of the reversal.
    assert share == pytest.approx((30 - 2) / TISSUE_SHAPE[1])


def test_folding_is_measured_inside_the_mask_only() -> None:
    transform = _fold_transform(TISSUE_SHAPE, slice(60, 90))
    off_the_fold = np.zeros(TISSUE_SHAPE, bool)
    off_the_fold[:, :40] = True
    on_the_fold = np.zeros(TISSUE_SHAPE, bool)
    on_the_fold[:, 65:85] = True

    assert folding_share(transform, TISSUE_SHAPE, off_the_fold) == 0.0
    assert folding_share(transform, TISSUE_SHAPE, on_the_fold) == 1.0


def test_transform_that_is_not_a_number_counts_as_folded() -> None:
    displacement = np.zeros((*TISSUE_SHAPE, 2), np.float64)
    displacement[40:60] = np.nan
    transform = sitk.DisplacementFieldTransform(2)
    transform.SetDisplacementField(sitk.GetImageFromArray(displacement, isVector=True))
    broken = np.zeros(TISSUE_SHAPE, bool)
    broken[42:58] = True

    assert folding_share(transform, TISSUE_SHAPE, broken) == 1.0
    assert folding_share(transform, TISSUE_SHAPE) >= 20 / TISSUE_SHAPE[0]


def test_folding_inside_an_empty_mask_is_refused() -> None:
    with pytest.raises(ValueError, match="empty"):
        folding_share(_similarity(), TISSUE_SHAPE, np.zeros(TISSUE_SHAPE, bool))


def test_folding_inside_a_mask_of_another_shape_is_refused() -> None:
    with pytest.raises(ValueError, match=r"mask to measure folding in has shape \(4, 4\)"):
        folding_share(_similarity(), TISSUE_SHAPE, np.ones((4, 4), bool))


def test_smooth_map_does_not_fold() -> None:
    assert map_folding_share(dense_map(_similarity(), TISSUE_SHAPE)) == 0.0


def test_map_folds_where_its_transform_does() -> None:
    transform = _wave_transform(TISSUE_SHAPE)
    # On the edge of the image the two take their differences differently.
    inside = np.zeros(TISSUE_SHAPE, bool)
    inside[1:-1, 1:-1] = True
    patch = np.zeros(TISSUE_SHAPE, bool)
    patch[20:70, 15:60] = True

    positions = dense_map(transform, TISSUE_SHAPE)

    for mask in (inside, patch):
        through_the_transform = folding_share(transform, TISSUE_SHAPE, mask)
        assert 0.1 < through_the_transform < 0.9
        assert map_folding_share(positions, mask) == through_the_transform
    assert map_folding_share(positions) == pytest.approx(
        folding_share(transform, TISSUE_SHAPE), abs=0.01
    )


def test_map_of_a_mirrored_band_folds_inside_the_band() -> None:
    positions = dense_map(_fold_transform(TISSUE_SHAPE, slice(60, 90)), TISSUE_SHAPE)
    off_the_fold = np.zeros(TISSUE_SHAPE, bool)
    off_the_fold[:, :40] = True
    on_the_fold = np.zeros(TISSUE_SHAPE, bool)
    on_the_fold[:, 65:85] = True

    assert map_folding_share(positions) == pytest.approx((30 - 2) / TISSUE_SHAPE[1])
    assert map_folding_share(positions, off_the_fold) == 0.0
    assert map_folding_share(positions, on_the_fold) == 1.0


def test_map_that_is_not_a_number_counts_as_folded() -> None:
    positions = dense_map(_similarity(), TISSUE_SHAPE)
    positions[40:60] = np.nan
    broken = np.zeros(TISSUE_SHAPE, bool)
    broken[42:58] = True

    assert map_folding_share(positions, broken) == 1.0
    assert map_folding_share(positions) >= 20 / TISSUE_SHAPE[0]


@pytest.mark.parametrize(
    ("positions", "mask", "message"),
    [
        (np.zeros(TISSUE_SHAPE, np.float32), None, "dense map must have shape"),
        (np.zeros((1, 9, 2), np.float32), None, "at least two pixels a side"),
        (np.zeros((*TISSUE_SHAPE, 2), np.float32), np.ones((4, 4), bool), "has shape"),
        (np.zeros((*TISSUE_SHAPE, 2), np.float32), np.zeros(TISSUE_SHAPE, bool), "empty"),
    ],
    ids=["not a map", "one pixel wide", "mask of another shape", "empty mask"],
)
def test_map_folding_refuses_what_it_cannot_measure(
    positions: NDArray[np.float32], mask: NDArray[np.bool_] | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        map_folding_share(positions, mask)
