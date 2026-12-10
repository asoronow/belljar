"""The small parts of the registration, each on inputs whose answer is known in closed form."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
import SimpleITK as sitk
import torch
from torch.nn import functional

from belljar.registration.features import reduce_pair
from belljar.registration.field import optimise_field
from belljar.registration.labels import (
    dense_map,
    resample_labels,
    sample_labels,
)
from belljar.registration.outline import outline_affine
from tests import registration_synthetic as synthetic

if TYPE_CHECKING:
    from numpy.typing import NDArray


@pytest.fixture(scope="module")
def pair() -> synthetic.SyntheticPair:
    return synthetic.synthetic_pair(bend=False)


def test_known_affine_is_recovered_from_the_two_masks(pair: synthetic.SyntheticPair) -> None:
    transform = outline_affine(pair.mask, pair.atlas_labels > 0, threads=1)

    rows, columns = synthetic.landmarks(pair.mask)
    found = dense_map(transform, pair.mask.shape)[rows, columns]
    error = np.linalg.norm(found - pair.atlas_positions[rows, columns], axis=-1)
    assert len(rows) > 50
    assert error.mean() < 1.0
    matrix, _ = synthetic.affine_parameters()
    np.testing.assert_allclose(transform.GetMatrix(), matrix, atol=0.02)


ROWS, COLUMNS = 48, 60
FULL = np.ones((ROWS, COLUMNS), bool)

CELL = 2 / (COLUMNS - 1)
THIRD_OF_A_CELL = CELL / 3


def _positions(rows: int = ROWS, columns: int = COLUMNS) -> torch.Tensor:
    """Normalised (x, y) of every cell, of shape (1, rows, columns, 2), corners at -1 and 1."""
    return functional.affine_grid(torch.eye(2, 3)[None], (1, 1, rows, columns), align_corners=True)


def _pattern(positions: torch.Tensor) -> torch.Tensor:
    """A smooth feature map evaluated at the given positions: unit vectors that vary everywhere."""
    x, y = positions[..., 0], positions[..., 1]
    waves = [
        torch.sin(2.0 * x + 0.3),
        torch.cos(2.5 * y - 0.2),
        torch.sin(1.7 * (x + y)),
        torch.cos(2.2 * (x - y) + 0.5),
        torch.sin(3.1 * x * y + 0.1),
        torch.cos(1.3 * x - 2.9 * y),
    ]
    return functional.normalize(torch.stack(waves, dim=1), dim=1)


def _bend(positions: torch.Tensor) -> torch.Tensor:
    """A smooth displacement, in normalised units, of at most 0.08 along either axis."""
    x, y = positions[..., 0], positions[..., 1]
    return torch.stack(
        [0.08 * torch.sin(math.pi * y / 2), 0.06 * torch.cos(math.pi * x / 2) * y], dim=-1
    )


def _resample(field: torch.Tensor) -> torch.Tensor:
    """The control grid at the resolution of the feature maps, as (1, rows, columns, 2)."""
    return functional.interpolate(
        field, (ROWS, COLUMNS), mode="bicubic", align_corners=True
    ).permute(0, 2, 3, 1)


def test_known_smooth_displacement_is_recovered() -> None:
    positions = _positions()
    true = _bend(positions)
    atlas = _pattern(positions)
    tissue = _pattern(positions + true)

    field = optimise_field(tissue, atlas, FULL, FULL, outline_weight=0.0)

    assert field.shape == (1, 2, 17, 17)
    assert not field.requires_grad
    error = (_resample(field) - true).norm(dim=-1)
    assert error.mean() < THIRD_OF_A_CELL
    assert true.norm(dim=-1).mean() > 0.04


def test_identical_feature_maps_need_no_displacement() -> None:
    features = _pattern(_positions())

    field = optimise_field(features, features, FULL, FULL)

    assert field.abs().max() < CELL / 10


def _random_pair(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    mixing = torch.randn(40, 40, generator=generator)
    first = torch.einsum("dc,nchw->ndhw", mixing, torch.randn(1, 40, 9, 7, generator=generator))
    second = torch.einsum("dc,nchw->ndhw", mixing, torch.randn(1, 40, 6, 8, generator=generator))
    return first, second


def test_reduced_features_are_unit_vectors_with_the_asked_number_of_components() -> None:
    first, second = _random_pair()

    reduced_first, reduced_second = reduce_pair(first, second, components=24)

    assert reduced_first.shape == (1, 24, 9, 7)
    assert reduced_second.shape == (1, 24, 6, 8)
    assert reduced_first.dtype == torch.float32
    torch.testing.assert_close(reduced_first.norm(dim=1), torch.ones(1, 9, 7))
    torch.testing.assert_close(reduced_second.norm(dim=1), torch.ones(1, 6, 8))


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


def test_sampling_rounds_to_the_nearest_atlas_pixel_and_zeroes_what_falls_outside() -> None:
    labels = np.array([[11, 12, 13], [21, 22, 23]], np.uint32)
    positions = np.array(
        [[[0.4, 0.4], [1.6, 0.6], [2.4, 1.4]], [[-0.6, 0.0], [3.0, 1.0], [1.0, 2.0]]],
        np.float32,
    )

    sampled = sample_labels(labels, positions)

    np.testing.assert_array_equal(sampled, [[11, 23, 23], [0, 0, 0]])


def _blob_image(size: int) -> np.ndarray:
    """Blurred discs of varying intensity, enough structure to anchor registration."""
    import cv2

    yy, xx = np.mgrid[0:size, 0:size]
    image = np.zeros((size, size), dtype=np.float32)
    scale = size / 128
    for cx, cy, radius, value in [
        (64, 64, 30, 200),
        (50, 60, 8, 60),
        (78, 70, 6, 120),
        (64, 40, 5, 250),
        (40, 80, 7, 180),
    ]:
        disc = (xx - cx * scale) ** 2 + (yy - cy * scale) ** 2 < (radius * scale) ** 2
        image[disc] = value
    return cv2.GaussianBlur(image, (5, 5), 1.5)


def _shift(image: np.ndarray, dx: int, dy: int) -> np.ndarray:
    shifted = np.zeros_like(image)
    h, w = image.shape
    shifted[dy:, dx:] = image[: h - dy, : w - dx]
    return shifted


class TestMultimodalRegistrationKnownAnswer:
    """The rigid stage must recover a known translation."""

    @pytest.mark.parametrize("dx,dy", [(10, 0), (6, -8)])
    def test_recovers_translation(self, dx: int, dy: int) -> None:
        import SimpleITK as sitk

        from belljar.config import RegistrationConfig
        from belljar.registration.classical import multimodal_registration

        array = _blob_image(128)
        moving = _shift(array, max(dx, 0), max(dy, 0))
        fixed_array = _shift(array, max(-dx, 0), max(-dy, 0))
        fixed = sitk.GetImageFromArray(fixed_array)
        moving_image = sitk.GetImageFromArray(moving)

        config = RegistrationConfig(bspline_iterations=5)
        composite = multimodal_registration(fixed, moving_image, config)

        rigid = sitk.Euler2DTransform(composite.GetNthTransform(0).Downcast())
        tx, ty = rigid.GetTranslation()
        assert tx == pytest.approx(dx, abs=1.0)
        assert ty == pytest.approx(dy, abs=1.0)
        assert abs(rigid.GetAngle()) < np.radians(1.0)
