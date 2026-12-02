"""The feature displacement field on feature maps whose true displacement is known."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch.nn import functional

from belljar.registration.field import (
    covers_feature_grid,
    field_to_displacement,
    optimise_field,
)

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


def test_field_has_the_size_of_the_last_control_grid() -> None:
    features = _pattern(_positions())

    field = optimise_field(features, features, FULL, FULL, grids=(3, 6), iterations=2)

    assert field.shape == (1, 2, 6, 6)


def test_two_runs_give_the_same_field() -> None:
    positions = _positions()
    atlas = _pattern(positions)
    tissue = _pattern(positions + _bend(positions))

    one = optimise_field(tissue, atlas, FULL, FULL, iterations=20)
    two = optimise_field(tissue, atlas, FULL, FULL, iterations=20)

    assert torch.equal(one, two)


def test_features_outside_the_tissue_mask_do_not_steer_the_field() -> None:
    positions = _positions()
    atlas = _pattern(positions)
    tissue = _pattern(positions + _bend(positions))
    left = np.zeros((ROWS, COLUMNS), bool)
    left[:, : COLUMNS // 2] = True
    scrambled = tissue.clone()
    scrambled[..., COLUMNS // 2 + 2 :] = tissue[..., COLUMNS // 2 + 2 :].flip(2)

    clean = optimise_field(tissue, atlas, left, FULL, outline_weight=0.0, iterations=20)
    other = optimise_field(scrambled, atlas, left, FULL, outline_weight=0.0, iterations=20)

    assert torch.equal(clean, other)


def test_outline_term_pulls_the_atlas_outline_onto_the_tissue_outline() -> None:
    flat = functional.normalize(torch.ones(1, 3, ROWS, COLUMNS), dim=1)
    tissue_mask = np.zeros((ROWS, COLUMNS), bool)
    tissue_mask[10:38, 14:40] = True
    atlas_mask = np.zeros((ROWS, COLUMNS), bool)
    atlas_mask[10:38, 20:46] = True

    still = optimise_field(flat, flat, tissue_mask, atlas_mask, outline_weight=0.0)
    pulled = optimise_field(flat, flat, tissue_mask, atlas_mask, outline_weight=4.0)

    assert still.abs().max() == 0.0
    # The atlas outline lies 6 cells to the right, so the tissue must look 6 cells to its right.
    inside = _resample(pulled)[0][torch.from_numpy(tissue_mask)]
    assert inside[:, 0].mean() / CELL == pytest.approx(6.0, abs=0.5)
    assert inside[:, 1].abs().max() / CELL < 0.25


def test_stiffer_field_bends_less() -> None:
    positions = _positions()
    atlas = _pattern(positions)
    tissue = _pattern(positions + _bend(positions))

    def bending(field: torch.Tensor) -> float:
        return float((field[:, :, 2:] - 2 * field[:, :, 1:-1] + field[:, :, :-2]).abs().mean())

    soft = optimise_field(tissue, atlas, FULL, FULL, outline_weight=0.0, bending_weight=0.05)
    stiff = optimise_field(tissue, atlas, FULL, FULL, outline_weight=0.0, bending_weight=5.0)

    assert bending(stiff) < 0.5 * bending(soft)


def test_constant_field_becomes_a_pixel_shift_scaled_by_the_half_extent() -> None:
    field = torch.zeros(1, 2, 5, 5)
    field[0, 0] = 0.1
    field[0, 1] = -0.02

    displacement = field_to_displacement(field, (101, 201))

    assert displacement.shape == (101, 201, 2)
    assert displacement.dtype == np.float64
    np.testing.assert_allclose(displacement[..., 0], 0.1 * 200 / 2, rtol=1e-6)
    np.testing.assert_allclose(displacement[..., 1], -0.02 * 100 / 2, rtol=1e-6)


def test_control_points_sit_on_the_image_corners() -> None:
    field = torch.zeros(1, 2, 3, 3)
    field[0, 0, 0, 0] = 0.5
    field[0, 1, 2, 2] = -0.25

    displacement = field_to_displacement(field, (41, 61))

    assert displacement[0, 0, 0] == pytest.approx(0.5 * 60 / 2)
    assert displacement[40, 60, 1] == pytest.approx(-0.25 * 40 / 2)
    assert displacement[40, 60, 0] == pytest.approx(0.0, abs=1e-6)


def test_field_without_a_control_grid_is_refused() -> None:
    features = _pattern(_positions())

    with pytest.raises(ValueError, match="at least one control grid"):
        optimise_field(features, features, FULL, FULL, grids=())


def test_control_grid_of_a_single_point_is_refused() -> None:
    features = _pattern(_positions())

    with pytest.raises(ValueError, match="at least 2 points"):
        optimise_field(features, features, FULL, FULL, grids=(5, 1))


def test_empty_tissue_mask_is_refused() -> None:
    features = _pattern(_positions())

    with pytest.raises(ValueError, match="tissue mask is empty"):
        optimise_field(features, features, np.zeros((ROWS, COLUMNS), bool), FULL)


def test_tissue_mask_of_specks_that_no_feature_cell_samples_is_refused() -> None:
    features = _pattern(_positions())
    specks = np.zeros((10 * ROWS, 10 * COLUMNS), bool)
    specks[0, 0] = specks[21, 37] = specks[300, 412] = True

    with pytest.raises(ValueError, match="covers no cell of the feature grid"):
        optimise_field(features, features, specks, FULL, iterations=2)


def test_mask_reaches_the_feature_grid_where_a_cell_centre_lies_on_tissue() -> None:
    specks = np.zeros((10 * ROWS, 10 * COLUMNS), bool)
    specks[0, 0] = specks[21, 37] = specks[300, 412] = True
    # The centre of the first cell lies between pixels 4 and 5 along either axis.
    on_a_centre = np.zeros((10 * ROWS, 10 * COLUMNS), bool)
    on_a_centre[4, 4] = True
    line_between_centres = np.zeros((10 * ROWS, 10 * COLUMNS), bool)
    line_between_centres[:, 20:22] = True

    assert covers_feature_grid(FULL, (ROWS, COLUMNS))
    assert covers_feature_grid(on_a_centre, (ROWS, COLUMNS))
    assert not covers_feature_grid(specks, (ROWS, COLUMNS))
    assert not covers_feature_grid(line_between_centres, (ROWS, COLUMNS))
    assert not covers_feature_grid(np.zeros((ROWS, COLUMNS), bool), (ROWS, COLUMNS))


@pytest.mark.parametrize("column", [20, 23, 24, 25, 28])
def test_field_is_fitted_under_exactly_the_masks_that_reach_the_feature_grid(column: int) -> None:
    features = _pattern(_positions())
    line = np.zeros((10 * ROWS, 10 * COLUMNS), bool)
    line[:, column : column + 2] = True

    if covers_feature_grid(line, (ROWS, COLUMNS)):
        field = optimise_field(features, features, line, FULL, iterations=2)
        assert torch.isfinite(field).all()
    else:
        with pytest.raises(ValueError, match="covers no cell of the feature grid"):
            optimise_field(features, features, line, FULL, iterations=2)
