"""A smooth displacement field that lays atlas features over section features.

The field is a small grid of control points spanning the image, each holding a
displacement, interpolated bicubically to every position in between. It is
fitted by gradient descent, coarse grids first: each grid starts from the
previous one's result, so large shifts are settled before fine ones are
allowed.

Positions and displacements are in normalised coordinates, x before y, and a
displacement ``u`` at a section position ``p`` means the atlas is read at
``p + u``. The two functions here place the ends of that scale differently.

    optimise_field          -1 and 1 are the centres of the first and last
                            cell of the feature grid along an axis.
    field_to_displacement   -1 and 1 are the centres of the first and last
                            pixel of the image, so one unit is
                            ``(width - 1) / 2`` pixels along x and
                            ``(height - 1) / 2`` along y.

A feature cell covers several pixels, so the centre of the first cell is not
the centre of the first pixel, and the two scales differ by a fraction of a
cell at the image edges. They are kept as they are: every registration result
depends on both.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.nn import functional

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    BoolImage = NDArray[np.bool_]

__all__ = [
    "BENDING_WEIGHT",
    "CONTROL_GRIDS",
    "FIELD_ITERATIONS",
    "FIELD_LEARNING_RATE",
    "OUTLINE_WEIGHT",
    "covers_feature_grid",
    "field_to_displacement",
    "optimise_field",
]

CONTROL_GRIDS = (5, 9, 17)
FIELD_ITERATIONS = 150
FIELD_LEARNING_RATE = 0.01
BENDING_WEIGHT = 0.2
OUTLINE_WEIGHT = 4.0

_MIN_GRID = 2
_OUTLINE_BLUR_CELLS = 5
_GRADIENT_SHARE_OF_BENDING = 0.1


def optimise_field(
    tissue_features: torch.Tensor,
    atlas_features: torch.Tensor,
    tissue_mask: BoolImage,
    atlas_mask_on_section: BoolImage,
    *,
    grids: Sequence[int] = CONTROL_GRIDS,
    iterations: int = FIELD_ITERATIONS,
    bending_weight: float = BENDING_WEIGHT,
    outline_weight: float = OUTLINE_WEIGHT,
    learning_rate: float = FIELD_LEARNING_RATE,
) -> torch.Tensor:
    """Fit the displacement at which the atlas features match the section features.

    The loss has three parts.

        features    One minus the cosine similarity of the section's feature
                    vector and the displaced atlas feature vector, averaged
                    over the tissue mask.
        outline     ``outline_weight`` times the mean squared difference of
                    the displaced atlas mask and the tissue mask, both blurred
                    over ``_OUTLINE_BLUR_CELLS`` cells. Features say little
                    about where a section ends; this keeps the atlas outline
                    on the section outline.
        stiffness   ``bending_weight`` times the squared number of control
                    points per side, times the mean squared second difference
                    of the control points plus ``_GRADIENT_SHARE_OF_BENDING``
                    of their mean squared first difference. Differences
                    between neighbouring control points shrink as a grid gets
                    finer, and the factor keeps the penalty comparable from
                    one grid to the next.

    Each grid of ``grids`` is fitted in turn with Adam for ``iterations``
    steps, starting from the previous grid's field interpolated bicubically.

    Args:
        tissue_features: Section feature map of shape (1, channels, rows,
            columns), every vector of unit length.
        atlas_features: Feature map of the atlas slice already laid over the
            section by an affine transform, with unit vectors of the same
            number of channels.
        tissue_mask: Section mask, at any resolution; True on tissue.
        atlas_mask_on_section: Mask of the atlas slice under the same affine
            transform, on the section grid, at any resolution.
        grids: Control points per side of each grid, coarsest first.
        iterations: Optimiser steps per grid.
        bending_weight: Weight of the stiffness part.
        outline_weight: Weight of the outline part; zero leaves it out.
        learning_rate: Adam step size, in normalised units.

    Returns:
        The control-point displacements of the last grid, of shape
        (1, 2, points, points): x displacements, then y displacements.

    Raises:
        ValueError: If ``grids`` is empty or holds a grid of fewer than
            ``_MIN_GRID`` points per side, or the tissue mask is empty or so
            small that no cell of the feature grid samples it.
    """
    if not grids:
        raise ValueError("the field needs at least one control grid")
    if min(grids) < _MIN_GRID:
        raise ValueError(
            f"a control grid needs at least {_MIN_GRID} points per side, got {tuple(grids)}"
        )
    if not np.any(tissue_mask):
        raise ValueError("the tissue mask is empty")

    rows, columns = tissue_features.shape[2:]
    positions = functional.affine_grid(
        torch.eye(2, 3)[None], [1, 1, rows, columns], align_corners=True
    )
    tissue_weight = _at_feature_resolution(tissue_mask, (rows, columns))[0, 0]
    if not tissue_weight.sum() > 0:
        raise ValueError(
            "the tissue mask covers no cell of the feature grid: it is too small to be sampled "
            f"at {rows} by {columns} cells"
        )
    tissue_outline = _blur(tissue_weight[None, None])
    atlas_outline = _blur(_at_feature_resolution(atlas_mask_on_section, (rows, columns)))

    field = torch.zeros(1, 2, grids[0], grids[0])
    for points in grids:
        control = functional.interpolate(
            field, (points, points), mode="bicubic", align_corners=True
        )
        control = control.clone().requires_grad_(True)
        optimiser = torch.optim.Adam([control], lr=learning_rate)
        for _ in range(iterations):
            displaced = positions + functional.interpolate(
                control, (rows, columns), mode="bicubic", align_corners=True
            ).permute(0, 2, 3, 1)
            warped = functional.grid_sample(
                atlas_features,
                displaced,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )
            dissimilarity = (1 - (warped * tissue_features).sum(1))[0]
            loss = (dissimilarity * tissue_weight).sum() / tissue_weight.sum()
            if outline_weight > 0:
                warped_outline = functional.grid_sample(
                    atlas_outline,
                    displaced,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True,
                )
                loss = loss + outline_weight * (warped_outline - tissue_outline).pow(2).mean()
            stiffness = _bending(control) + _GRADIENT_SHARE_OF_BENDING * _gradient(control)
            optimiser.zero_grad()
            (loss + bending_weight * points * points * stiffness).backward()
            optimiser.step()
        field = control.detach()
    return field


def covers_feature_grid(tissue_mask: BoolImage, grid_shape: tuple[int, int]) -> bool:
    """Tell whether a tissue mask reaches any cell of a feature grid.

    The mask is brought to the feature grid by reading it at the centre of
    every cell, between the pixels around that centre. Tissue that lies
    between the cell centres, a line a pixel or two wide for one, reaches no
    cell, and neither does an empty mask. :func:`optimise_field` averages its
    feature loss over the cells the mask reaches and refuses a mask that
    reaches none.

    Args:
        tissue_mask: Section mask, at any resolution; True on tissue.
        grid_shape: Rows and columns of the feature grid.

    Returns:
        Whether :func:`optimise_field` can be fitted under the mask on
        features of that grid.
    """
    return bool(_at_feature_resolution(tissue_mask, grid_shape).sum() > 0)


def field_to_displacement(field: torch.Tensor, shape: tuple[int, int]) -> NDArray[np.float64]:
    """Interpolate a control-point field to a displacement in pixels for every pixel.

    The control points are spread from the first pixel centre to the last
    along each axis, and one normalised unit becomes ``(width - 1) / 2``
    pixels along x and ``(height - 1) / 2`` along y.

    Args:
        field: Control-point displacements in normalised coordinates, of shape
            (1, 2, points, points), as :func:`optimise_field` returns.
        shape: Shape (height, width) of the image the field spans.

    Returns:
        Array of shape (height, width, 2): the x and y displacement of each
        pixel, in pixels.
    """
    height, width = shape
    dense = functional.interpolate(field, (height, width), mode="bicubic", align_corners=True)
    normalised = dense[0].numpy()
    x = normalised[0] * (width - 1) / 2
    y = normalised[1] * (height - 1) / 2
    return np.stack([x, y], axis=-1).astype(np.float64)


def _at_feature_resolution(mask: BoolImage, size: tuple[int, int]) -> torch.Tensor:
    """A mask as weights between 0 and 1, of shape (1, 1, rows, columns)."""
    weights = torch.from_numpy(np.asarray(mask, dtype=bool))[None, None].float()
    return functional.interpolate(weights, size, mode="bilinear")


def _blur(weights: torch.Tensor) -> torch.Tensor:
    return functional.avg_pool2d(weights, _OUTLINE_BLUR_CELLS, 1, _OUTLINE_BLUR_CELLS // 2)


def _bending(control: torch.Tensor) -> torch.Tensor | float:
    """Mean squared second difference of the control points along both axes."""
    if control.shape[-1] <= _MIN_GRID:
        return 0.0
    along_y = control[:, :, 2:] - 2 * control[:, :, 1:-1] + control[:, :, :-2]
    along_x = control[:, :, :, 2:] - 2 * control[:, :, :, 1:-1] + control[:, :, :, :-2]
    return along_y.pow(2).mean() + along_x.pow(2).mean()


def _gradient(control: torch.Tensor) -> torch.Tensor:
    """Mean squared first difference of the control points along both axes."""
    along_y = control[:, :, 1:] - control[:, :, :-1]
    along_x = control[:, :, :, 1:] - control[:, :, :, :-1]
    return along_y.pow(2).mean() + along_x.pow(2).mean()
