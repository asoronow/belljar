"""Tile refinement: a residual displacement fitted tile by tile on magnified features.

A whole section is described by one feature vector per patch of an image
scaled to a fixed long side, and is moved on control grids of a few points
across the image. That places the large structures and leaves small inner
ones a little off. Here the section is looked at piece by piece, each piece
magnified, so that the same model describes it several times more finely.

    tiles     The section is cut into overlapping square tiles.
    features  Each tile of the contrast-enhanced section and of the atlas
              image under the registration is magnified before its features
              are taken, and the two feature maps are reduced together.
    fit       Inside a tile a small displacement is fitted on coarse control
              grids, as the feature field of the whole section is: on the
              features, on the outlines and with the same stiffness.
    blend     The tile displacements are averaged under a window that falls
              off towards the edges of each tile, so that no seam is left
              where tiles meet.
    cortex    The result is faded to zero over the cortex and a margin around
              it, and smoothed. The cortex is left to
              :mod:`belljar.registration.refine_laminar`, which moves it
              along its depth alone.

The result is a residual in section pixels, x before y: a registration
refined by a residual ``r`` sends the section pixel ``p`` to where it sent
``p + r(p)`` before.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Protocol

import cv2
import numpy as np
from torch.nn import functional

from belljar.config import RefinementConfig
from belljar.registration._section_grid import require_section_grid
from belljar.registration.dense import CONTRAST_CLIP_LIMIT, CONTRAST_TILES
from belljar.registration.features import reduce_pair
from belljar.registration.field import covers_feature_grid, optimise_field

if TYPE_CHECKING:
    from collections.abc import Iterable

    import torch
    from numpy.typing import NDArray

    from belljar.registration.features import FeatureExtractor

    BoolImage = NDArray[np.bool_]
    GreyImage = NDArray[np.uint8]

__all__ = [
    "TileBox",
    "TilePairFeatures",
    "blend_tiles",
    "fit_tile",
    "magnified_pair_features",
    "spare_cortex",
    "tile_boxes",
    "tile_residual",
    "tile_window",
]

_WINDOW_FLOOR = 0.02
_MIN_BLEND_WEIGHT = 1e-6


class TileBox(NamedTuple):
    """A tile of an image: rows ``top`` up to ``bottom``, columns ``left`` up to ``right``."""

    top: int
    bottom: int
    left: int
    right: int

    @property
    def window(self) -> tuple[slice, slice]:
        """The index that cuts the tile out of an image."""
        return slice(self.top, self.bottom), slice(self.left, self.right)

    @property
    def shape(self) -> tuple[int, int]:
        """Height and width of the tile."""
        return self.bottom - self.top, self.right - self.left


class TilePairFeatures(Protocol):
    """Describes a section tile and the atlas tile under it by comparable features."""

    def __call__(
        self, tissue_tile: GreyImage, atlas_tile: GreyImage
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Take the features of both tiles and reduce them together.

        Args:
            tissue_tile: Tile of the contrast-enhanced section image.
            atlas_tile: The same tile of the atlas image on the section grid.

        Returns:
            The feature maps of the section tile and of the atlas tile, each
            of shape (1, channels, rows, columns) with unit vectors, as
            :func:`belljar.registration.features.reduce_pair` returns them.
        """
        ...


def magnified_pair_features(
    extractor: FeatureExtractor, long_side: int, components: int
) -> TilePairFeatures:
    """Describe tile pairs with a feature extractor, each tile magnified first.

    Args:
        extractor: Feature extractor.
        long_side: Length in pixels the long side of a tile is scaled to
            before its features are taken.
        components: Principal components the two feature maps of a pair are
            reduced to together.

    Returns:
        A function from a section tile and an atlas tile to their reduced
        feature maps.
    """

    def pair_features(
        tissue_tile: GreyImage, atlas_tile: GreyImage
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return reduce_pair(
            extractor(tissue_tile, long_side=long_side),
            extractor(atlas_tile, long_side=long_side),
            components,
        )

    return pair_features


def tile_boxes(shape: tuple[int, int], side: int, overlap: float) -> list[TileBox]:
    """Cut an image into overlapping square tiles that cover it.

    Along each axis the tiles start a fixed step apart, and a last tile is
    laid flush with the far edge, so the last two overlap by more than the
    others. An axis no longer than ``side`` gets one tile spanning it.

    Args:
        shape: Shape of the image.
        side: Side of a tile in pixels.
        overlap: Share of its side by which a tile overlaps the next one.

    Returns:
        The tiles, row of tiles by row of tiles, left to right in each.

    Raises:
        ValueError: If ``side`` is not positive or ``overlap`` is not at
            least 0 and below 1.
    """
    if side < 1:
        raise ValueError(f"a tile needs a side of at least one pixel, got {side}")
    if not 0 <= overlap < 1:
        raise ValueError(f"the tile overlap must be at least 0 and below 1, got {overlap}")

    def starts(length: int) -> list[int]:
        if length <= side:
            return [0]
        step = max(int(side * (1 - overlap)), 1)
        return [*range(0, length - side, step), length - side]

    height, width = shape
    return [
        TileBox(top, min(top + side, height), left, min(left + side, width))
        for top in starts(height)
        for left in starts(width)
    ]


def tile_window(shape: tuple[int, int]) -> NDArray[np.float32]:
    """Weight of a tile's displacement at each of its pixels.

    A Hann window along each axis: largest in the middle of the tile and
    falling towards its edges, where the fit saw the least of what lies
    around a pixel. ``_WINDOW_FLOOR`` is added so that the weight is positive
    everywhere, and an image corner covered by the corner of one tile alone
    still takes that tile's displacement.

    Args:
        shape: Height and width of the tile.

    Returns:
        The weights, of the tile's shape.
    """
    height, width = shape
    window = np.outer(np.hanning(height + 2)[1:-1], np.hanning(width + 2)[1:-1])
    return window.astype(np.float32) + _WINDOW_FLOOR


def fit_tile(
    tissue_features: torch.Tensor,
    atlas_features: torch.Tensor,
    tissue_mask: BoolImage,
    atlas_mask: BoolImage,
    settings: RefinementConfig | None = None,
) -> torch.Tensor:
    """Fit the displacement inside one tile at which the atlas features match the section's.

    The fit is that of :func:`belljar.registration.field.optimise_field`, on
    the control grids, steps and weights the settings give for a tile.

    Args:
        tissue_features: Reduced feature map of the section tile.
        atlas_features: Reduced feature map of the atlas tile.
        tissue_mask: The tissue inside the tile.
        atlas_mask: The labelled part of the atlas inside the tile, on the
            section grid.
        settings: Refinement settings; the defaults when omitted.

    Returns:
        The control-point displacements of the last grid, of shape
        (1, 2, points, points), in the normalised coordinates of the tile.

    Raises:
        ValueError: If the tissue mask reaches no cell of the feature grid:
            :func:`belljar.registration.field.covers_feature_grid` tells
            beforehand.
    """
    if settings is None:
        settings = RefinementConfig()
    return optimise_field(
        tissue_features,
        atlas_features,
        tissue_mask,
        atlas_mask,
        grids=settings.tile_control_grids,
        iterations=settings.tile_iterations,
        bending_weight=settings.tile_bending_weight,
        outline_weight=settings.tile_outline_weight,
        learning_rate=settings.tile_learning_rate,
    )


def blend_tiles(
    shape: tuple[int, int], tiles: Iterable[tuple[TileBox, torch.Tensor]]
) -> NDArray[np.float32]:
    """Blend the displacements fitted in tiles into one field over the image.

    Each control-point field is interpolated bicubically to the pixels of its
    tile and scaled to pixels, one normalised unit being half the tile's
    extent between its first and last pixel centre. Where tiles overlap, a
    pixel takes their average weighted by :func:`tile_window`.

    Args:
        shape: Shape of the image.
        tiles: Each fitted tile with its control-point displacements, of
            shape (1, 2, points, points), as :func:`fit_tile` returns them.

    Returns:
        Array of shape (height, width, 2): the x and y displacement of each
        pixel, in pixels; zero where no tile was fitted.
    """
    blended = np.zeros((*shape, 2), np.float32)
    weight = np.zeros(shape, np.float32)
    for box, field in tiles:
        height, width = box.shape
        dense = functional.interpolate(field, (height, width), mode="bicubic", align_corners=True)
        normalised = dense[0].numpy()
        window = tile_window(box.shape)
        blended[(*box.window, 0)] += window * normalised[0] * (width - 1) / 2
        blended[(*box.window, 1)] += window * normalised[1] * (height - 1) / 2
        weight[box.window] += window
    blended /= np.maximum(weight, _MIN_BLEND_WEIGHT)[..., None]
    return blended


def spare_cortex(
    residual: NDArray[np.float32],
    labels_on_section: NDArray[np.integer],
    isocortex_ids: NDArray[np.integer],
    *,
    growth_px: int,
    fade_sigma: float,
) -> NDArray[np.float32]:
    """Fade a residual to zero over the cortex.

    The cortex is grown by an ellipse, which takes in the pia and a margin of
    what lies under the cortex, and the grown mask is blurred, so that the
    residual falls to zero towards the cortex without a step.

    Args:
        residual: Displacement of each section pixel, of shape
            (height, width, 2).
        labels_on_section: Atlas labels on the section grid.
        isocortex_ids: Structure ids of the isocortex and everything in it.
        growth_px: Diameter in pixels of the ellipse the cortex is grown by.
        fade_sigma: Width in pixels of the blur over the grown cortex.

    Returns:
        The residual, zero deep in the grown cortex and unchanged far from
        it.
    """
    cortex = np.isin(labels_on_section, isocortex_ids).astype(np.uint8)
    reach = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (growth_px, growth_px))
    grown = cv2.dilate(cortex, reach).astype(np.float32)
    return residual * (1 - cv2.GaussianBlur(grown, (0, 0), fade_sigma)[..., None])


def tile_residual(
    tissue: GreyImage,
    atlas_on_section: GreyImage,
    labels_on_section: NDArray[np.integer],
    tissue_mask: BoolImage,
    *,
    pair_features: TilePairFeatures,
    isocortex_ids: NDArray[np.integer],
    settings: RefinementConfig | None = None,
) -> NDArray[np.float32]:
    """Fit the residual of a registration tile by tile, outside the cortex.

    A tile is not fitted when it holds no tissue, less tissue than
    ``settings.tile_min_tissue_share`` of its area, or tissue that reaches no
    cell of its feature grid, as a line a pixel or two wide may. The residual
    is zero where no fitted tile reaches.

    Args:
        tissue: 8-bit grayscale section image, bright where there is tissue.
        atlas_on_section: Atlas reference image on the section grid, under
            the registration to refine.
        labels_on_section: Atlas labels on the section grid, under the same
            registration.
        tissue_mask: The section's solid tissue.
        pair_features: Gives the reduced features of a section tile and an
            atlas tile; :func:`magnified_pair_features` builds it from a
            feature extractor.
        isocortex_ids: Structure ids of the isocortex and everything in it.
        settings: Refinement settings; the defaults when omitted.

    Returns:
        Array of shape (height, width, 2): the x and y displacement of each
        section pixel, in pixels.

    Raises:
        ValueError: If ``tissue`` or ``atlas_on_section`` is not an 8-bit
            grayscale image, or the images, labels and mask differ in shape.
    """
    if settings is None:
        settings = RefinementConfig()
    require_section_grid(tissue, atlas_on_section, labels_on_section, tissue_mask)
    shape = (tissue.shape[0], tissue.shape[1])
    contrast_tissue = np.asarray(
        cv2.createCLAHE(CONTRAST_CLIP_LIMIT, CONTRAST_TILES).apply(tissue), dtype=np.uint8
    )
    atlas_mask = labels_on_section > 0
    side = max(int(round(settings.tile_side_share * max(shape))), 1)

    fitted: list[tuple[TileBox, torch.Tensor]] = []
    for box in tile_boxes(shape, side, settings.tile_overlap):
        tile_mask = tissue_mask[box.window]
        if not tile_mask.any() or tile_mask.mean() < settings.tile_min_tissue_share:
            continue
        tissue_features, atlas_features = pair_features(
            contrast_tissue[box.window], atlas_on_section[box.window]
        )
        rows, columns = tissue_features.shape[2:]
        if not covers_feature_grid(tile_mask, (rows, columns)):
            continue
        field = fit_tile(
            tissue_features, atlas_features, tile_mask, atlas_mask[box.window], settings
        )
        fitted.append((box, field))

    residual = blend_tiles(shape, fitted)
    residual = spare_cortex(
        residual,
        labels_on_section,
        isocortex_ids,
        growth_px=settings.cortex_growth_px,
        fade_sigma=settings.cortex_fade_sigma,
    )
    if settings.tile_smoothing_sigma > 0:
        residual = np.asarray(
            cv2.GaussianBlur(residual, (0, 0), settings.tile_smoothing_sigma), dtype=np.float32
        )
    return residual
