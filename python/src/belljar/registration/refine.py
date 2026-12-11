"""Refinement of a registration: the labels of a section through a corrected map.

A registration is tabulated as a dense map, the atlas position of every
section pixel, and the map is corrected in two steps, each fitted on the
atlas as the map before it lays it on the section.

    tiles    A residual fitted tile by tile on magnified features, everywhere
             but over the cortex: :mod:`belljar.registration.refine_tiles`.
    laminar  A shift along cortical depth fitted on brightness, inside the
             cortex only: :mod:`belljar.registration.refine_laminar`.

A step yields a residual ``r`` in section pixels, and the corrected map sends
the section pixel ``p`` to where the map before it sent ``p + r(p)``. The
labels are then looked up through the corrected map and smoothed by the vote
that smooths the labels of a registration. The corrected map is handed back
with them.

:func:`label_refiner` builds the refinement once, for the feature extractor
and the atlas at hand, in the form
:func:`belljar.registration.section.align_section` takes it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from belljar.config import RefinementConfig
from belljar.registration._section_grid import require_grey
from belljar.registration.labels import dense_map, sample_labels, smooth_labels
from belljar.registration.refine_laminar import laminar_residual
from belljar.registration.refine_tiles import magnified_pair_features, tile_residual
from belljar.registration.section import Refinement

if TYPE_CHECKING:
    import SimpleITK as sitk
    from numpy.typing import NDArray

    from belljar.atlas.structure_groups import StructureGroups
    from belljar.registration.features import FeatureExtractor

    BoolImage = NDArray[np.bool_]
    GreyImage = NDArray[np.uint8]

__all__ = ["SectionRefiner", "label_refiner", "sample_image", "shift_map"]


def shift_map(positions: NDArray[np.float32], residual: NDArray[np.float32]) -> NDArray[np.float32]:
    """Correct a dense map by a residual: read the map at every pixel shifted by the residual.

    The map is interpolated linearly between pixels, and a pixel shifted off
    the image reads the map at the nearest pixel of its edge.

    Args:
        positions: Atlas x and y of each section pixel, of shape
            (height, width, 2), as
            :func:`belljar.registration.labels.dense_map` returns.
        residual: The x and y shift of each section pixel in pixels, of the
            same shape.

    Returns:
        The corrected map, of the same shape.

    Raises:
        ValueError: If ``positions`` is not of shape (height, width, 2) or
            ``residual`` is of another shape.
    """
    _require_map(positions)
    if residual.shape != positions.shape:
        raise ValueError(
            f"the residual has shape {residual.shape} but the dense map has shape {positions.shape}"
        )
    y, x = np.mgrid[0 : positions.shape[0], 0 : positions.shape[1]].astype(np.float32)
    shifted = cv2.remap(
        positions,
        x + residual[..., 0],
        y + residual[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return np.asarray(shifted, dtype=np.float32)


def sample_image(atlas: GreyImage, positions: NDArray[np.float32]) -> GreyImage:
    """Lay an atlas image on the section grid through a dense map.

    Args:
        atlas: 8-bit atlas reference slice.
        positions: Atlas x and y of each section pixel, of shape
            (height, width, 2).

    Returns:
        The atlas grey value at each section pixel's atlas position,
        interpolated linearly; 0 for positions outside the atlas slice.

    Raises:
        ValueError: If ``positions`` is not of shape (height, width, 2).
    """
    _require_map(positions)
    sampled = cv2.remap(atlas, positions[..., 0], positions[..., 1], cv2.INTER_LINEAR)
    return np.asarray(sampled, dtype=np.uint8)


class SectionRefiner:
    """The refinement of registrations to one atlas, with one feature extractor.

    Calling it refines the registration chosen for a section and returns the
    section's labels with the corrected map, as
    :class:`belljar.registration.section.LabelRefiner` asks.
    """

    def __init__(
        self,
        extractor: FeatureExtractor,
        groups: StructureGroups,
        settings: RefinementConfig | None = None,
    ) -> None:
        """Set the refinement up.

        Args:
            extractor: Feature extractor; tiles are described with it at
                ``settings.tile_long_side``.
            groups: Structure id groups of the atlas the sections are
                registered to. The isocortex, its layer 1 and its layer 6 are
                read. With an atlas that has none of them the cortex is not
                told apart: tiles are fitted everywhere and no laminar shift
                is.
            settings: Refinement settings; the defaults when omitted.
                ``enabled`` is not read here: :func:`label_refiner` builds no
                refiner when it is off.
        """
        self._settings = RefinementConfig() if settings is None else settings
        self._pair_features = magnified_pair_features(
            extractor, self._settings.tile_long_side, self._settings.tile_feature_components
        )
        self._isocortex_ids = groups.isocortex
        self._layer_1_ids = groups.layer_1
        self._layer_6_ids = groups.layer_6

    def __call__(
        self,
        tissue: GreyImage,
        atlas: GreyImage,
        atlas_labels: NDArray[np.uint32],
        transform: sitk.Transform,
        tissue_mask: BoolImage,
        label_vote_sigma: float,
    ) -> Refinement:
        """Refine a registration and carry the labels over.

        Args:
            tissue: 8-bit grayscale section image, bright where there is
                tissue.
            atlas: Atlas reference slice that ``transform`` maps into.
            atlas_labels: Atlas label slice matching ``atlas``.
            transform: Section point -> atlas point, as registered.
            tissue_mask: The section's solid tissue.
            label_vote_sigma: Width in pixels of the vote that smooths the
                labels.

        Returns:
            The labels on the section grid, of the dtype of ``atlas_labels``,
            with the corrected map they were looked up through.

        Raises:
            ValueError: As :meth:`refine_map` raises.
        """
        require_grey(tissue, "section")
        positions = dense_map(transform, (tissue.shape[0], tissue.shape[1]))
        refined = self.refine_map(tissue, atlas, atlas_labels, positions, tissue_mask)
        return Refinement(
            labels=smooth_labels(sample_labels(atlas_labels, refined), label_vote_sigma),
            positions=refined,
        )

    def refine_map(
        self,
        tissue: GreyImage,
        atlas: GreyImage,
        atlas_labels: NDArray[np.integer],
        positions: NDArray[np.float32],
        tissue_mask: BoolImage,
    ) -> NDArray[np.float32]:
        """Correct the dense map of a registration by the tile step, then the laminar step.

        Args:
            tissue: 8-bit grayscale section image, bright where there is
                tissue.
            atlas: Atlas reference slice the map points into.
            atlas_labels: Atlas label slice matching ``atlas``.
            positions: Atlas x and y of each section pixel, of shape
                (height, width, 2).
            tissue_mask: The section's solid tissue.

        Returns:
            The corrected map, of the shape of ``positions``.

        Raises:
            ValueError: If ``tissue`` or ``atlas`` is not an 8-bit grayscale
                image, ``atlas_labels`` does not have the shape of ``atlas``
                or is not an integer image, ``positions`` is not a dense map
                of the section, or ``tissue_mask`` is not a boolean image of
                the section's shape.
        """
        require_grey(tissue, "section")
        require_grey(atlas, "atlas slice")
        if atlas_labels.shape != atlas.shape:
            raise ValueError(
                f"the atlas labels have shape {atlas_labels.shape} but the atlas slice has "
                f"shape {atlas.shape}"
            )
        if positions.shape != (*tissue.shape, 2):
            raise ValueError(
                f"the dense map has shape {positions.shape} but the section has shape "
                f"{tissue.shape}"
            )
        positions = shift_map(
            positions,
            tile_residual(
                tissue,
                sample_image(atlas, positions),
                sample_labels(atlas_labels, positions),
                tissue_mask,
                pair_features=self._pair_features,
                isocortex_ids=self._isocortex_ids,
                settings=self._settings,
            ),
        )
        return shift_map(
            positions,
            laminar_residual(
                tissue,
                sample_image(atlas, positions),
                sample_labels(atlas_labels, positions),
                tissue_mask,
                isocortex_ids=self._isocortex_ids,
                layer_1_ids=self._layer_1_ids,
                layer_6_ids=self._layer_6_ids,
                settings=self._settings,
            ),
        )


def label_refiner(
    extractor: FeatureExtractor,
    groups: StructureGroups,
    settings: RefinementConfig | None = None,
) -> SectionRefiner | None:
    """Build the refinement the settings ask for, to hand to an alignment.

    Args:
        extractor: Feature extractor, the one the sections are registered
            with.
        groups: Structure id groups of the atlas the sections are registered
            to.
        settings: Refinement settings; the defaults when omitted.

    Returns:
        The refiner, or None when ``settings.enabled`` is off: an alignment
        handed None keeps the labels and the map of its registration.
    """
    if settings is None:
        settings = RefinementConfig()
    if not settings.enabled:
        return None
    return SectionRefiner(extractor, groups, settings)


def _require_map(positions: NDArray) -> None:
    if positions.ndim != 3 or positions.shape[2] != 2:
        raise ValueError(f"the dense map must have shape (height, width, 2), got {positions.shape}")
