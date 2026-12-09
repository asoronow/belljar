"""Find where a section came apart and cut the atlas slice there.

An atlas slice is whole and a section may not be: it tears, its pieces drift
apart, parts of it stay behind on the blade. Registered to a whole atlas
slice, such a section gets atlas tissue laid over its empty slide, and the
tissue next to the tear is stretched to make room for it. Erasing the atlas
along the tear lets the atlas slice come apart where the section did.

    damage      The atlas tissue a registration laid on empty slide, as a
                share of the tissue. Ventricles do not count: a ventricle is
                empty in the section and labelled in the atlas, and both are
                right.
    cut         The torn pixels carried into the atlas slice, closed into
                bands, and each band thinned to a line along the darkest
                atlas it covers, where fissures lie.
    fit         How well the labelled area of a registration covers the
                tissue: what a registration to the cut atlas is compared with
                a registration to the whole one on.
    choice      Which registration the labels are taken from. Two
                registrations to the cut atlas are compared with each other
                on how much of the tissue's brightness their labels explain,
                which fit does not see.

Masks are boolean images, section masks on the section grid and the cut on
the atlas grid. Positions are (x, y) in pixels and shapes (height, width).
The module constants are the limits the docstrings refer to by name. Those
that measure the atlas slice are in micrometres, and :class:`CutLengths` holds
them in pixels of one atlas slice, so that the cut of a coarser atlas is as
wide in the brain as that of a finer one. A section image states no pixel
size, so the one limit applied on the section grid is in its pixels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, TypeVar

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.graph import route_through_array
from skimage.morphology import skeletonize

from belljar.registration.labels import displacement_field

if TYPE_CHECKING:
    import SimpleITK as sitk
    from numpy.typing import NDArray

    from belljar.registration.section_mask import SectionMasks

    BoolImage = NDArray[np.bool_]
    GreyImage = NDArray[np.uint8]

__all__ = [
    "CUT_CLOSING_UM",
    "CUT_WIDTH_UM",
    "MIN_BAND_UM2",
    "MIN_SKELETON_UM",
    "RIDGE_SIGMA_UM",
    "VENTRICLE_MARGIN_PX",
    "VENTRICLE_MARGIN_UM",
    "Candidate",
    "CutLengths",
    "apply_cut",
    "clear_gaps",
    "cut_band",
    "damage_share",
    "locate_cut",
    "map_to_atlas",
    "near_ventricles",
    "pick_candidate",
    "thin_cut",
    "tissue_fit",
    "torn_tissue",
]

VENTRICLE_MARGIN_PX = 19
"""Width of the margin around a ventricle label on the section grid, in section pixels."""

VENTRICLE_MARGIN_UM = 190.0
CUT_CLOSING_UM = 70.0
CUT_WIDTH_UM = 50.0
MIN_BAND_UM2 = 6000.0
MIN_SKELETON_UM = 80.0
RIDGE_SIGMA_UM = 15.0

_GREY_LEVELS_PER_STEP = 16.0
_OUTSIDE_BAND_COST = 1e6

_LabelT = TypeVar("_LabelT", bound=np.integer)


@dataclass(frozen=True)
class CutLengths:
    """The limits of the atlas cut in pixels of one atlas slice.

    Attributes:
        ventricle_margin: ``VENTRICLE_MARGIN_UM``, the width of the margin
            around a ventricle label.
        closing: ``CUT_CLOSING_UM``, the side of the square the hits are
            closed with.
        width: ``CUT_WIDTH_UM``, the width of the cut line.
        min_band: ``MIN_BAND_UM2``, the area under which a band is dropped.
        min_skeleton: ``MIN_SKELETON_UM``, the length of skeleton under which
            a band is kept whole.
        ridge_sigma: ``RIDGE_SIGMA_UM``, the smoothing of the atlas the cut
            line is routed over.
    """

    ventricle_margin: int
    closing: int
    width: int
    min_band: float
    min_skeleton: float
    ridge_sigma: float

    @classmethod
    def for_pixel(cls, pixel_um: float) -> CutLengths:
        """Convert the limits to the pixels of an atlas slice.

        A width a kernel is built from is the odd number of pixels nearest to
        it, so that the kernel has a centre, and at least one pixel.

        Args:
            pixel_um: Size of a pixel of the atlas slice, in micrometres.

        Raises:
            ValueError: If ``pixel_um`` is not a positive, finite number.
        """
        if not (math.isfinite(pixel_um) and pixel_um > 0):
            raise ValueError(
                f"the pixel of an atlas slice measures {pixel_um} micrometres, which is not a "
                "positive number"
            )
        return cls(
            ventricle_margin=_odd_pixels(VENTRICLE_MARGIN_UM, pixel_um),
            closing=_odd_pixels(CUT_CLOSING_UM, pixel_um),
            width=_odd_pixels(CUT_WIDTH_UM, pixel_um),
            min_band=MIN_BAND_UM2 / pixel_um**2,
            min_skeleton=MIN_SKELETON_UM / pixel_um,
            ridge_sigma=RIDGE_SIGMA_UM / pixel_um,
        )


def _odd_pixels(length_um: float, pixel_um: float) -> int:
    """The odd number of pixels nearest to a length, the larger of two that are as near."""
    return max(2 * math.floor((length_um / pixel_um - 1) / 2 + 0.5) + 1, 1)


class Candidate(str, Enum):
    """The registrations of one section that its labels may be taken from.

    Attributes:
        FIRST: To the whole atlas slice.
        CUT: To the cut atlas slice, from the affine of ``FIRST``.
        CUT_REFIT: To the cut atlas slice, with the affine fitted again.
    """

    FIRST = "first"
    CUT = "cut"
    CUT_REFIT = "cut_refit"


def near_ventricles(
    labels: NDArray[np.integer], ventricle_ids: NDArray[np.integer], margin: int
) -> BoolImage:
    """Mark the ventricle labels of a label image with a margin around them.

    Args:
        labels: Label image, on either grid.
        ventricle_ids: Structure ids of the ventricular system.
        margin: Width of the margin in pixels of ``labels``:
            ``VENTRICLE_MARGIN_PX`` on the section grid, the
            ``ventricle_margin`` of :class:`CutLengths` on the atlas grid.

    Returns:
        The pixels inside a disc ``margin`` pixels across centred on any
        ventricle label.
    """
    ventricles = np.isin(labels, ventricle_ids).astype(np.uint8)
    return cv2.dilate(ventricles, _disc(margin)).astype(bool)


def torn_tissue(
    labels: NDArray[np.integer], masks: SectionMasks, ventricle_ids: NDArray[np.integer]
) -> BoolImage:
    """Find the atlas tissue a registration laid on empty slide.

    A pixel is torn when it is a gap of the section, lies inside the section
    outline with its holes filled, carries a label, and is not near a
    ventricle label as :func:`near_ventricles` marks them with a margin of
    ``VENTRICLE_MARGIN_PX``. A channel between
    pieces that the outline does not enclose is not counted.

    Args:
        labels: Labels a registration carried onto the section grid, before
            any are taken off the gaps.
        masks: The section's masks.
        ventricle_ids: Structure ids of the ventricular system.

    Returns:
        The torn pixels, on the section grid.
    """
    enclosed = np.asarray(ndi.binary_fill_holes(masks.outline), dtype=bool)
    near = near_ventricles(labels, ventricle_ids, VENTRICLE_MARGIN_PX)
    return masks.gaps & enclosed & (labels > 0) & ~near


def damage_share(torn: BoolImage, tissue: BoolImage) -> float:
    """Express torn pixels as a share of the tissue area.

    Args:
        torn: What :func:`torn_tissue` returned.
        tissue: The section's tissue mask.

    Returns:
        Torn area over tissue area; 0 when there is no tissue.
    """
    return float(torn.sum() / max(tissue.sum(), 1))


def map_to_atlas(
    mask: BoolImage, transform: sitk.Transform, atlas_shape: tuple[int, int]
) -> BoolImage:
    """Carry the pixels of a section mask into the atlas slice.

    Each pixel marks the atlas pixel nearest to where the transform sends it.
    Where the transform stretches the section the marks lie apart, so the
    result is a scatter of hits and not a filled region.

    Args:
        mask: Mask on the section grid.
        transform: Section point -> atlas point.
        atlas_shape: Shape of the atlas slice.

    Returns:
        The atlas pixels hit. Pixels sent outside the atlas slice are dropped.
    """
    rows, columns = np.nonzero(mask)
    shifts = displacement_field(transform, (mask.shape[0], mask.shape[1]))
    atlas_x = np.round(columns + shifts[rows, columns, 0]).astype(int)
    atlas_y = np.round(rows + shifts[rows, columns, 1]).astype(int)
    height, width = atlas_shape
    inside = (atlas_x >= 0) & (atlas_x < width) & (atlas_y >= 0) & (atlas_y < height)
    hits = np.zeros(atlas_shape, bool)
    hits[atlas_y[inside], atlas_x[inside]] = True
    return hits


def cut_band(
    hits: BoolImage,
    atlas_labels: NDArray[np.integer],
    ventricle_ids: NDArray[np.integer],
    lengths: CutLengths,
) -> BoolImage:
    """Close scattered hits into bands of atlas tissue that may be cut.

    The hits are closed with a square ``lengths.closing`` pixels across. Only
    labelled atlas pixels are kept, and none near an atlas ventricle as
    :func:`near_ventricles` marks them with a margin of
    ``lengths.ventricle_margin``: a gap that lands on a ventricle is anatomy,
    and the atlas already holds no tissue there.

    Args:
        hits: What :func:`map_to_atlas` returned.
        atlas_labels: Atlas label slice.
        ventricle_ids: Structure ids of the ventricular system.
        lengths: The limits of the cut in pixels of the atlas slice.

    Returns:
        The bands, on the atlas grid.
    """
    kernel = np.ones((lengths.closing, lengths.closing), np.uint8)
    closed = cv2.morphologyEx(hits.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
    near = near_ventricles(atlas_labels, ventricle_ids, lengths.ventricle_margin)
    return closed & (atlas_labels > 0) & ~near


def thin_cut(band: BoolImage, atlas: GreyImage, lengths: CutLengths) -> BoolImage:
    """Thin each band to a line along the darkest atlas it covers.

    A tear follows the weak places of the tissue, the fissures and the edges
    of ventricles, and those are dark in the atlas. Each connected band is
    reduced to its skeleton, the two skeleton pixels farthest apart are taken
    as its ends, and the ends are joined by the path through the band that
    costs least, where a step costs more the brighter the smoothed atlas is
    under it. The path is widened to ``lengths.width`` pixels and kept inside
    the band.

    Bands of fewer than ``lengths.min_band`` pixels are dropped. A band whose
    skeleton holds fewer than ``lengths.min_skeleton`` pixels has no line to
    follow and is kept whole.

    Args:
        band: Atlas pixels that may be cut, in one or more connected bands.
        atlas: 8-bit atlas reference slice.
        lengths: The limits of the cut in pixels of the atlas slice.

    Returns:
        The cut, on the atlas grid and inside ``band``.
    """
    count, bands, stats, _ = cv2.connectedComponentsWithStats(band.astype(np.uint8))
    smoothed = cv2.GaussianBlur(atlas, (0, 0), lengths.ridge_sigma).astype(np.float32)
    step_cost = 1.0 + smoothed / _GREY_LEVELS_PER_STEP
    cut = np.zeros(band.shape, bool)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] < lengths.min_band:
            continue
        piece = bands == index
        skeleton = np.argwhere(skeletonize(piece))
        if len(skeleton) < lengths.min_skeleton:
            cut |= piece
            continue
        from_centre = ((skeleton - skeleton.mean(axis=0)) ** 2).sum(axis=1)
        start = skeleton[np.argmax(from_centre)]
        end = skeleton[np.argmax(((skeleton - start) ** 2).sum(axis=1))]
        cost = np.where(piece, step_cost, np.float32(_OUTSIDE_BAND_COST))
        path, _ = route_through_array(cost, tuple(start), tuple(end), fully_connected=True)
        line = np.zeros(band.shape, np.uint8)
        line[tuple(np.transpose(path))] = 1
        cut |= cv2.dilate(line, _disc(lengths.width)).astype(bool) & piece
    return cut


def locate_cut(
    torn: BoolImage,
    transform: sitk.Transform,
    atlas: GreyImage,
    atlas_labels: NDArray[np.integer],
    ventricle_ids: NDArray[np.integer],
    lengths: CutLengths,
) -> BoolImage:
    """Find the cut of the atlas slice that the torn pixels of a section call for.

    Runs :func:`map_to_atlas`, :func:`cut_band` and :func:`thin_cut` in a row.

    Args:
        torn: What :func:`torn_tissue` returned.
        transform: Section point -> atlas point.
        atlas: 8-bit atlas reference slice.
        atlas_labels: Atlas label slice matching ``atlas``.
        ventricle_ids: Structure ids of the ventricular system.
        lengths: The limits of the cut in pixels of the atlas slice.

    Returns:
        The cut, on the atlas grid; empty when the torn pixels call for none.
    """
    hits = map_to_atlas(torn, transform, (atlas.shape[0], atlas.shape[1]))
    return thin_cut(cut_band(hits, atlas_labels, ventricle_ids, lengths), atlas, lengths)


def apply_cut(
    atlas: GreyImage, atlas_labels: NDArray[_LabelT], cut: BoolImage
) -> tuple[GreyImage, NDArray[_LabelT]]:
    """Erase an atlas slice and its labels along a cut.

    Args:
        atlas: 8-bit atlas reference slice.
        atlas_labels: Atlas label slice matching ``atlas``.
        cut: Atlas pixels to erase.

    Returns:
        Copies of ``atlas`` and ``atlas_labels``, both zero on the cut.
    """
    return np.where(cut, 0, atlas).astype(np.uint8), _without(atlas_labels, cut)


def tissue_fit(labels: NDArray[np.integer], tissue: BoolImage) -> float:
    """Measure how well the labelled area of a registration covers the tissue.

    Args:
        labels: Labels on the section grid, as the registration carried them
            over: with none taken off the gaps.
        tissue: The section's tissue mask.

    Returns:
        Dice coefficient of the labelled area and the tissue, in [0, 1]; 0
        when both are empty.
    """
    labelled = labels > 0
    return float(2 * (labelled & tissue).sum() / max(labelled.sum() + tissue.sum(), 1))


def pick_candidate(
    *,
    fit_first: float,
    fit_cut: float,
    fit_cut_refit: float,
    explained_cut: float | None,
    explained_cut_refit: float | None,
    margin: float,
) -> Candidate:
    """Choose the registration a section's labels are taken from.

    Of the two registrations to the cut atlas, the one whose labels explain
    more of the tissue's brightness is considered, the one that kept the
    affine when they explain alike. Fit cannot tell the two apart: it sees
    only how much of the tissue is covered, and labels in a wrong pose can
    cover the tissue as well as labels in the right one. When the brightness
    explained is unknown for either, the better fitting one is considered, the
    one that kept the affine when they fit alike.

    The registration considered replaces the one to the whole atlas unless
    its own fit is worse than ``fit_first`` by more than ``margin``. The fit
    of the other registration to the cut atlas plays no part in that.

    Args:
        fit_first: :func:`tissue_fit` of the registration to the whole atlas.
        fit_cut: Fit of the registration to the cut atlas that kept the affine.
        fit_cut_refit: Fit of the one that fitted the affine again.
        explained_cut: Share of the tissue's brightness variance explained by
            the labels of the registration that kept the affine; None when it
            cannot be measured.
        explained_cut_refit: The same for the one that fitted the affine again.
        margin: How far the fit of the registration considered may fall below
            ``fit_first``.

    Returns:
        The candidate to use.
    """
    if explained_cut is None or explained_cut_refit is None:
        kept_affine_wins = fit_cut >= fit_cut_refit
    else:
        kept_affine_wins = explained_cut >= explained_cut_refit
    if kept_affine_wins:
        considered, fit = Candidate.CUT, fit_cut
    else:
        considered, fit = Candidate.CUT_REFIT, fit_cut_refit
    return considered if fit >= fit_first - margin else Candidate.FIRST


def clear_gaps(
    labels: NDArray[_LabelT], gaps: BoolImage, ventricle_ids: NDArray[np.integer]
) -> NDArray[_LabelT]:
    """Take the labels off the gaps of a section, ventricle labels aside.

    Args:
        labels: Labels on the section grid.
        gaps: The section's gap mask.
        ventricle_ids: Structure ids of the ventricular system, which stay
            where they are.

    Returns:
        A copy of ``labels``, zero on every gap pixel that held another label
        than a ventricle's.
    """
    return _without(labels, gaps & ~np.isin(labels, ventricle_ids))


def _without(labels: NDArray[_LabelT], mask: BoolImage) -> NDArray[_LabelT]:
    cleared = labels.copy()
    cleared[mask] = 0
    return cleared


def _disc(size: int) -> NDArray[np.uint8]:
    """Elliptical structuring element ``size`` pixels across."""
    return np.asarray(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)), dtype=np.uint8)
