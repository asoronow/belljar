"""Find the section on a slide image and tell its tissue from its gaps.

A slide image holds more than the section: debris, neighbouring sections,
slide edges and uneven background. Isolation runs in three steps.

    proposal    A promptable segmentation model is clicked on a grid of points
                and each click returns candidate masks. The candidate shaped
                most like the atlas slice wins, and further candidates are
                merged into it when they are pieces of the same section.
    hull        The proposal with the channels between its pieces bridged and
                its holes filled: the area the section would cover if it were
                intact.
    gaps        The parts of the hull that are as dark and as smooth as the
                slide background of the same image. What remains is tissue.

The gap test also checks the proposal. A proposal that took in slide
background shows up as mostly gap, and the outline is then rebuilt from the
tissue itself.

All functions take the section as an 8-bit grayscale image in which bright
means tissue, so a brightfield image must be inverted first, and masks as
boolean images of the same shape.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import cv2
import numpy as np
from scipy import ndimage as ndi

if TYPE_CHECKING:
    from numpy.typing import NDArray

    BoolImage = NDArray[np.bool_]
    FloatImage = NDArray[np.float32]
    TissueImage = NDArray[np.uint8]

CLICK_GRID = 7
MIN_TISSUE_SHARE_OF_OUTLINE = 0.85

_CLICK_SPAN = (0.15, 0.85)
_CONTRAST_CLIP_LIMIT = 2.0
_CONTRAST_TILES = (8, 8)

_PROPOSAL_SHARE_OF_IMAGE = (0.03, 0.92)
_MIN_PROPOSAL_SCORE = 0.7
_MIN_SECTION_SHARE_OF_IMAGE = 0.08
_SHAPE_SIDE = 64

_MIN_PIECE_SHARE_OF_IMAGE = 0.01
_MIN_SHAPE_GAIN = 0.01
_MAX_DETACHED_SHAPE_LOSS = 0.05
_MIN_DETACHED_SHARE_OF_IMAGE = 0.03
_DETACHED_REACH_SHARE_OF_SHORT_SIDE = 0.02
_DETACHED_BRIGHTNESS_RATIO = (0.7, 1.4)
_BRIGHTNESS_FLOOR = 1e-6

_SPECK_SHARE = 0.02
_SOLID_OPENING = 15

_BRIDGE_SHARE_OF_SHORT_SIDE = 0.06

_SLIDE_MARGIN = 25
_CORE_MARGIN = 41
_MIN_SLIDE_SHARE_OF_IMAGE = 0.005
_DARKEST_PERCENT = 5
_BRIGHTNESS_SIGMA = 2.0
_DETAIL_SIGMA = 1.5
_TEXTURE_SIGMA = 2.0
_TEXTURE_CALM_WINDOW = 11
_DARK_BELOW = 0.5
_SMOOTH_BELOW = 0.2
_GAP_EDGE_MARGIN = 9
_GAP_OPENING = 5
_MIN_GAP_SHARE_OF_HULL = 0.002


class PointPromptPredictor(Protocol):
    """The part of a promptable segmentation model that section isolation uses.

    ``segment_anything.SamPredictor`` satisfies it.
    """

    def set_image(self, image: NDArray[np.uint8]) -> None:
        """Take the RGB image, of shape (height, width, 3), that subsequent clicks refer to."""
        ...

    def predict(
        self,
        *,
        point_coords: NDArray[np.float32],
        point_labels: NDArray[np.integer],
        multimask_output: bool,
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Segment the object under the given points.

        Args:
            point_coords: Points as (x, y) pixel coordinates, of shape (n, 2).
            point_labels: 1 for a point on the object, 0 for a point off it.
            multimask_output: Whether to return several candidate masks.

        Returns:
            ``(masks, scores, logits)``: boolean candidate masks of shape
            (candidates, height, width), the model's own quality estimate of
            each, and its low-resolution logits.
        """
        ...


class SectionNotFoundError(RuntimeError):
    """No candidate mask on the slide could be the section."""


@dataclass(frozen=True, eq=False)
class SectionMasks:
    """Where the section lies on its slide image.

    Attributes:
        outline: The section as found: one piece, or several when it came apart.
        hull: The outline with the channels between its pieces bridged and its
            holes filled.
        tissue: The part of the hull that holds tissue, without thin rims and
            specks.
        gaps: The rest of the hull: tears, holes and the channels between
            pieces. ``tissue`` and ``gaps`` together make up ``hull``.
        rebuilt: Whether the proposed outline held too much slide background
            and was replaced by one drawn around the tissue.
    """

    outline: BoolImage
    hull: BoolImage
    tissue: BoolImage
    gaps: BoolImage
    rebuilt: bool


def isolate_section(
    tissue: TissueImage, atlas_mask: BoolImage, predictor: PointPromptPredictor
) -> SectionMasks:
    """Find the section on a slide image, the tissue inside it and its gaps.

    Args:
        tissue: 8-bit grayscale slide image, bright where there is tissue.
        atlas_mask: The atlas slice the section is expected to resemble, True
            inside the brain. Any size: only its shape is compared.
        predictor: Segmentation model to prompt, already loaded.

    Returns:
        The section's masks. When less than 85% of the proposed outline turns
        out to be tissue, the outline is redrawn around the tissue and the
        other masks are derived again from it.

    Raises:
        SectionNotFoundError: If no candidate mask could be the section.
        ValueError: If ``tissue`` is not an 8-bit grayscale image or
            ``atlas_mask`` is empty.
    """
    outline = propose_section(tissue, atlas_mask, predictor)
    hull, solid = _hull_and_tissue(tissue, outline)
    rebuilt = False
    if solid.sum() < MIN_TISSUE_SHARE_OF_OUTLINE * outline.sum():
        outline = _fill_holes(solid)
        hull, solid = _hull_and_tissue(tissue, outline)
        rebuilt = True
    return SectionMasks(
        outline=outline, hull=hull, tissue=solid, gaps=hull & ~solid, rebuilt=rebuilt
    )


def propose_section(
    tissue: TissueImage, atlas_mask: BoolImage, predictor: PointPromptPredictor
) -> BoolImage:
    """Pick the section out of a model's candidate masks by its resemblance to the atlas.

    The model is clicked on a 7 x 7 grid over the contrast-enhanced image. A
    candidate is kept when the model scores it at least 0.7, it covers between
    3% and 92% of the image and its largest connected piece is brighter than
    the rest of the image. Candidates are compared by shape: each mask and the
    atlas mask are cropped to their bounding box and stretched to a square, so
    neither size nor position matters, and the agreement is the overlap of the
    two squares. The pick is the candidate covering more than 8% of the image
    with the highest agreement times model score.

    A section split by a dark gap comes back as separate candidates, so a
    candidate adding at least 1% of the image is merged in when the union
    agrees with the atlas by more than 0.01 better. A piece that has come away
    from the section shifts the union out of shape and may not improve the
    agreement; it is merged all the same when it adds at least 3% of the
    image, lies against the section, is about as bright as the section, and
    keeps the agreement within 0.05 of the first pick's. Merging repeats until
    nothing more is taken in. Pieces holding less than 2% of the result are
    dropped.

    Args:
        tissue: 8-bit grayscale slide image, bright where there is tissue.
        atlas_mask: The atlas slice the section is expected to resemble.
        predictor: Segmentation model to prompt.

    Returns:
        The proposed section outline.

    Raises:
        SectionNotFoundError: If no candidate qualifies.
        ValueError: If ``tissue`` is not an 8-bit grayscale image or
            ``atlas_mask`` is empty.
    """
    if tissue.ndim != 2 or tissue.dtype != np.uint8:
        raise ValueError(
            "the section must be an 8-bit grayscale image, "
            f"got {tissue.dtype} with shape {tissue.shape}"
        )
    atlas_mask = np.asarray(atlas_mask, dtype=bool)
    if not atlas_mask.any():
        raise ValueError("the atlas mask is empty")

    candidates = _candidates(tissue, predictor)
    atlas_shape = _normalised_shape(atlas_mask)

    best: tuple[float, BoolImage] | None = None
    for mask, score in candidates:
        if mask.mean() <= _MIN_SECTION_SHARE_OF_IMAGE:
            continue
        quality = _shape_agreement(mask, atlas_shape) * score
        if best is None or quality > best[0]:
            best = (quality, mask)
    if best is None:
        raise SectionNotFoundError(
            "no candidate mask is bright, large and confidently segmented enough to be the section"
        )

    merged = _merge_pieces(best[1], [mask for mask, _ in candidates], tissue, atlas_shape)
    return drop_specks(merged)


def section_hull(outline: BoolImage) -> BoolImage:
    """Bridge the channels between the pieces of an outline and fill its holes.

    The outline is closed with a disc 12% of the image's short side across,
    wide enough to span the channel between pieces of a section that came
    apart, so that the channel lies inside the hull and can be found as a gap.

    Args:
        outline: Section outline.

    Returns:
        The hull, which contains the outline.
    """
    size = int(_BRIDGE_SHARE_OF_SHORT_SIDE * min(outline.shape)) * 2 + 1
    # OpenCV's erosion treats everything beyond the image as foreground, so an unpadded closing
    # leaves the hull stuck to any image edge the dilation reached.
    padded = np.pad(outline.astype(np.uint8), size)
    closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, _disc(size))[size:-size, size:-size]
    return _fill_holes(closed.astype(bool) | outline)


def dark_smooth_gaps(tissue: TissueImage, hull: BoolImage) -> BoolImage:
    """Find the parts of a hull that are as dark and as smooth as the slide.

    Brightness and texture are each placed on a scale running from 0 at the
    slide background, sampled well outside the hull, to 1 at the tissue,
    sampled in the hull's core. A pixel is a gap when it lies below 0.5 in
    brightness and below 0.2 in texture: dim tissue is textured and a bright
    smear is not dark, so neither counts. Gaps smaller than 0.2% of the hull
    are ignored.

    When the hull leaves no slide to sample, the darkest 5% of the image
    stands in for it.

    Args:
        tissue: 8-bit grayscale slide image, bright where there is tissue.
        hull: Area the section would cover if it were intact.

    Returns:
        The gaps, all inside the hull. Empty when the hull has no core or its
        core is no brighter or no more textured than the slide.
    """
    hull = np.asarray(hull, dtype=bool)
    brightness, texture = _brightness_and_texture(tissue)
    hull_pixels = hull.astype(np.uint8)
    slide = ~cv2.dilate(hull_pixels, _disc(_SLIDE_MARGIN)).astype(bool)
    core = cv2.erode(hull_pixels, _disc(_CORE_MARGIN)).astype(bool)
    if slide.sum() < _MIN_SLIDE_SHARE_OF_IMAGE * slide.size:
        slide = brightness <= np.percentile(brightness, _DARKEST_PERCENT)
    if not core.any():
        return np.zeros(hull.shape, bool)

    slide_brightness, tissue_brightness = np.median(brightness[slide]), np.median(brightness[core])
    slide_texture, tissue_texture = np.median(texture[slide]), np.median(texture[core])
    if tissue_brightness <= slide_brightness or tissue_texture <= slide_texture:
        return np.zeros(hull.shape, bool)

    dark = (brightness - slide_brightness) / (tissue_brightness - slide_brightness) < _DARK_BELOW
    smooth = (texture - slide_texture) / (tissue_texture - slide_texture) < _SMOOTH_BELOW
    return _substantial_gaps(dark & smooth, hull)


def solid_tissue(mask: BoolImage) -> BoolImage:
    """Reduce a mask to its solid pieces.

    An opening removes rims and bridges thinner than 15 pixels; of what is
    left, pieces holding less than 2% of the total are dropped.

    Args:
        mask: Tissue mask.

    Returns:
        The mask without thin rims and specks.
    """
    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, _disc(_SOLID_OPENING))
    return drop_specks(opened.astype(bool))


def drop_specks(mask: BoolImage, min_share: float = _SPECK_SHARE) -> BoolImage:
    """Drop the connected pieces of a mask that hold less than a share of its area.

    A section that came apart is several pieces, so every piece of real size
    is kept rather than only the largest.

    Args:
        mask: Mask of one or more pieces.
        min_share: Smallest share of the mask's total area a piece must hold.

    Returns:
        The mask without its smallest pieces.
    """
    count, pieces, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if count <= 1:
        return np.zeros(mask.shape, bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    return np.isin(pieces, 1 + np.flatnonzero(areas >= min_share * areas.sum()))


def _hull_and_tissue(tissue: TissueImage, outline: BoolImage) -> tuple[BoolImage, BoolImage]:
    hull = section_hull(outline)
    return hull, solid_tissue(hull & ~dark_smooth_gaps(tissue, hull))


def _candidates(
    tissue: TissueImage, predictor: PointPromptPredictor
) -> list[tuple[BoolImage, float]]:
    """Click the model over the image and keep the masks that could be tissue, with their scores."""
    height, width = tissue.shape
    enhanced = cv2.createCLAHE(_CONTRAST_CLIP_LIMIT, _CONTRAST_TILES).apply(tissue)
    predictor.set_image(np.asarray(cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB), dtype=np.uint8))

    smallest, largest = _PROPOSAL_SHARE_OF_IMAGE
    candidates: list[tuple[BoolImage, float]] = []
    for row_share in np.linspace(*_CLICK_SPAN, CLICK_GRID):
        for column_share in np.linspace(*_CLICK_SPAN, CLICK_GRID):
            masks, scores, _ = predictor.predict(
                point_coords=np.array(
                    [[column_share * width, row_share * height]], dtype=np.float32
                ),
                point_labels=np.array([1]),
                multimask_output=True,
            )
            for mask, score in zip(masks, scores, strict=True):
                if not smallest < mask.mean() < largest or score < _MIN_PROPOSAL_SCORE:
                    continue
                piece = _largest_piece(mask)
                if tissue[piece].mean() <= tissue[~piece].mean():
                    continue
                candidates.append((piece, float(score)))
    return candidates


def _largest_piece(mask: NDArray) -> BoolImage:
    _, pieces, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return pieces == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])


def _normalised_shape(mask: BoolImage) -> BoolImage:
    """The mask cropped to its bounding box and stretched to a fixed square."""
    rows, columns = np.where(mask)
    crop = mask[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
    square = cv2.resize(
        crop.astype(np.uint8), (_SHAPE_SIDE, _SHAPE_SIDE), interpolation=cv2.INTER_NEAREST
    )
    return square.astype(bool)


def _shape_agreement(mask: BoolImage, atlas_shape: BoolImage) -> float:
    """Intersection over union of a mask's normalised shape with the atlas's."""
    shape = _normalised_shape(mask)
    return (shape & atlas_shape).sum() / (shape | atlas_shape).sum()


def _merge_pieces(
    section: BoolImage,
    candidates: list[BoolImage],
    tissue: TissueImage,
    atlas_shape: BoolImage,
) -> BoolImage:
    """Grow the picked mask by every candidate that is another piece of the same section."""
    first_agreement = agreement = _shape_agreement(section, atlas_shape)
    reach = 2 * int(_DETACHED_REACH_SHARE_OF_SHORT_SIDE * min(section.shape)) + 1
    dimmest, brightest = _DETACHED_BRIGHTNESS_RATIO

    grew = True
    while grew:
        grew = False
        for candidate in candidates:
            added = candidate & ~section
            if added.sum() < _MIN_PIECE_SHARE_OF_IMAGE * section.size:
                continue
            union = section | candidate
            union_agreement = _shape_agreement(union, atlas_shape)
            if union_agreement > agreement + _MIN_SHAPE_GAIN:
                section, agreement, grew = union, union_agreement, True
                continue
            if (
                union_agreement > first_agreement - _MAX_DETACHED_SHAPE_LOSS
                and added.sum() >= _MIN_DETACHED_SHARE_OF_IMAGE * section.size
                and (cv2.dilate(section.astype(np.uint8), _disc(reach)).astype(bool) & added).any()
                and dimmest
                < tissue[added].mean() / max(tissue[section].mean(), _BRIGHTNESS_FLOOR)
                < brightest
            ):
                agreement = max(union_agreement, agreement - _MAX_DETACHED_SHAPE_LOSS)
                section, grew = union, True
    return section


def _brightness_and_texture(tissue: TissueImage) -> tuple[FloatImage, FloatImage]:
    """Smoothed brightness and local texture strength of an image."""
    brightness = cv2.GaussianBlur(tissue, (0, 0), _BRIGHTNESS_SIGMA).astype(np.float32)
    values = tissue.astype(np.float32)
    detail = values - cv2.GaussianBlur(values, (0, 0), _DETAIL_SIGMA)
    texture = np.sqrt(cv2.GaussianBlur(detail * detail, (0, 0), _TEXTURE_SIGMA))
    # Each pixel takes the calmest texture nearby, so that the sharp edge of the tissue does not
    # make a narrow gap look textured.
    calmest = cv2.erode(texture, _disc(_TEXTURE_CALM_WINDOW))
    return brightness, np.asarray(calmest, dtype=np.float32)


def _substantial_gaps(gaps: BoolImage, hull: BoolImage) -> BoolImage:
    """Keep the gaps that lie clear of the hull's edge and are large enough to matter."""
    interior = cv2.erode(hull.astype(np.uint8), _disc(_GAP_EDGE_MARGIN)).astype(bool)
    opened = cv2.morphologyEx(
        (gaps & interior).astype(np.uint8), cv2.MORPH_OPEN, _disc(_GAP_OPENING)
    )
    _, pieces, stats, _ = cv2.connectedComponentsWithStats(opened)
    areas = stats[1:, cv2.CC_STAT_AREA]
    return np.isin(pieces, 1 + np.flatnonzero(areas >= _MIN_GAP_SHARE_OF_HULL * hull.sum()))


def _fill_holes(mask: BoolImage) -> BoolImage:
    return np.asarray(ndi.binary_fill_holes(mask), dtype=bool)


def _disc(size: int) -> NDArray[np.uint8]:
    """Elliptical structuring element ``size`` pixels across."""
    return np.asarray(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)), dtype=np.uint8)
