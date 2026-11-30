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
boolean images of the same shape. The module constants are the limits the
docstrings refer to by name.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy import ndimage as ndi

__all__ = [
    "PointPromptPredictor",
    "SectionMasks",
    "SectionNotFoundError",
    "dark_smooth_gaps",
    "drop_specks",
    "isolate_section",
    "propose_section",
    "section_hull",
    "solid_tissue",
]

BoolImage = NDArray[np.bool_]
FloatImage = NDArray[np.float32]
GreyImage = NDArray[np.uint8]

# Proposal: where the model is clicked and which of its masks are candidates.
CLICK_GRID = 7
CLICK_SPAN = (0.15, 0.85)
PROPOSAL_SHARE_OF_IMAGE = (0.03, 0.92)
MIN_PROPOSAL_SCORE = 0.7
MIN_SECTION_SHARE_OF_IMAGE = 0.08

# Merging of further candidates into the pick.
MIN_PIECE_SHARE_OF_IMAGE = 0.01
MIN_SHAPE_GAIN = 0.01
MIN_DETACHED_SHARE_OF_IMAGE = 0.03
MAX_DETACHED_SHAPE_LOSS = 0.05
DETACHED_REACH_SHARE_OF_SHORT_SIDE = 0.02
DETACHED_BRIGHTNESS_RATIO = (0.7, 1.4)

# Hull, gaps and tissue.
BRIDGE_SHARE_OF_SHORT_SIDE = 0.06
DARK_BELOW = 0.5
SMOOTH_BELOW = 0.2
DARKEST_PERCENT = 5
MIN_GAP_SHARE_OF_HULL = 0.002
SOLID_OPENING_PX = 15
SPECK_SHARE = 0.02
MIN_TISSUE_SHARE_OF_OUTLINE = 0.85

_CONTRAST_CLIP_LIMIT = 2.0
_CONTRAST_TILES = (8, 8)
_SHAPE_SIDE = 64
_BRIGHTNESS_FLOOR = 1e-6
_SLIDE_MARGIN = 25
_CORE_MARGIN = 41
_MIN_SLIDE_SHARE_OF_IMAGE = 0.005
_BRIGHTNESS_SIGMA = 2.0
_DETAIL_SIGMA = 1.5
_TEXTURE_SIGMA = 2.0
_TEXTURE_CALM_WINDOW = 11
_GAP_EDGE_MARGIN = 9
_GAP_OPENING = 5

_PREDICT = "PointPromptPredictor.predict"


class PointPromptPredictor(Protocol):
    """The part of a promptable segmentation model that section isolation uses.

    ``segment_anything.SamPredictor`` satisfies it.

    A predictor is stateful: ``set_image`` replaces the image that every
    following ``predict`` refers to, so one predictor serves one section at a
    time and must not be shared by sections isolated concurrently.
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
    image: GreyImage, atlas_mask: BoolImage, predictor: PointPromptPredictor
) -> SectionMasks:
    """Find the section on a slide image, the tissue inside it and its gaps.

    Every candidate mask the model returns is held at the resolution of
    ``image`` until the section is picked, several per click of the grid, so
    pass the image at the resolution registration works at rather than a raw
    scan.

    Args:
        image: 8-bit grayscale slide image, bright where there is tissue.
        atlas_mask: The atlas slice the section is expected to resemble, True
            inside the brain. Any size: only its shape is compared.
        predictor: Segmentation model to prompt, already loaded.

    Returns:
        The section's masks. When less than ``MIN_TISSUE_SHARE_OF_OUTLINE`` of
        the proposed outline turns out to be tissue, the outline is redrawn
        around the tissue and the other masks are derived again from it.

    Raises:
        SectionNotFoundError: If no candidate mask could be the section, or
            the outline holds no solid tissue.
        ValueError: If ``image`` is not an 8-bit grayscale image,
            ``atlas_mask`` is not a 2-D image or is empty, or the predictor
            returns something other than its contract allows.
    """
    outline = propose_section(image, atlas_mask, predictor)
    hull, solid = _hull_and_tissue(image, outline)
    rebuilt = False
    if solid.sum() < MIN_TISSUE_SHARE_OF_OUTLINE * outline.sum():
        outline = _fill_holes(solid)
        hull, solid = _hull_and_tissue(image, outline)
        rebuilt = True
    if not solid.any():
        raise SectionNotFoundError(
            "the section outline holds no solid tissue once its gaps, thin rims and specks "
            "are removed"
        )
    return SectionMasks(
        outline=outline, hull=hull, tissue=solid, gaps=hull & ~solid, rebuilt=rebuilt
    )


def propose_section(
    image: GreyImage, atlas_mask: BoolImage, predictor: PointPromptPredictor
) -> BoolImage:
    """Pick the section out of a model's candidate masks by its resemblance to the atlas.

    The model is clicked on a ``CLICK_GRID`` by ``CLICK_GRID`` grid spanning
    ``CLICK_SPAN`` of the contrast-enhanced image. A mask is a candidate when
    the model scores it at least ``MIN_PROPOSAL_SCORE``, it covers a share of
    the image inside ``PROPOSAL_SHARE_OF_IMAGE`` and its largest connected
    piece is brighter than the rest of the image. Candidates are compared by
    shape: each mask and the atlas mask are cropped to their bounding box and
    stretched to a square, so neither size nor position matters, and the
    agreement is the overlap of the two squares. The pick is the candidate
    covering more than ``MIN_SECTION_SHARE_OF_IMAGE`` of the image with the
    highest agreement times model score.

    A section split by a dark gap comes back as separate candidates, so a
    candidate adding at least ``MIN_PIECE_SHARE_OF_IMAGE`` of the image is
    merged in when the union agrees with the atlas by more than
    ``MIN_SHAPE_GAIN`` better. A piece that has come away from the section
    shifts the union out of shape and may not improve the agreement; it is
    merged all the same when it adds at least ``MIN_DETACHED_SHARE_OF_IMAGE``
    of the image, lies within ``DETACHED_REACH_SHARE_OF_SHORT_SIDE`` of the
    image's short side of the section, has a mean brightness whose ratio to
    the section's lies inside ``DETACHED_BRIGHTNESS_RATIO``, and keeps the
    agreement within ``MAX_DETACHED_SHAPE_LOSS`` of the first pick's. Merging
    repeats until nothing more is taken in. Pieces holding less than
    ``SPECK_SHARE`` of the result are dropped.

    Args:
        image: 8-bit grayscale slide image, bright where there is tissue.
        atlas_mask: The atlas slice the section is expected to resemble.
        predictor: Segmentation model to prompt.

    Returns:
        The proposed section outline.

    Raises:
        SectionNotFoundError: If no candidate qualifies. The message counts
            the masks seen and the ones each rule turned down.
        ValueError: If ``image`` is not an 8-bit grayscale image,
            ``atlas_mask`` is not a 2-D image or is empty, or the predictor
            returns something other than its contract allows.
    """
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError(
            "the section must be an 8-bit grayscale image, "
            f"got {image.dtype} with shape {image.shape}"
        )
    atlas_mask = np.asarray(atlas_mask)
    if atlas_mask.ndim != 2:
        raise ValueError(f"the atlas mask must be a 2-D image, got shape {atlas_mask.shape}")
    atlas_mask = atlas_mask.astype(bool)
    if not atlas_mask.any():
        raise ValueError("the atlas mask is empty")

    candidates, rejections = _candidates(image, predictor)
    atlas_shape = _normalised_shape(atlas_mask)

    best: tuple[float, BoolImage] | None = None
    for mask, score in candidates:
        if mask.mean() <= MIN_SECTION_SHARE_OF_IMAGE:
            rejections.too_small_to_pick += 1
            continue
        quality = _shape_agreement(mask, atlas_shape) * score
        if best is None or quality > best[0]:
            best = (quality, mask)
    if best is None:
        raise SectionNotFoundError(rejections.describe())

    merged = _merge_pieces(best[1], [mask for mask, _ in candidates], image, atlas_shape)
    return drop_specks(merged)


def section_hull(outline: BoolImage) -> BoolImage:
    """Bridge the channels between the pieces of an outline and fill its holes.

    The outline is closed with a disc of radius ``BRIDGE_SHARE_OF_SHORT_SIDE``
    of the image's short side, wide enough to span the channel between pieces
    of a section that came apart, so that the channel lies inside the hull and
    can be found as a gap.

    Args:
        outline: Section outline.

    Returns:
        The hull, which contains the outline.
    """
    size = int(BRIDGE_SHARE_OF_SHORT_SIDE * min(outline.shape)) * 2 + 1
    # OpenCV's erosion treats everything beyond the image as foreground, so an unpadded closing
    # leaves the hull stuck to any image edge the dilation reached.
    padded = np.pad(outline.astype(np.uint8), size)
    closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, _disc(size))[size:-size, size:-size]
    return _fill_holes(closed.astype(bool) | outline)


def dark_smooth_gaps(image: GreyImage, hull: BoolImage) -> BoolImage:
    """Find the parts of a hull that are as dark and as smooth as the slide.

    Brightness and texture are each placed on a scale running from 0 at the
    slide background, sampled well outside the hull, to 1 at the tissue,
    sampled in the hull's core. A pixel is a gap when it lies below
    ``DARK_BELOW`` in brightness and below ``SMOOTH_BELOW`` in texture: dim
    tissue is textured and a bright smear is not dark, so neither counts. Gaps
    smaller than ``MIN_GAP_SHARE_OF_HULL`` of the hull are ignored.

    When the hull leaves no slide to sample, the darkest ``DARKEST_PERCENT``
    percent of the image stands in for it.

    Args:
        image: 8-bit grayscale slide image, bright where there is tissue.
        hull: Area the section would cover if it were intact.

    Returns:
        The gaps, all inside the hull. Empty when the hull has no core or its
        core is no brighter or no more textured than the slide.
    """
    hull = np.asarray(hull, dtype=bool)
    brightness, texture = _brightness_and_texture(image)
    hull_pixels = hull.astype(np.uint8)
    slide = ~cv2.dilate(hull_pixels, _disc(_SLIDE_MARGIN)).astype(bool)
    core = cv2.erode(hull_pixels, _disc(_CORE_MARGIN)).astype(bool)
    if slide.sum() < _MIN_SLIDE_SHARE_OF_IMAGE * slide.size:
        slide = brightness <= np.percentile(brightness, DARKEST_PERCENT)
    if not core.any():
        return np.zeros(hull.shape, bool)

    slide_brightness, tissue_brightness = np.median(brightness[slide]), np.median(brightness[core])
    slide_texture, tissue_texture = np.median(texture[slide]), np.median(texture[core])
    if tissue_brightness <= slide_brightness or tissue_texture <= slide_texture:
        return np.zeros(hull.shape, bool)

    dark = (brightness - slide_brightness) / (tissue_brightness - slide_brightness) < DARK_BELOW
    smooth = (texture - slide_texture) / (tissue_texture - slide_texture) < SMOOTH_BELOW
    return _substantial_gaps(dark & smooth, hull)


def solid_tissue(mask: BoolImage) -> BoolImage:
    """Reduce a mask to its solid pieces.

    An opening with a disc ``SOLID_OPENING_PX`` pixels across removes rims and
    bridges thinner than that; of what is left, pieces holding less than
    ``SPECK_SHARE`` of the total are dropped.

    Args:
        mask: Tissue mask.

    Returns:
        The mask without thin rims and specks.
    """
    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, _disc(SOLID_OPENING_PX))
    return drop_specks(opened.astype(bool))


def drop_specks(mask: BoolImage, min_share: float = SPECK_SHARE) -> BoolImage:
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


def _hull_and_tissue(image: GreyImage, outline: BoolImage) -> tuple[BoolImage, BoolImage]:
    hull = section_hull(outline)
    return hull, solid_tissue(hull & ~dark_smooth_gaps(image, hull))


@dataclass
class _Rejections:
    """How many candidate masks the model returned and how many each rule turned down."""

    seen: int = 0
    wrong_size: int = 0
    low_score: int = 0
    not_brighter: int = 0
    too_small_to_pick: int = 0

    def describe(self) -> str:
        if self.seen == 0:
            return "the predictor returned no candidate masks"
        smallest, largest = PROPOSAL_SHARE_OF_IMAGE
        return (
            f"none of the {self.seen} candidate masks could be the section: "
            f"{self.wrong_size} did not cover between {smallest:.0%} and {largest:.0%} of the "
            f"image, {self.low_score} were scored below {MIN_PROPOSAL_SCORE}, "
            f"{self.not_brighter} were no brighter than the rest of the image, and "
            f"{self.too_small_to_pick} covered no more than {MIN_SECTION_SHARE_OF_IMAGE:.0%} of "
            "the image"
        )


def _candidates(
    image: GreyImage, predictor: PointPromptPredictor
) -> tuple[list[tuple[BoolImage, float]], _Rejections]:
    """Click the model over the image and keep the masks that could be tissue, with their scores."""
    height, width = image.shape
    enhanced = cv2.createCLAHE(_CONTRAST_CLIP_LIMIT, _CONTRAST_TILES).apply(image)
    predictor.set_image(np.asarray(cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB), dtype=np.uint8))

    smallest, largest = PROPOSAL_SHARE_OF_IMAGE
    candidates: list[tuple[BoolImage, float]] = []
    rejections = _Rejections()
    for row_share in np.linspace(*CLICK_SPAN, CLICK_GRID):
        for column_share in np.linspace(*CLICK_SPAN, CLICK_GRID):
            prediction = predictor.predict(
                point_coords=np.array(
                    [[column_share * width, row_share * height]], dtype=np.float32
                ),
                point_labels=np.array([1]),
                multimask_output=True,
            )
            masks, scores = _checked_prediction(prediction, image.shape)
            for mask, score in zip(masks, scores, strict=True):
                rejections.seen += 1
                if not smallest < mask.mean() < largest:
                    rejections.wrong_size += 1
                    continue
                if score < MIN_PROPOSAL_SCORE:
                    rejections.low_score += 1
                    continue
                piece = _largest_piece(mask)
                if image[piece].mean() <= image[~piece].mean():
                    rejections.not_brighter += 1
                    continue
                candidates.append((piece, float(score)))
    return candidates, rejections


def _checked_prediction(
    prediction: object, image_shape: tuple[int, ...]
) -> tuple[NDArray[np.bool_], NDArray]:
    """Check what a predictor returned against its contract; return boolean masks and scores."""
    if not isinstance(prediction, tuple) or len(prediction) != 3:
        raise ValueError(
            f"{_PREDICT} must return (masks, scores, logits), got {type(prediction).__name__}"
        )
    masks, scores = np.asarray(prediction[0]), np.asarray(prediction[1])
    if len(masks) == 0 and scores.size == 0:
        return np.zeros((0, *image_shape), bool), scores.reshape(0)
    if masks.ndim != 3 or masks.shape[1:] != image_shape:
        raise ValueError(
            f"{_PREDICT} must return masks of shape (candidates, height, width) matching the "
            f"{image_shape} image it was given, got {masks.shape}"
        )
    if scores.shape != (len(masks),):
        raise ValueError(
            f"{_PREDICT} must return one score per mask, got {len(masks)} masks and scores of "
            f"shape {scores.shape}"
        )
    if masks.dtype == np.bool_:
        return masks, scores
    if not ((masks == 0) | (masks == 1)).all():
        raise ValueError(
            f"{_PREDICT} must return boolean or 0/1 masks, got {masks.dtype} masks with other "
            "values"
        )
    return masks.astype(bool), scores


def _largest_piece(mask: BoolImage) -> BoolImage:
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
    image: GreyImage,
    atlas_shape: BoolImage,
) -> BoolImage:
    """Grow the picked mask by every candidate that is another piece of the same section."""
    first_agreement = agreement = _shape_agreement(section, atlas_shape)
    reach = 2 * int(DETACHED_REACH_SHARE_OF_SHORT_SIDE * min(section.shape)) + 1
    dimmest, brightest = DETACHED_BRIGHTNESS_RATIO

    grew = True
    while grew:
        grew = False
        for candidate in candidates:
            added = candidate & ~section
            if added.sum() < MIN_PIECE_SHARE_OF_IMAGE * section.size:
                continue
            union = section | candidate
            union_agreement = _shape_agreement(union, atlas_shape)
            if union_agreement > agreement + MIN_SHAPE_GAIN:
                section, agreement, grew = union, union_agreement, True
                continue
            if (
                union_agreement > first_agreement - MAX_DETACHED_SHAPE_LOSS
                and added.sum() >= MIN_DETACHED_SHARE_OF_IMAGE * section.size
                and (cv2.dilate(section.astype(np.uint8), _disc(reach)).astype(bool) & added).any()
                and dimmest
                < image[added].mean() / max(image[section].mean(), _BRIGHTNESS_FLOOR)
                < brightest
            ):
                agreement = max(union_agreement, agreement - MAX_DETACHED_SHAPE_LOSS)
                section, grew = union, True
    return section


def _brightness_and_texture(image: GreyImage) -> tuple[FloatImage, FloatImage]:
    """Smoothed brightness and local texture strength of an image."""
    brightness = cv2.GaussianBlur(image, (0, 0), _BRIGHTNESS_SIGMA).astype(np.float32)
    values = image.astype(np.float32)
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
    return np.isin(pieces, 1 + np.flatnonzero(areas >= MIN_GAP_SHARE_OF_HULL * hull.sum()))


def _fill_holes(mask: BoolImage) -> BoolImage:
    return np.asarray(ndi.binary_fill_holes(mask), dtype=bool)


def _disc(size: int) -> NDArray[np.uint8]:
    """Elliptical structuring element ``size`` pixels across."""
    return np.asarray(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)), dtype=np.uint8)
