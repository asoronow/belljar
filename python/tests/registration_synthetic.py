"""A synthetic atlas slice, a section cut from it by a known map, and stand-ins for the models.

The section is the atlas slice seen through a map chosen here: an affine
transform followed by a smooth bend. A registration of the pair can therefore
be compared with the map that made it, landmark by landmark.

The same section also comes on a slide: with empty slide around it, the grain
of stained tissue on it, and a tear through it if asked for.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import torch

if TYPE_CHECKING:
    from numpy.typing import NDArray

    BoolImage = NDArray[np.bool_]
    GreyImage = NDArray[np.uint8]

ATLAS_SHAPE = (160, 140)
SECTION_SHAPE = (210, 190)

CORTEX, WHITE_MATTER, STRIATUM = 315, 2**24 + 9, 484682520
THALAMUS, VENTRICLE = 549, 73

# The structures of the synthetic slice as the structure map of an atlas holds them. The atlas
# has a cortex and no layers in it.
STRUCTURES: dict[int, dict[str, Any]] = {
    CORTEX: {"name": "Isocortex", "acronym": "CTX", "color": (0, 200, 0), "id_path": "997/315"},
    STRIATUM: {"name": "Striatum", "acronym": "STR", "color": (0, 0, 200), "id_path": "997/477"},
    THALAMUS: {"name": "Thalamus", "acronym": "TH", "color": (200, 0, 0), "id_path": "997/549"},
    VENTRICLE: {
        "name": "ventricular systems",
        "acronym": "VS",
        "color": (170, 170, 170),
        "id_path": "997/73",
    },
    WHITE_MATTER: {
        "name": "fiber tracts",
        "acronym": "FT",
        "color": (200, 200, 0),
        "id_path": "997/1009",
    },
}

# Section point -> atlas point: a stretch, a small rotation and a shift, then a bend.
STRETCH = (0.74, 0.76)
ROTATION = math.radians(3.0)
SHIFT = (6.0, -4.0)
BEND_PX = (9.0, 7.0)

FEATURE_CELL = 2
FEATURE_SIGMAS = (1.0, 2.0, 4.0)

SLIDE_MARGIN = 30
TISSUE_GRAIN = 12.0
# Slide columns emptied by the tear. They cross the ventricle.
TEAR_COLUMNS = (70, 90)


@dataclass(frozen=True, eq=False)
class SyntheticPair:
    """An atlas slice and the section cut from it.

    Attributes:
        tissue: The section image.
        mask: The section's mask.
        atlas: The atlas reference slice.
        atlas_labels: The atlas label slice.
        atlas_positions: The atlas x and y each section pixel was taken from,
            of shape (height, width, 2).
    """

    tissue: GreyImage
    mask: BoolImage
    atlas: GreyImage
    atlas_labels: NDArray[np.uint32]
    atlas_positions: NDArray[np.float32]


@dataclass(frozen=True, eq=False)
class SyntheticSlide:
    """The synthetic section on a slide.

    Attributes:
        tissue: The slide image.
        section: The section as a segmentation model outlines it: whole, with
            any tear inside the outline.
        tear: The pixels of the section emptied by the tear.
        atlas: The atlas reference slice.
        atlas_labels: The atlas label slice.
        atlas_positions: The atlas x and y each slide pixel was taken from, of
            shape (height, width, 2); meaningful inside ``section``.
    """

    tissue: GreyImage
    section: BoolImage
    tear: BoolImage
    atlas: GreyImage
    atlas_labels: NDArray[np.uint32]
    atlas_positions: NDArray[np.float32]


class ScriptedPredictor:
    """Answers every click with the same candidate masks."""

    def __init__(self, masks: list[BoolImage], scores: list[float] | None = None) -> None:
        self.masks = np.stack(masks)
        self.scores = np.array(scores or [0.9] * len(masks), np.float32)

    def set_image(self, image: NDArray[np.uint8]) -> None:
        assert image.shape == (*self.masks.shape[1:], 3)

    def predict(
        self,
        *,
        point_coords: NDArray[np.float32],
        point_labels: NDArray[np.integer],
        multimask_output: bool,
    ) -> tuple[NDArray[np.bool_], NDArray[np.float32], NDArray[np.float32]]:
        return self.masks, self.scores, np.zeros((len(self.masks), 256, 256), np.float32)


def _ellipse(
    shape: tuple[int, int], centre: tuple[float, float], axes: tuple[float, float]
) -> BoolImage:
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]]
    return ((x - centre[0]) / axes[0]) ** 2 + ((y - centre[1]) / axes[1]) ** 2 < 1.0


def atlas_slice() -> tuple[GreyImage, NDArray[np.uint32]]:
    """A brain-shaped slice with nested regions, and grey values that vary inside each region."""
    brain = _ellipse(ATLAS_SHAPE, (68, 76), (52, 60)) | _ellipse(ATLAS_SHAPE, (96, 104), (30, 34))
    labels = np.where(brain, CORTEX, 0).astype(np.uint32)
    labels[_ellipse(ATLAS_SHAPE, (68, 78), (40, 47)) & brain] = WHITE_MATTER
    labels[_ellipse(ATLAS_SHAPE, (66, 80), (33, 40)) & brain] = STRIATUM
    labels[_ellipse(ATLAS_SHAPE, (80, 96), (18, 16))] = THALAMUS
    labels[_ellipse(ATLAS_SHAPE, (50, 60), (9, 14))] = VENTRICLE

    brightness = {0: 0, CORTEX: 150, WHITE_MATTER: 70, STRIATUM: 120, THALAMUS: 175, VENTRICLE: 25}
    grey = np.zeros(ATLAS_SHAPE, np.float32)
    for label_id, level in brightness.items():
        grey[labels == label_id] = level
    rng = np.random.default_rng(11)
    texture = cv2.GaussianBlur(rng.standard_normal(ATLAS_SHAPE).astype(np.float32), (0, 0), 3.0)
    grey += 45.0 * texture / np.abs(texture).max() * brain
    atlas = np.clip(cv2.GaussianBlur(grey, (0, 0), 1.0), 0, 255).astype(np.uint8)
    return atlas, labels


def affine_parameters() -> tuple[tuple[float, float, float, float], tuple[float, float]]:
    """Matrix (row by row) and translation of the affine part of the known map."""
    cos, sin = math.cos(ROTATION), math.sin(ROTATION)
    matrix = (STRETCH[0] * cos, -STRETCH[1] * sin, STRETCH[0] * sin, STRETCH[1] * cos)
    return matrix, SHIFT


def known_map(shape: tuple[int, int] = SECTION_SHAPE, *, bend: bool = True) -> NDArray[np.float32]:
    """The atlas position of every section pixel under the known map."""
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float64)
    (xx, xy, yx, yy), (shift_x, shift_y) = affine_parameters()
    atlas_x = xx * x + xy * y + shift_x
    atlas_y = yx * x + yy * y + shift_y
    if bend:
        atlas_x = atlas_x + BEND_PX[0] * np.sin(2 * math.pi * y / shape[0])
        atlas_y = atlas_y + BEND_PX[1] * np.sin(2 * math.pi * x / shape[1])
    return np.stack([atlas_x, atlas_y], axis=-1).astype(np.float32)


def synthetic_pair(*, bend: bool = True) -> SyntheticPair:
    """Cut a section from the synthetic atlas slice through the known map."""
    atlas, labels = atlas_slice()
    positions = known_map(bend=bend)
    seen = cv2.remap(atlas, positions[..., 0], positions[..., 1], cv2.INTER_LINEAR)
    brain = cv2.remap(
        (labels > 0).astype(np.uint8), positions[..., 0], positions[..., 1], cv2.INTER_NEAREST
    )
    # A section is not stained like the atlas: its grey values follow another curve.
    stained = (255.0 * (seen.astype(np.float32) / 255.0) ** 0.8).astype(np.uint8)
    return SyntheticPair(
        tissue=stained,
        mask=brain > 0,
        atlas=atlas,
        atlas_labels=labels,
        atlas_positions=positions,
    )


def synthetic_slide(*, torn: bool) -> SyntheticSlide:
    """Lay the synthetic section on a slide, intact or torn in two.

    The section gets ``SLIDE_MARGIN`` pixels of empty slide on every side and
    grain of ``TISSUE_GRAIN`` grey levels, which is what tells tissue from
    slide. The tear empties ``TEAR_COLUMNS`` from one edge of the section to
    the other.
    """
    pair = synthetic_pair()
    section = np.pad(pair.mask, SLIDE_MARGIN)
    tear = np.zeros(section.shape, bool)
    if torn:
        tear[:, slice(*TEAR_COLUMNS)] = section[:, slice(*TEAR_COLUMNS)]
    grain = np.random.default_rng(5).normal(0.0, TISSUE_GRAIN, section.shape)
    stained = np.pad(pair.tissue, SLIDE_MARGIN) + grain
    stained[~section | tear] = 0
    margins = ((SLIDE_MARGIN, SLIDE_MARGIN), (SLIDE_MARGIN, SLIDE_MARGIN), (0, 0))
    return SyntheticSlide(
        tissue=np.clip(np.rint(stained), 0, 255).astype(np.uint8),
        section=section,
        tear=tear,
        atlas=pair.atlas,
        atlas_labels=pair.atlas_labels,
        atlas_positions=np.pad(pair.atlas_positions, margins, mode="edge"),
    )


def derivative_features(image: GreyImage, *, long_side: int | None = None) -> torch.Tensor:
    """Stand-in feature extractor: the image and its derivatives at a few scales.

    One feature vector per ``FEATURE_CELL`` pixel cell, holding the smoothed
    image and its x and y derivatives at each of ``FEATURE_SIGMAS``. It is a
    plain function of the image, the same on every call. With ``long_side``
    the image is first scaled so that its long side spans that many pixels.
    """
    if long_side is not None:
        scale = long_side / max(image.shape)
        size = (max(round(image.shape[1] * scale), 1), max(round(image.shape[0] * scale), 1))
        image = cv2.resize(image, size, interpolation=cv2.INTER_CUBIC)
    height, width = image.shape
    size = (max(width // FEATURE_CELL, 1), max(height // FEATURE_CELL, 1))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    channels = []
    for sigma in FEATURE_SIGMAS:
        smooth = cv2.GaussianBlur(small, (0, 0), sigma)
        along_y, along_x = np.gradient(smooth)
        channels += [smooth, sigma * along_x, sigma * along_y]
    return torch.from_numpy(np.stack(channels))[None]


def landmarks(mask: BoolImage, step: int = 12, margin: int = 10) -> tuple[NDArray, NDArray]:
    """Rows and columns of a grid of section pixels at least ``margin`` pixels inside the mask."""
    size = 2 * margin + 1
    core = cv2.erode(mask.astype(np.uint8), np.ones((size, size), np.uint8)).astype(bool)
    rows, columns = np.mgrid[0 : mask.shape[0] : step, 0 : mask.shape[1] : step]
    keep = core[rows, columns]
    return rows[keep], columns[keep]
