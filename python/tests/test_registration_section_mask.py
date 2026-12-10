"""Section isolation on synthetic slides, with a stand-in for the segmentation model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest
from scipy import ndimage as ndi

from belljar.registration.section_mask import (
    SectionMasks,
    SectionNotFoundError,
    isolate_section,
    propose_section,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    BoolImage = NDArray[np.bool_]

CANVAS = (400, 500)
CENTRE = (250, 200)
SECTION_AXES = (140, 110)

VOID, SLIDE, HALO, TISSUE, DEBRIS = 0, 30, 60, 150, 250
BAND_EDGES = (15, 45, 100, 215)
NOISE_SIGMA = {VOID: 0.0, SLIDE: 1.5, HALO: 1.5, TISSUE: 15.0, DEBRIS: 0.0}


class ComponentPredictor:
    """Answers a click with the connected region of the brightness band under it.

    The bands come from a thresholded copy of the slide. Each click gets three
    candidates, as the real model gives: the region itself, the region with its
    holes filled, and every pixel of the image in the same band.
    """

    SCORES = (0.95, 0.9, 0.8)

    def __init__(self, bands: NDArray[np.integer]) -> None:
        self.bands = bands
        self.image: NDArray[np.uint8] | None = None
        self.clicks: list[tuple[float, float]] = []

    def set_image(self, image: NDArray[np.uint8]) -> None:
        assert image.dtype == np.uint8
        assert image.shape == (*self.bands.shape, 3)
        self.image = image

    def predict(
        self,
        *,
        point_coords: NDArray[np.float32],
        point_labels: NDArray[np.integer],
        multimask_output: bool,
    ) -> tuple[NDArray[np.bool_], NDArray[np.float32], NDArray[np.float32]]:
        assert self.image is not None, "set_image must come first"
        assert multimask_output
        assert point_coords.shape == (1, 2)
        assert point_labels.tolist() == [1]
        x, y = (float(value) for value in point_coords[0])
        self.clicks.append((x, y))

        row, column = int(y), int(x)
        same_band = self.bands == self.bands[row, column]
        _, components = cv2.connectedComponents(same_band.astype(np.uint8))
        region = components == components[row, column]
        masks = np.stack([region, ndi.binary_fill_holes(region), same_band])
        return masks, np.array(self.SCORES, np.float32), np.zeros((3, 256, 256), np.float32)


def _ellipse(
    shape: tuple[int, int], centre: tuple[int, int], axes: tuple[int, int], angle: float = 0.0
) -> BoolImage:
    canvas = np.zeros(shape, np.uint8)
    cv2.ellipse(canvas, centre, axes, angle, 0, 360, 1, -1)
    return canvas.astype(bool)


def _render(design: NDArray[np.uint8], seed: int = 0) -> NDArray[np.uint8]:
    """Turn a design of flat levels into an image: tissue is textured, the slide is smooth."""
    rng = np.random.default_rng(seed)
    image = design.astype(np.float64)
    for level, sigma in NOISE_SIGMA.items():
        image += (design == level) * rng.normal(0, 1, design.shape) * sigma
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def _bands(design: NDArray[np.uint8], edges: tuple[int, ...] = BAND_EDGES) -> NDArray[np.intp]:
    return np.digitize(design, edges)


def _iou(a: BoolImage, b: BoolImage) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def _isolate(
    design: NDArray[np.uint8], atlas_mask: BoolImage, edges: tuple[int, ...] = BAND_EDGES
) -> SectionMasks:
    return isolate_section(_render(design), atlas_mask, ComponentPredictor(_bands(design, edges)))


@pytest.fixture
def section() -> BoolImage:
    return _ellipse(CANVAS, CENTRE, SECTION_AXES)


@pytest.fixture
def atlas_mask() -> BoolImage:
    """The same outline as the section at another size, as an atlas slice would be."""
    return _ellipse((330, 420), (210, 165), (196, 154))


@pytest.fixture
def design(section: BoolImage) -> NDArray[np.uint8]:
    return _design(section)


class TestIsolateSection:
    def test_hole_as_dark_and_smooth_as_the_slide_is_reported_as_a_gap(
        self, design: NDArray[np.uint8], section: BoolImage, atlas_mask: BoolImage
    ) -> None:
        hole = _ellipse(CANVAS, (CENTRE[0] + 30, CENTRE[1] - 10), (40, 25), 30)
        design[hole] = SLIDE

        masks = _isolate(design, atlas_mask)

        assert _iou(masks.gaps, hole) > 0.8
        assert _iou(masks.hull, section) > 0.95
        assert _iou(masks.tissue, section & ~hole) > 0.95
        assert not (masks.tissue & masks.gaps).any()
        np.testing.assert_array_equal(masks.tissue | masks.gaps, masks.hull)
        assert not masks.rebuilt


class TestProposeSection:
    def test_no_usable_proposal_raises(self, atlas_mask: BoolImage) -> None:
        blank = np.full(CANVAS, SLIDE, np.uint8)

        with pytest.raises(
            SectionNotFoundError,
            match="none of the 147 candidate masks .* 147 did not cover between 3% and 92%",
        ):
            propose_section(blank, atlas_mask, ComponentPredictor(_bands(blank)))


def _design(tissue: BoolImage) -> NDArray[np.uint8]:
    design = np.full(tissue.shape, SLIDE, np.uint8)
    design[tissue] = TISSUE
    return design
