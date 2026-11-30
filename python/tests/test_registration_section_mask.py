"""Section isolation on synthetic slides, with a stand-in for the segmentation model."""

from __future__ import annotations

import typing
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest
from scipy import ndimage as ndi

from belljar.registration.section_mask import (
    SectionMasks,
    SectionNotFoundError,
    dark_smooth_gaps,
    drop_specks,
    isolate_section,
    propose_section,
    section_hull,
    solid_tissue,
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

# (x, y, radius); the first two lie under points of the click grid.
DEBRIS_SPOTS = (
    (75, 340, 6),
    (425, 60, 6),
    (455, 350, 4),
    (40, 250, 5),
    (250, 40, 4),
    (470, 200, 5),
)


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


class FixedAnswerPredictor:
    """Answers every click with whatever it was built with, checked or not."""

    def __init__(self, answer: object) -> None:
        self.answer = answer

    def set_image(self, image: NDArray[np.uint8]) -> None:
        pass

    def predict(
        self,
        *,
        point_coords: NDArray[np.float32],
        point_labels: NDArray[np.integer],
        multimask_output: bool,
    ) -> Any:
        return self.answer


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
    def test_section_is_found_among_debris_and_a_dark_rectangle(
        self, design: NDArray[np.uint8], section: BoolImage, atlas_mask: BoolImage
    ) -> None:
        rectangle = np.zeros(CANVAS, bool)
        rectangle[20:130, 15:95] = True
        design[rectangle] = VOID
        debris = np.zeros(CANVAS, np.uint8)
        for x, y, radius in DEBRIS_SPOTS:
            cv2.circle(debris, (x, y), radius, 1, -1)
        debris = debris.astype(bool)
        assert not (debris & section).any()
        design[debris] = DEBRIS

        masks = _isolate(design, atlas_mask)

        assert _iou(masks.outline, section) > 0.95
        assert _iou(masks.tissue, section) > 0.95
        assert not (masks.outline & rectangle).any()
        assert not (masks.outline & debris).any()
        assert not masks.rebuilt

    def test_dark_region_shaped_like_the_atlas_is_not_picked(
        self, design: NDArray[np.uint8], section: BoolImage
    ) -> None:
        rectangle = np.zeros(CANVAS, bool)
        rectangle[10:390, 10:90] = True
        design[rectangle] = VOID
        tall_atlas = np.ones((380, 80), bool)

        masks = _isolate(design, tall_atlas)

        assert _iou(masks.outline, section) > 0.95
        assert not (masks.outline & rectangle).any()

    def test_section_in_two_adjacent_pieces_comes_back_as_both(
        self, design: NDArray[np.uint8], section: BoolImage, atlas_mask: BoolImage
    ) -> None:
        channel = np.zeros(CANVAS, bool)
        channel[:, CENTRE[0] - 10 : CENTRE[0] + 10] = True
        design[channel] = SLIDE
        left, right = section & ~channel, section & ~channel
        left[:, CENTRE[0] :] = False
        right[:, : CENTRE[0]] = False

        masks = _isolate(design, atlas_mask)

        assert (masks.outline & left).sum() > 0.95 * left.sum()
        assert (masks.outline & right).sum() > 0.95 * right.sum()
        assert _iou(masks.outline, left | right) > 0.95
        assert _iou(masks.hull, section) > 0.95
        assert _iou(masks.tissue, left | right) > 0.95
        in_channel = section & channel
        assert (masks.gaps & in_channel).sum() > 0.8 * in_channel.sum()
        assert not masks.rebuilt

    def test_proposal_that_takes_in_slide_background_is_rebuilt_from_the_tissue(
        self, design: NDArray[np.uint8], section: BoolImage, atlas_mask: BoolImage
    ) -> None:
        glow = _ellipse(CANVAS, CENTRE, (SECTION_AXES[0] + 26, SECTION_AXES[1] + 26)) & ~section
        design[glow] = HALO
        one_bright_band = (45,)
        proposal = propose_section(
            _render(design), atlas_mask, ComponentPredictor(_bands(design, one_bright_band))
        )
        assert section.sum() < 0.85 * proposal.sum()

        masks = _isolate(design, atlas_mask, one_bright_band)

        assert masks.rebuilt
        assert _iou(masks.outline, section) > 0.95
        assert _iou(masks.tissue, section) > 0.95

    def test_rebuilt_outline_takes_in_the_holes_of_the_tissue(
        self, design: NDArray[np.uint8], section: BoolImage, atlas_mask: BoolImage
    ) -> None:
        glow = _ellipse(CANVAS, CENTRE, (SECTION_AXES[0] + 26, SECTION_AXES[1] + 26)) & ~section
        hole = _ellipse(CANVAS, CENTRE, (40, 25))
        design[glow] = HALO
        design[hole] = SLIDE

        masks = _isolate(design, atlas_mask, (45,))

        assert masks.rebuilt
        assert _iou(masks.outline, section) > 0.95
        assert _iou(masks.gaps, hole) > 0.8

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

    def test_intact_section_has_no_gaps(
        self, design: NDArray[np.uint8], section: BoolImage, atlas_mask: BoolImage
    ) -> None:
        masks = _isolate(design, atlas_mask)

        assert masks.gaps.sum() < 0.01 * section.sum()
        np.testing.assert_array_equal(masks.outline, section)

    def test_section_touching_the_image_edge_gets_the_hull_it_has_on_a_larger_canvas(
        self, atlas_mask: BoolImage
    ) -> None:
        height, width, margin = 300, 300, 100
        centre = (105, 150)
        at_edge = _ellipse((height, width), centre, (105, 95))
        assert at_edge[:, 0].any()
        assert not at_edge[:, -1].any()
        centred = _ellipse((height, width + 2 * margin), (centre[0] + margin, centre[1]), (105, 95))

        def hull_of(piece: BoolImage) -> BoolImage:
            return _isolate(_design(piece), atlas_mask).hull

        np.testing.assert_array_equal(
            hull_of(at_edge), hull_of(centred)[:, margin : margin + width]
        )

    def test_outline_with_no_solid_tissue_is_not_a_section(self) -> None:
        strip = np.zeros((100, 100), bool)
        strip[44:56, 10:90] = True
        assert strip.mean() > 0.08
        image = _render(_design(strip))
        predictor = ScriptedPredictor([strip])
        np.testing.assert_array_equal(
            propose_section(image, np.ones((12, 80), bool), predictor), strip
        )

        with pytest.raises(SectionNotFoundError, match="no solid tissue"):
            isolate_section(image, np.ones((12, 80), bool), predictor)

    def test_mask_fields_resolve_to_runtime_types(self) -> None:
        hints = typing.get_type_hints(SectionMasks)

        assert set(hints) == {"outline", "hull", "tissue", "gaps", "rebuilt"}
        assert hints["rebuilt"] is bool

    def test_masks_are_boolean_images_of_the_section_shape(
        self, design: NDArray[np.uint8], atlas_mask: BoolImage
    ) -> None:
        masks = _isolate(design, atlas_mask)

        for mask in (masks.outline, masks.hull, masks.tissue, masks.gaps):
            assert mask.dtype == np.bool_
            assert mask.shape == CANVAS
        assert masks.rebuilt is False


class TestProposeSection:
    def test_the_slide_is_clicked_on_a_seven_by_seven_grid(
        self, design: NDArray[np.uint8], atlas_mask: BoolImage
    ) -> None:
        predictor = ComponentPredictor(_bands(design))

        propose_section(_render(design), atlas_mask, predictor)

        height, width = CANVAS
        assert len(predictor.clicks) == 49
        assert predictor.clicks[0] == pytest.approx((0.15 * width, 0.15 * height))
        assert predictor.clicks[1] == pytest.approx((0.15 * width + 0.7 * width / 6, 0.15 * height))
        assert predictor.clicks[-1] == pytest.approx((0.85 * width, 0.85 * height))

    def test_the_model_sees_a_contrast_enhanced_colour_copy(
        self, design: NDArray[np.uint8], atlas_mask: BoolImage
    ) -> None:
        predictor = ComponentPredictor(_bands(design))
        image = _render(design)

        propose_section(image, atlas_mask, predictor)

        expected = cv2.createCLAHE(2.0, (8, 8)).apply(image)
        assert predictor.image is not None
        for channel in range(3):
            np.testing.assert_array_equal(predictor.image[..., channel], expected)

    def test_piece_that_slid_along_the_tear_is_taken_in_while_it_lies_against_the_section(
        self, atlas_mask: BoolImage
    ) -> None:
        main, piece = _torn_section(away=6)
        design = _design(main | piece)

        proposal = propose_section(_render(design), atlas_mask, ComponentPredictor(_bands(design)))

        np.testing.assert_array_equal(proposal, main | piece)

    def test_piece_standing_apart_from_the_section_is_left_out(self, atlas_mask: BoolImage) -> None:
        main, piece = _torn_section(away=14)
        design = _design(main | piece)

        proposal = propose_section(_render(design), atlas_mask, ComponentPredictor(_bands(design)))

        np.testing.assert_array_equal(proposal, main)

    def test_dim_piece_lying_against_the_section_is_left_out(self, atlas_mask: BoolImage) -> None:
        main, piece = _torn_section(away=6)
        design = _design(main)
        design[piece] = HALO + 20
        image = _render(design)
        assert 0.4 < image[piece].mean() / image[main].mean() < 0.7

        proposal = propose_section(image, atlas_mask, ComponentPredictor(_bands(design)))

        np.testing.assert_array_equal(proposal, main)

    def test_fragment_under_eight_percent_of_the_image_is_not_picked_however_atlas_shaped(
        self,
    ) -> None:
        fragment = _ellipse(CANVAS, (70, 70), (56, 44))
        assert 0.03 < fragment.mean() < 0.08
        block = np.zeros(CANVAS, bool)
        block[150:380, 180:470] = True
        design = _design(fragment | block)
        fragment_shaped_atlas = _ellipse((120, 150), (75, 60), (70, 55))

        proposal = propose_section(
            _render(design), fragment_shaped_atlas, ComponentPredictor(_bands(design))
        )

        np.testing.assert_array_equal(proposal, block)

    def test_merged_piece_under_two_percent_of_the_result_is_dropped(self) -> None:
        block = np.zeros(CANVAS, bool)
        block[50:350, 50:450] = True
        corner = np.zeros(CANVAS, bool)
        corner[50:97, 50:97] = True
        main = block.copy()
        main[50:100, 50:100] = False
        scattered = corner.copy()
        scattered[355:399, 5:49] = scattered[355:399, 450:494] = True
        assert scattered.mean() > 0.03
        assert 0.01 * block.size < corner.sum() < 0.02 * (main | corner).sum()
        predictor = ScriptedPredictor([main, scattered])

        proposal = propose_section(_render(_design(block)), np.ones((30, 40), bool), predictor)

        np.testing.assert_array_equal(proposal, main)

    def test_candidate_adding_under_one_percent_of_the_image_is_not_merged(self) -> None:
        block = np.zeros(CANVAS, bool)
        block[100:220, 100:250] = True
        main = block.copy()
        main[100:140, 100:145] = False
        assert (block & ~main).sum() < 0.01 * block.size
        predictor = ScriptedPredictor([main, block], scores=[0.9, 0.75])

        proposal = propose_section(_render(_design(block)), np.ones((30, 40), bool), predictor)

        np.testing.assert_array_equal(proposal, main)

    def test_only_the_largest_piece_of_a_candidate_is_used(self) -> None:
        block = np.zeros(CANVAS, bool)
        block[50:350, 50:450] = True
        stray = np.zeros(CANVAS, bool)
        stray[360:395, 300:420] = True
        assert stray.sum() > 0.02 * (block | stray).sum()
        predictor = ScriptedPredictor([block | stray])

        proposal = propose_section(
            _render(_design(block | stray)), np.ones((30, 40), bool), predictor
        )

        np.testing.assert_array_equal(proposal, block)

    def test_candidate_the_model_scores_under_seven_tenths_is_ignored(
        self, design: NDArray[np.uint8], section: BoolImage, atlas_mask: BoolImage
    ) -> None:
        image = _render(design)

        confident = propose_section(image, atlas_mask, ScriptedPredictor([section], scores=[0.75]))
        np.testing.assert_array_equal(confident, section)
        with pytest.raises(SectionNotFoundError):
            propose_section(image, atlas_mask, ScriptedPredictor([section], scores=[0.65]))

    def test_no_usable_proposal_raises(self, atlas_mask: BoolImage) -> None:
        blank = np.full(CANVAS, SLIDE, np.uint8)

        with pytest.raises(
            SectionNotFoundError,
            match="none of the 147 candidate masks .* 147 did not cover between 3% and 92%",
        ):
            propose_section(blank, atlas_mask, ComponentPredictor(_bands(blank)))

    def test_failure_counts_what_each_rule_turned_down(
        self, design: NDArray[np.uint8], section: BoolImage, atlas_mask: BoolImage
    ) -> None:
        speck = _ellipse(CANVAS, (40, 40), (10, 10))
        fragment = _ellipse(CANVAS, CENTRE, (60, 50))
        assert 0.03 < fragment.mean() < 0.08
        slide = ~section
        predictor = ScriptedPredictor(
            [speck, speck, section, slide, fragment], scores=[0.9, 0.9, 0.5, 0.9, 0.9]
        )

        with pytest.raises(SectionNotFoundError) as raised:
            propose_section(_render(design), atlas_mask, predictor)

        assert str(raised.value) == (
            "none of the 245 candidate masks could be the section: "
            "98 did not cover between 3% and 92% of the image, 49 were scored below 0.7, "
            "49 were no brighter than the rest of the image, and "
            "49 covered no more than 8% of the image"
        )

    @pytest.mark.parametrize(
        "no_masks",
        [
            (np.zeros((0, *CANVAS), bool), np.zeros(0, np.float32), np.zeros((0, 256, 256))),
            ([], [], []),
        ],
    )
    def test_predictor_that_returns_no_masks_finds_no_section(
        self, design: NDArray[np.uint8], atlas_mask: BoolImage, no_masks: tuple[Any, Any, Any]
    ) -> None:
        with pytest.raises(SectionNotFoundError, match="returned no candidate masks"):
            propose_section(_render(design), atlas_mask, FixedAnswerPredictor(no_masks))

    @pytest.mark.parametrize(
        ("answer", "message"),
        [
            (
                (np.ones((3, 200, 250), bool), np.full(3, 0.9), None),
                r"masks of shape \(candidates, height, width\) matching the \(400, 500\) image "
                r"it was given, got \(3, 200, 250\)",
            ),
            (
                (np.ones(CANVAS, bool), np.full(1, 0.9), None),
                r"got \(400, 500\)",
            ),
            (
                (np.ones((3, *CANVAS), bool), np.full(2, 0.9), None),
                r"one score per mask, got 3 masks and scores of shape \(2,\)",
            ),
            (
                (np.full((3, *CANVAS), 255, np.uint8), np.full(3, 0.9), None),
                "boolean or 0/1 masks, got uint8 masks with other values",
            ),
            (
                (np.full((3, *CANVAS), -4.5, np.float32), np.full(3, 0.9), None),
                "boolean or 0/1 masks, got float32 masks with other values",
            ),
            (
                (np.ones((3, *CANVAS), bool), np.full(3, 0.9)),
                r"must return \(masks, scores, logits\), got tuple",
            ),
            (None, r"must return \(masks, scores, logits\), got NoneType"),
        ],
    )
    def test_predictor_breaking_its_contract_is_named(
        self, design: NDArray[np.uint8], atlas_mask: BoolImage, answer: object, message: str
    ) -> None:
        with pytest.raises(ValueError, match="PointPromptPredictor.predict .*" + message):
            propose_section(_render(design), atlas_mask, FixedAnswerPredictor(answer))

    def test_zero_and_one_masks_are_read_as_boolean(
        self, design: NDArray[np.uint8], section: BoolImage, atlas_mask: BoolImage
    ) -> None:
        image = _render(design)
        as_integers = (section.astype(np.uint8)[None], np.array([0.9]), None)

        proposal = propose_section(image, atlas_mask, FixedAnswerPredictor(as_integers))

        assert proposal.dtype == np.bool_
        np.testing.assert_array_equal(proposal, section)

    def test_atlas_mask_that_is_not_a_single_image_is_rejected(
        self, design: NDArray[np.uint8], atlas_mask: BoolImage
    ) -> None:
        predictor = ComponentPredictor(_bands(design))

        with pytest.raises(ValueError, match=r"atlas mask must be a 2-D image, got shape \(2, 330"):
            propose_section(_render(design), np.stack([atlas_mask] * 2), predictor)

    def test_empty_atlas_mask_is_rejected(self, design: NDArray[np.uint8]) -> None:
        with pytest.raises(ValueError, match="atlas mask"):
            propose_section(
                _render(design), np.zeros((50, 60), bool), ComponentPredictor(_bands(design))
            )

    def test_images_that_are_not_eight_bit_grayscale_are_rejected(
        self, design: NDArray[np.uint8], atlas_mask: BoolImage
    ) -> None:
        predictor = ComponentPredictor(_bands(design))

        with pytest.raises(ValueError, match="8-bit grayscale"):
            propose_section(_render(design).astype(np.uint16), atlas_mask, predictor)
        with pytest.raises(ValueError, match="8-bit grayscale"):
            propose_section(np.dstack([_render(design)] * 3), atlas_mask, predictor)


def _torn_section(away: int) -> tuple[BoolImage, BoolImage]:
    """A section whose right-hand end tore off, slid 34 px along the tear and ``away`` px off it.

    Sliding puts the two pieces out of shape together, so taking the piece in
    does not make the result more atlas-shaped.
    """
    section = _ellipse(CANVAS, CENTRE, SECTION_AXES)
    tear = CENTRE[0] + 80
    main, piece = section.copy(), section.copy()
    main[:, tear:] = False
    piece[:, :tear] = False
    return main, np.roll(piece, (34, away), (0, 1))


def _design(tissue: BoolImage) -> NDArray[np.uint8]:
    design = np.full(tissue.shape, SLIDE, np.uint8)
    design[tissue] = TISSUE
    return design


class TestSectionHull:
    def test_channel_between_two_pieces_is_bridged_and_holes_are_filled(
        self, section: BoolImage
    ) -> None:
        outline = section.copy()
        outline[:, CENTRE[0] - 10 : CENTRE[0] + 10] = False
        outline[_ellipse(CANVAS, (170, 200), (45, 45))] = False

        hull = section_hull(outline)

        assert _iou(hull, section) > 0.98
        assert not (outline & ~hull).any()

    def test_pieces_further_apart_than_the_closing_reaches_stay_apart(self) -> None:
        outline = np.zeros(CANVAS, bool)
        outline[150:250, 100:200] = True
        outline[150:250, 260:360] = True

        hull = section_hull(outline)

        assert not hull[200, 230]

    def test_hull_does_not_stick_to_an_image_edge_the_closing_reached(self) -> None:
        height, width, margin = 300, 300, 100
        near_edge = _ellipse((height, width), (105, 150), (95, 95))
        assert not near_edge[:, 0].any()
        with_room = _ellipse((height, width + margin), (105 + margin, 150), (95, 95))

        hull = section_hull(near_edge)

        np.testing.assert_array_equal(hull, section_hull(with_room)[:, margin:])
        assert not hull[:, 0].any()


class TestDarkSmoothGaps:
    def test_only_holes_both_dark_and_smooth_count(
        self, design: NDArray[np.uint8], section: BoolImage
    ) -> None:
        smooth_dark = _ellipse(CANVAS, (190, 200), (30, 30))
        smooth_bright = _ellipse(CANVAS, (310, 200), (30, 30))
        image = _render(design)
        image[smooth_dark] = SLIDE
        image[smooth_bright] = TISSUE
        rng = np.random.default_rng(1)
        textured_dark = _ellipse(CANVAS, (250, 140), (30, 20))
        image[textured_dark] = np.clip(SLIDE + rng.normal(0, 15, int(textured_dark.sum())), 0, 255)

        gaps = dark_smooth_gaps(image, section)

        assert _iou(gaps, smooth_dark) > 0.8
        assert not (gaps & smooth_bright).any()
        assert (gaps & textured_dark).sum() < 0.05 * textured_dark.sum()

    def test_hole_counts_by_the_share_of_the_hull_it_is_found_over(
        self, design: NDArray[np.uint8], section: BoolImage
    ) -> None:
        design[_ellipse(CANVAS, CENTRE, (8, 8))] = SLIDE
        image = _render(design)
        smaller_hull = _ellipse(CANVAS, CENTRE, (125, 98))

        in_smaller_hull = dark_smooth_gaps(image, smaller_hull)

        assert not dark_smooth_gaps(image, section).any()
        assert 0.002 * smaller_hull.sum() < in_smaller_hull.sum() < 0.002 * section.sum()

    def test_gaps_stop_short_of_the_hull_edge(
        self, design: NDArray[np.uint8], section: BoolImage
    ) -> None:
        hull = _ellipse(CANVAS, CENTRE, (SECTION_AXES[0] + 26, SECTION_AXES[1] + 26))
        hull_edge = hull & ~cv2.erode(hull.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)

        gaps = dark_smooth_gaps(_render(design), hull)

        assert gaps.sum() > 0.5 * (hull & ~section).sum()
        assert not (gaps & hull_edge).any()
        assert not (gaps & ~hull).any()

    def test_tissue_no_brighter_than_the_slide_has_no_gaps(
        self, design: NDArray[np.uint8], section: BoolImage
    ) -> None:
        assert not dark_smooth_gaps(255 - _render(design), section).any()

    def test_hull_too_thin_to_have_a_core_has_no_gaps(self, design: NDArray[np.uint8]) -> None:
        sliver = np.zeros(CANVAS, bool)
        sliver[190:210, 100:400] = True

        assert not dark_smooth_gaps(_render(design), sliver).any()

    def test_hull_filling_the_frame_takes_the_darkest_pixels_for_the_slide(self) -> None:
        design = np.full(CANVAS, TISSUE, np.uint8)
        hole = _ellipse(CANVAS, CENTRE, (70, 50))
        design[hole] = SLIDE

        gaps = dark_smooth_gaps(_render(design), np.ones(CANVAS, bool))

        assert _iou(gaps, hole) > 0.8


class TestSolidTissue:
    def test_rims_and_specks_go_and_real_pieces_stay(self) -> None:
        mask = np.zeros(CANVAS, bool)
        mask[100:300, 60:200] = True
        mask[100:300, 260:400] = True
        rim = np.zeros(CANVAS, bool)
        rim[60:64, 60:400] = True
        speck = _ellipse(CANVAS, (460, 360), (10, 10))

        solid = solid_tissue(mask | rim | speck)

        assert _iou(solid, mask) > 0.98
        assert not (solid & rim).any()
        assert not (solid & speck).any()

    def test_empty_mask_stays_empty(self) -> None:
        assert not solid_tissue(np.zeros(CANVAS, bool)).any()


class TestDropSpecks:
    def test_pieces_under_two_percent_of_the_total_are_dropped(self) -> None:
        mask = np.zeros((200, 200), bool)
        mask[10:110, 10:110] = True
        kept_piece = np.zeros((200, 200), bool)
        kept_piece[150:165, 150:165] = True
        speck = np.zeros((200, 200), bool)
        speck[150:160, 20:30] = True
        assert kept_piece.sum() >= 0.02 * (mask | kept_piece | speck).sum() > speck.sum()

        np.testing.assert_array_equal(drop_specks(mask | kept_piece | speck), mask | kept_piece)

    def test_empty_mask_stays_empty(self) -> None:
        cleaned = drop_specks(np.zeros((20, 30), bool))

        assert cleaned.dtype == np.bool_
        assert not cleaned.any()
