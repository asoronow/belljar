"""Tests for the label-free registration measures on synthetic images."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from belljar.evaluation.measures import (
    LAYER4_SHIFTS_PERCENT,
    SectionMeasures,
    boundary_step,
    coverage,
    edge_alignment,
    granule_score,
    layer4_band,
    layer4_offset,
    outline_dice,
    pooled_layer_contrast,
    section_measures,
    tissue_reference_mask,
    variance_explained,
)
from belljar.evaluation.structures import StructureGroups
from tests import evaluation_synthetic as syn


@pytest.fixture(scope="module")
def groups() -> StructureGroups:
    return StructureGroups.from_structure_map(syn.synthetic_structure_map())


@pytest.fixture(scope="module")
def tissue() -> np.ndarray:
    return syn.cortex_tissue()


@pytest.fixture(scope="module")
def mask() -> np.ndarray:
    return syn.cortex_tissue_mask()


class TestTissueReferenceMask:
    def test_keeps_large_pieces_and_drops_specks(self) -> None:
        image = np.zeros((200, 300), dtype=np.uint8)
        image[20:180, 20:140] = 200
        image[40:160, 180:280] = 200
        image[5:10, 290:295] = 200

        result = tissue_reference_mask(image)

        assert result.dtype == bool
        assert result.shape == image.shape
        assert result[100, 80]
        assert result[100, 230]
        assert not result[7, 292]
        assert not result[100, 160]

    def test_speckled_image_keeps_its_largest_piece(self) -> None:
        # Fifty blobs of about 2% of the foreground each: none reaches the 3% share.
        image = np.zeros((400, 500), dtype=np.uint8)
        for row in range(5):
            for col in range(10):
                top, left = 20 + 80 * row, 20 + 48 * col
                image[top : top + 12, left : left + 12] = 255
        image[20:34, 20:34] = 255

        result = tissue_reference_mask(image)

        assert result[28, 28]
        assert not result[26, 74]
        assert not result[106, 26]
        count, _ = cv2.connectedComponents(result.astype(np.uint8))
        assert count == 2

    def test_blank_image_gives_empty_mask(self) -> None:
        assert not tissue_reference_mask(np.zeros((64, 64), dtype=np.uint8)).any()

    def test_rejects_images_that_are_not_8_bit(self) -> None:
        with pytest.raises(ValueError, match="uint8"):
            tissue_reference_mask(np.zeros((64, 64), dtype=np.float32))


class TestOutlineAndCoverage:
    def test_identical_masks_score_one(self) -> None:
        labels = np.zeros((100, 100), dtype=np.uint32)
        labels[20:80, 10:90] = 7
        assert outline_dice(labels, labels > 0) == 1.0
        assert coverage(labels, labels > 0) == 1.0

    def test_shifted_mask_gives_the_analytic_overlap(self) -> None:
        labels = np.zeros((200, 100), dtype=np.uint32)
        labels[20:120] = 7
        tissue_mask = np.zeros((200, 100), dtype=bool)
        tissue_mask[30:130] = True
        assert outline_dice(labels, tissue_mask) == pytest.approx(0.9)
        assert coverage(labels, tissue_mask) == pytest.approx(0.9)

    def test_coverage_ignores_labels_outside_the_tissue(self) -> None:
        labels = np.full((50, 50), 7, dtype=np.uint32)
        tissue_mask = np.zeros((50, 50), dtype=bool)
        tissue_mask[:25] = True
        assert coverage(labels, tissue_mask) == 1.0
        assert outline_dice(labels, tissue_mask) == pytest.approx(2 * 0.5 / 1.5)

    def test_empty_inputs_score_zero(self) -> None:
        labels = np.zeros((10, 10), dtype=np.uint32)
        empty = np.zeros((10, 10), dtype=bool)
        assert outline_dice(labels, empty) == 0.0
        assert coverage(labels, empty) == 0.0


class TestBoundaryStep:
    def test_peaks_at_zero_shift_and_falls_both_ways(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        scores = {}
        for shift in (-4, -2, 0, 2, 4):
            score = boundary_step(tissue, syn.cortex_labels(shift), mask, groups)
            assert score is not None
            scores[shift] = score
        assert scores[0] > 0
        assert scores[0] > scores[2] > scores[4]
        assert scores[0] > scores[-2] > scores[-4]

    def test_none_without_a_layer_1_boundary(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        labels = syn.cortex_labels()
        labels[labels == syn.SS_L1] = 0
        assert boundary_step(tissue, labels, mask, groups) is None

    def test_none_when_the_boundary_lies_on_the_tissue_edge(
        self, tissue: np.ndarray, groups: StructureGroups
    ) -> None:
        labels = syn.cortex_labels()
        boundary_row = 40
        edge_mask = np.zeros(labels.shape, dtype=bool)
        edge_mask[boundary_row - 2 :] = True
        assert boundary_step(tissue, labels, edge_mask, groups) is None


class TestLayer4Band:
    def test_positive_when_layer_4_sits_on_the_bright_band(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        band = layer4_band(tissue, syn.cortex_labels(), mask, groups)
        assert band is not None
        assert band > 0

    def test_falls_when_the_labels_are_shifted(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        aligned = layer4_band(tissue, syn.cortex_labels(), mask, groups)
        shifted = layer4_band(tissue, syn.cortex_labels(15), mask, groups)
        assert aligned is not None
        assert shifted is not None
        assert shifted < aligned

    def test_none_outside_sensory_cortex(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        labels = syn.cortex_labels()
        labels[labels == syn.SS_L4] = syn.MOTOR_L23
        labels[labels == syn.SS_L5] = syn.MOTOR_L5
        assert layer4_band(tissue, labels, mask, groups) is None


class TestLayer4Offset:
    def test_zero_when_the_label_sits_on_the_band(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        offset = layer4_offset(tissue, syn.cortex_labels(), mask, groups)
        assert offset is not None
        assert offset.best_percent == 0.0
        assert offset.contrast_at_best == offset.contrast_at_zero
        assert offset.thickness_px == pytest.approx(syn.CORTEX_THICKNESS + 1, abs=0.5)

    @pytest.mark.parametrize("shift_px", [8, 16, -8, -16])
    def test_reads_back_a_known_depth_shift(
        self, shift_px: int, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        offset = layer4_offset(tissue, syn.cortex_labels(shift_px), mask, groups)
        assert offset is not None
        # Labels moved deeper leave the band shallower than the label: a negative offset.
        expected_percent = -100 * shift_px / (syn.CORTEX_THICKNESS + 1)
        assert offset.best_percent == pytest.approx(expected_percent, abs=1.0)
        assert offset.contrast_at_zero is not None
        assert offset.contrast_at_best > offset.contrast_at_zero

    def test_shifts_are_fixed_and_include_zero(self) -> None:
        assert isinstance(LAYER4_SHIFTS_PERCENT, tuple)
        assert list(LAYER4_SHIFTS_PERCENT) == [float(percent) for percent in range(-14, 15)]
        assert 0.0 in LAYER4_SHIFTS_PERCENT

    def test_none_with_too_little_cortex(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        labels = syn.cortex_labels()
        labels[:, 10:] = 0
        assert layer4_offset(tissue, labels, mask, groups) is None

    def test_none_without_sensory_cortex_in_the_region(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        nowhere = np.zeros(mask.shape, dtype=bool)
        assert layer4_offset(tissue, syn.cortex_labels(), mask, groups, region=nowhere) is None

    def test_region_does_not_change_an_aligned_reading(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        left_half = np.zeros(mask.shape, dtype=bool)
        left_half[:, : syn.WIDTH // 2] = True
        offset = layer4_offset(tissue, syn.cortex_labels(), mask, groups, region=left_half)
        assert offset is not None
        assert offset.best_percent == 0.0


class TestGranuleScore:
    def test_positive_on_the_bright_granule_layer(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        score = granule_score(tissue, syn.cortex_labels(), mask, groups)
        assert score is not None
        assert score > 1.0

    def test_negative_when_the_label_lands_on_dark_tissue(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        labels = syn.cortex_labels()
        labels[labels == syn.DENTATE_GRANULE] = syn.CAUDOPUTAMEN
        labels[labels == syn.CORPUS_CALLOSUM] = syn.DENTATE_GRANULE
        score = granule_score(tissue, labels, mask, groups)
        assert score is not None
        assert score < 0

    def test_none_when_the_layer_is_too_small(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        labels = syn.cortex_labels()
        labels[labels == syn.DENTATE_GRANULE] = syn.CAUDOPUTAMEN
        labels[250, 100:150] = syn.DENTATE_GRANULE
        assert granule_score(tissue, labels, mask, groups) is None


class TestPooledLayerContrast:
    def test_positive_when_layer_2_3_is_brighter_than_layer_1(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        contrast = pooled_layer_contrast(tissue, syn.cortex_labels(), mask, groups)
        assert contrast is not None
        assert contrast > 0

    def test_counts_layered_structures_outside_the_isocortex(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        labels = syn.cortex_labels()
        labels[labels == syn.SS_L1] = syn.ENTORHINAL_L1
        labels[labels == syn.SS_L23] = syn.ENTORHINAL_L2
        contrast = pooled_layer_contrast(tissue, labels, mask, groups)
        reference = pooled_layer_contrast(tissue, syn.cortex_labels(), mask, groups)
        assert contrast is not None
        assert contrast == reference

    def test_none_when_a_layer_is_missing(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        labels = syn.cortex_labels()
        labels[labels == syn.SS_L1] = 0
        assert pooled_layer_contrast(tissue, labels, mask, groups) is None


def _band_interiors(margin: int = 8) -> np.ndarray:
    """Tissue pixels far enough from every brightness change that smoothing leaves them flat."""
    interior = np.zeros((syn.HEIGHT, syn.WIDTH), dtype=bool)
    for band in syn.BANDS[:5]:
        interior[band.top + margin : band.bottom - margin] = True
    return interior


class TestVarianceExplained:
    def test_one_when_brightness_is_constant_within_each_label(self, tissue: np.ndarray) -> None:
        score = variance_explained(tissue, syn.cortex_labels(), _band_interiors())
        assert score == pytest.approx(1.0, abs=1e-12)

    def test_lower_when_labels_are_shifted(self, tissue: np.ndarray, mask: np.ndarray) -> None:
        interiors = _band_interiors()
        assert variance_explained(tissue, syn.cortex_labels(12), interiors) < 0.9
        aligned = variance_explained(tissue, syn.cortex_labels(), mask)
        shifted = variance_explained(tissue, syn.cortex_labels(12), mask)
        assert aligned is not None
        assert shifted is not None
        assert 0.95 < aligned <= 1.0
        assert shifted < aligned

    def test_zero_for_a_single_label(self, tissue: np.ndarray, mask: np.ndarray) -> None:
        labels = np.ones(tissue.shape, dtype=np.uint32)
        assert variance_explained(tissue, labels, mask) == pytest.approx(0.0, abs=1e-12)

    def test_none_without_tissue_or_without_contrast(self, tissue: np.ndarray) -> None:
        labels = syn.cortex_labels()
        assert variance_explained(tissue, labels, np.zeros(tissue.shape, dtype=bool)) is None
        flat = np.full(tissue.shape, 90, dtype=np.uint8)
        assert variance_explained(flat, labels, syn.cortex_tissue_mask()) is None


class TestEdgeAlignment:
    def test_above_one_when_label_edges_follow_brightness_edges(
        self, tissue: np.ndarray, mask: np.ndarray
    ) -> None:
        score = edge_alignment(tissue, syn.cortex_labels(), mask)
        assert score is not None
        assert score > 2.0

    def test_drops_when_labels_are_shifted_off_the_edges(
        self, tissue: np.ndarray, mask: np.ndarray
    ) -> None:
        aligned = edge_alignment(tissue, syn.cortex_labels(), mask)
        shifted = edge_alignment(tissue, syn.cortex_labels(10), mask)
        assert aligned is not None
        assert shifted is not None
        assert shifted < 0.5 * aligned

    def test_none_without_label_edges_inside_the_tissue(
        self, tissue: np.ndarray, mask: np.ndarray
    ) -> None:
        labels = np.ones(tissue.shape, dtype=np.uint32)
        assert edge_alignment(tissue, labels, mask) is None


class TestSectionMeasures:
    def test_every_measure_is_filled_for_a_complete_section(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        labels = syn.cortex_labels()
        result = section_measures(tissue, labels, mask, groups)

        assert isinstance(result, SectionMeasures)
        assert all(value is not None for value in result.to_dict().values())
        assert result.outline == 1.0
        assert result.coverage == 1.0
        assert result.step == pytest.approx(1.45, abs=0.02)
        assert result.l4_band == pytest.approx(1.81, abs=0.02)
        assert result.l4_offset == 0.0
        assert result.granule == pytest.approx(2.28, abs=0.02)
        assert result.l23_l1 == pytest.approx(1.71, abs=0.02)
        assert result.variance_explained == pytest.approx(0.974, abs=0.005)
        assert result.edge_alignment == pytest.approx(6.87, abs=0.05)

    def test_agrees_with_the_single_measure_functions(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        labels = syn.cortex_labels(4)
        result = section_measures(tissue, labels, mask, groups)
        offset = layer4_offset(tissue, labels, mask, groups)

        assert offset is not None
        assert result.l4_offset == offset.best_percent
        singles = {
            "outline": outline_dice(labels, mask),
            "coverage": coverage(labels, mask),
            "step": boundary_step(tissue, labels, mask, groups),
            "l4_band": layer4_band(tissue, labels, mask, groups),
            "l4_offset": offset.best_percent,
            "granule": granule_score(tissue, labels, mask, groups),
            "l23_l1": pooled_layer_contrast(tissue, labels, mask, groups),
            "variance_explained": variance_explained(tissue, labels, mask),
            "edge_alignment": edge_alignment(tissue, labels, mask),
        }
        assert None not in singles.values()
        assert result.to_dict() == singles

    def test_to_dict_has_one_entry_per_measure(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        as_dict = section_measures(tissue, syn.cortex_labels(), mask, groups).to_dict()
        assert list(as_dict) == [
            "outline",
            "coverage",
            "step",
            "l4_band",
            "l4_offset",
            "granule",
            "l23_l1",
            "variance_explained",
            "edge_alignment",
        ]
        assert all(isinstance(value, float) for value in as_dict.values())

    def test_missing_structures_give_none(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        labels = np.where(syn.cortex_labels() > 0, syn.CAUDOPUTAMEN, 0).astype(np.uint32)
        result = section_measures(tissue, labels, mask, groups)

        assert result.outline == 1.0
        assert result.coverage == 1.0
        assert result.step is None
        assert result.l4_band is None
        assert result.l4_offset is None
        assert result.granule is None
        assert result.l23_l1 is None
        assert result.variance_explained == pytest.approx(0.0, abs=1e-12)
        assert result.edge_alignment is None


class TestSmallImages:
    def test_layer_measures_are_none_on_a_20_px_image(self, groups: StructureGroups) -> None:
        tissue = np.full((20, 20), 120, dtype=np.uint8)
        tissue[:10] = 60
        labels = np.full((20, 20), syn.SS_L23, dtype=np.uint32)
        labels[:5] = syn.SS_L1
        labels[10:15] = syn.SS_L4
        labels[15:] = syn.SS_L5
        mask = np.ones((20, 20), dtype=bool)

        result = section_measures(tissue, labels, mask, groups)

        assert result.outline == 1.0
        assert result.coverage == 1.0
        assert result.step is None
        assert result.l4_band is None
        assert result.l4_offset is None
        assert result.granule is None
        assert result.variance_explained is not None
        assert layer4_offset(tissue, labels, mask, groups) is None
        assert boundary_step(tissue, labels, mask, groups) is None
        assert layer4_band(tissue, labels, mask, groups) is None


class TestInputsAreLeftAlone:
    def test_section_measures(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        labels = syn.cortex_labels(3)
        originals = (tissue.copy(), labels.copy(), mask.copy())

        section_measures(tissue, labels, mask, groups)

        for image, original in zip((tissue, labels, mask), originals, strict=True):
            assert np.array_equal(image, original)

    def test_layer4_offset_with_a_region(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        labels = syn.cortex_labels(3)
        region = np.zeros(mask.shape, dtype=bool)
        region[:, 40:200] = True
        originals = (tissue.copy(), labels.copy(), mask.copy(), region.copy())

        assert layer4_offset(tissue, labels, mask, groups, region=region) is not None

        for image, original in zip((tissue, labels, mask, region), originals, strict=True):
            assert np.array_equal(image, original)

    def test_integer_masks_are_read_as_boolean(
        self, tissue: np.ndarray, mask: np.ndarray, groups: StructureGroups
    ) -> None:
        labels = syn.cortex_labels()
        as_uint8 = mask.astype(np.uint8) * 255
        expected = section_measures(tissue, labels, mask, groups)
        assert section_measures(tissue, labels, as_uint8, groups) == expected
        assert as_uint8.dtype == np.uint8
        assert as_uint8.max() == 255


class TestLargeStructureIds:
    """Real atlases have ids far above 2**24, which float32 cannot hold exactly."""

    @pytest.fixture(scope="class")
    def large_groups(self) -> StructureGroups:
        return StructureGroups.from_structure_map(syn.large_id_structure_map())

    def test_the_large_ids_do_not_fit_float32(self, large_groups: StructureGroups) -> None:
        labels = syn.large_id_labels(syn.cortex_labels())
        assert labels[labels > 0].min() > 2**24
        assert large_groups.missing() == []
        for ids in (large_groups.layer_4, large_groups.layer_5):
            assert ids.size > 0
            assert not np.any(ids.astype(np.float32).astype(np.int64) == ids)

    @pytest.mark.parametrize("shift", [0, 8, -8])
    def test_scores_match_the_small_id_run(
        self,
        shift: int,
        tissue: np.ndarray,
        mask: np.ndarray,
        groups: StructureGroups,
        large_groups: StructureGroups,
    ) -> None:
        small = syn.cortex_labels(shift)
        large = syn.large_id_labels(small)

        expected = section_measures(tissue, small, mask, groups)
        assert None not in expected.to_dict().values()
        assert section_measures(tissue, large, mask, large_groups) == expected
        expected_offset = layer4_offset(tissue, small, mask, groups)
        assert expected_offset is not None
        assert layer4_offset(tissue, large, mask, large_groups) == expected_offset
