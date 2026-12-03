"""The refinement as a whole: corrected maps, and the refiner an alignment is handed."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest
import SimpleITK as sitk

from belljar.config import DenseRegistrationConfig, RefinementConfig
from belljar.evaluation.structures import StructureGroups
from belljar.registration import refine as refine_module
from belljar.registration.atlas_cut import Candidate, clear_gaps
from belljar.registration.labels import (
    dense_map,
    map_folding_share,
    resample_labels,
    sample_labels,
    smooth_labels,
)
from belljar.registration.refine import SectionRefiner, label_refiner, sample_image, shift_map
from belljar.registration.section import Refinement, SectionAlignment, align_section
from tests import registration_synthetic as synthetic

if TYPE_CHECKING:
    import torch
    from numpy.typing import NDArray

SHAPE = (160, 200)
ELSEWHERE = 7
# The synthetic atlas has a cortex and no layers in it.
GROUPS = StructureGroups.from_structure_map(
    {
        synthetic.CORTEX: {"name": "Isocortex", "id_path": "997/315"},
        synthetic.STRIATUM: {"name": "Striatum", "id_path": "997/477"},
        synthetic.THALAMUS: {"name": "Thalamus", "id_path": "997/549"},
        synthetic.VENTRICLE: {"name": "ventricular systems", "id_path": "997/73"},
        synthetic.WHITE_MATTER: {"name": "fiber tracts", "id_path": "997/1009"},
    }
)
NO_CORTEX = StructureGroups.from_structure_map({ELSEWHERE: {"name": "root", "id_path": "997"}})
QUICK = RefinementConfig(
    tile_iterations=30, tile_long_side=160, tile_feature_components=6, laminar_iterations=5
)


def _affine_map(shape: tuple[int, int] = SHAPE) -> NDArray[np.float32]:
    """A dense map that is a plain function of the pixel: x to 0.5x + 3, y to 0.25y + 0.5x."""
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    return np.stack([0.5 * x + 3, 0.25 * y + 0.5 * x], axis=-1)


def _constant(shape: tuple[int, int], x: float, y: float) -> NDArray[np.float32]:
    residual = np.zeros((*shape, 2), np.float32)
    residual[..., 0] = x
    residual[..., 1] = y
    return residual


def _texture(shape: tuple[int, int], seed: int) -> NDArray[np.uint8]:
    noise = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
    smooth = cv2.GaussianBlur(noise, (0, 0), 4.0)
    smooth = (smooth - smooth.min()) / (smooth.max() - smooth.min())
    return (40 + 200 * smooth).astype(np.uint8)


def _identity_map(shape: tuple[int, int]) -> NDArray[np.float32]:
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    return np.stack([x, y], axis=-1)


class TestShiftMap:
    def test_residual_of_zero_leaves_the_map_as_it_is(self) -> None:
        positions = _affine_map()

        shifted = shift_map(positions, np.zeros((*SHAPE, 2), np.float32))

        np.testing.assert_array_equal(shifted, positions)
        assert shifted.dtype == np.float32

    def test_pixel_is_sent_to_where_the_map_sent_the_pixel_it_is_shifted_to(self) -> None:
        positions = _affine_map()

        shifted = shift_map(positions, _constant(SHAPE, 4.0, -2.0))

        # Four pixels to the right and two up: x gains 0.5 * 4, y gains 0.5 * 4 - 0.25 * 2.
        inside = (slice(2, None), slice(None, -4))
        np.testing.assert_allclose(shifted[inside][..., 0], positions[inside][..., 0] + 2.0)
        np.testing.assert_allclose(shifted[inside][..., 1], positions[inside][..., 1] + 1.5)

    def test_shift_by_a_fraction_of_a_pixel_reads_between_pixels(self) -> None:
        positions = _affine_map()

        shifted = shift_map(positions, _constant(SHAPE, 0.5, 0.0))

        np.testing.assert_allclose(
            shifted[:, :-1, 0], positions[:, :-1, 0] + 0.25, rtol=0, atol=0.02
        )

    def test_shift_off_the_image_reads_the_map_at_its_edge(self) -> None:
        positions = _affine_map()

        shifted = shift_map(positions, _constant(SHAPE, 1000.0, 0.0))

        np.testing.assert_array_equal(shifted, np.broadcast_to(positions[:, -1:], positions.shape))

    def test_each_pixel_follows_its_own_shift(self) -> None:
        positions = _affine_map()
        residual = np.zeros((*SHAPE, 2), np.float32)
        residual[:, 100:, 0] = 6.0

        shifted = shift_map(positions, residual)

        np.testing.assert_array_equal(shifted[:, :100], positions[:, :100])
        np.testing.assert_allclose(shifted[:, 100:-6, 0], positions[:, 100:-6, 0] + 3.0)

    @pytest.mark.parametrize(
        ("positions", "residual", "message"),
        [
            (np.zeros(SHAPE, np.float32), np.zeros((*SHAPE, 2), np.float32), "dense map must"),
            (
                np.zeros((*SHAPE, 3), np.float32),
                np.zeros((*SHAPE, 3), np.float32),
                "dense map must",
            ),
            (np.zeros((*SHAPE, 2), np.float32), np.zeros((9, 9, 2), np.float32), "residual has"),
        ],
        ids=["no positions", "three coordinates", "residual of another shape"],
    )
    def test_arrays_that_do_not_belong_together_are_refused(
        self, positions: NDArray[np.float32], residual: NDArray[np.float32], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            shift_map(positions, residual)


class TestSampleImage:
    def test_atlas_is_read_at_the_position_of_each_pixel(self) -> None:
        atlas = np.arange(40 * 50, dtype=np.float32).reshape(40, 50)
        atlas = (255 * atlas / atlas.max()).astype(np.uint8)
        positions = np.zeros((2, 3, 2), np.float32)
        positions[..., 0] = [[0, 10, 49], [5, 5, 5]]
        positions[..., 1] = [[0, 20, 39], [0, 20, 39]]

        sampled = sample_image(atlas, positions)

        assert sampled.dtype == np.uint8
        np.testing.assert_array_equal(
            sampled, [[atlas[0, 0], atlas[20, 10], atlas[39, 49]], atlas[[0, 20, 39], 5]]
        )

    def test_position_between_pixels_is_interpolated(self) -> None:
        atlas = np.zeros((10, 10), np.uint8)
        atlas[:, 5:] = 200
        positions = np.zeros((1, 1, 2), np.float32)
        positions[0, 0] = (4.5, 3.0)

        assert sample_image(atlas, positions)[0, 0] == 100

    def test_position_outside_the_atlas_is_empty(self) -> None:
        atlas = np.full((10, 10), 200, np.uint8)
        positions = np.zeros((1, 2, 2), np.float32)
        positions[0, 0] = (-30.0, 5.0)
        positions[0, 1] = (5.0, 60.0)

        assert not sample_image(atlas, positions).any()

    def test_map_of_another_form_is_refused(self) -> None:
        with pytest.raises(ValueError, match="dense map must"):
            sample_image(np.zeros((10, 10), np.uint8), np.zeros((10, 10), np.float32))


class TestLabelRefiner:
    def test_refinement_switched_off_builds_no_refiner(self) -> None:
        assert label_refiner(synthetic.derivative_features, GROUPS, QUICK) is not None
        assert isinstance(label_refiner(synthetic.derivative_features, GROUPS), SectionRefiner)
        switched_off = QUICK.model_copy(update={"enabled": False})
        assert label_refiner(synthetic.derivative_features, GROUPS, switched_off) is None


class TestRefineMap:
    @pytest.fixture(scope="class")
    def atlas(self) -> NDArray[np.uint8]:
        return _texture((240, 320), seed=5)

    def test_map_that_is_off_by_a_shift_is_brought_back(self, atlas: NDArray[np.uint8]) -> None:
        # The section is the atlas itself, so the true map sends every pixel to itself.
        true_map = _identity_map(atlas.shape)
        off = true_map + np.array([2.5, -2.0], np.float32)
        labels = np.full(atlas.shape, ELSEWHERE, np.uint32)
        refiner = SectionRefiner(synthetic.derivative_features, NO_CORTEX, QUICK)

        refined = refiner.refine_map(atlas, atlas, labels, off, np.ones(atlas.shape, bool))

        inside = (slice(30, -30), slice(30, -30))
        error_before = np.linalg.norm(off - true_map, axis=-1)[inside]
        error_after = np.linalg.norm(refined - true_map, axis=-1)[inside]
        assert refined.shape == off.shape
        assert refined.dtype == np.float32
        assert np.median(error_before) == pytest.approx(3.2, abs=0.01)
        assert np.median(error_after) < 0.6
        assert np.percentile(error_after, 95) < 1.5

    def test_tile_step_runs_first_and_the_laminar_step_on_the_map_it_leaves(
        self, atlas: NDArray[np.uint8], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        shape = atlas.shape
        labels = np.zeros(shape, np.uint32)
        labels[:, 160:] = ELSEWHERE
        mask = np.ones(shape, bool)
        positions = _identity_map(shape)
        seen: dict[str, tuple[NDArray, NDArray, NDArray, NDArray]] = {}

        def tiles(*images: NDArray, **_: Any) -> NDArray[np.float32]:
            seen["tiles"] = images
            return _constant(shape, 4.0, 0.0)

        def laminar(*images: NDArray, **_: Any) -> NDArray[np.float32]:
            seen["laminar"] = images
            return _constant(shape, 0.0, 3.0)

        monkeypatch.setattr(refine_module, "tile_residual", tiles)
        monkeypatch.setattr(refine_module, "laminar_residual", laminar)
        refiner = SectionRefiner(synthetic.derivative_features, GROUPS, QUICK)

        refined = refiner.refine_map(atlas, atlas, labels, positions, mask)

        inside = (slice(None, -3), slice(None, -4))
        np.testing.assert_allclose(refined[inside][..., 0], positions[inside][..., 0] + 4.0)
        np.testing.assert_allclose(refined[inside][..., 1], positions[inside][..., 1] + 3.0)
        tissue, atlas_on_section, labels_on_section, tissue_mask = seen["tiles"]
        assert tissue is atlas and tissue_mask is mask
        np.testing.assert_array_equal(atlas_on_section, atlas)
        np.testing.assert_array_equal(labels_on_section, labels)
        # The laminar step is handed the atlas four pixels further right, as the tiles left it.
        tissue, atlas_on_section, labels_on_section, tissue_mask = seen["laminar"]
        assert tissue is atlas and tissue_mask is mask
        np.testing.assert_array_equal(atlas_on_section[:, :-4], atlas[:, 4:])
        np.testing.assert_array_equal(labels_on_section[:, :-4], labels[:, 4:])
        assert labels_on_section.dtype == np.uint32

    def test_steps_are_given_the_cortex_of_the_atlas_and_the_settings(
        self, atlas: NDArray[np.uint8], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        groups = StructureGroups.from_structure_map(
            {
                315: {"name": "Isocortex", "id_path": "997/315"},
                11: {"name": "Somatosensory area, layer 1", "id_path": "997/315/11"},
                16: {"name": "Somatosensory area, layer 6a", "id_path": "997/315/16"},
            }
        )
        given: dict[str, dict[str, Any]] = {}

        def step(name: str) -> Any:
            def residual(*images: NDArray, **keywords: Any) -> NDArray[np.float32]:
                given[name] = keywords
                return np.zeros((*atlas.shape, 2), np.float32)

            return residual

        monkeypatch.setattr(refine_module, "tile_residual", step("tiles"))
        monkeypatch.setattr(refine_module, "laminar_residual", step("laminar"))
        refiner = SectionRefiner(synthetic.derivative_features, groups, QUICK)

        refiner.refine_map(
            atlas,
            atlas,
            np.zeros(atlas.shape, np.uint32),
            _identity_map(atlas.shape),
            np.ones(atlas.shape, bool),
        )

        assert sorted(given["tiles"]["isocortex_ids"]) == [11, 16, 315]
        assert given["tiles"]["settings"] is QUICK
        assert sorted(given["laminar"]["isocortex_ids"]) == [11, 16, 315]
        assert list(given["laminar"]["layer_1_ids"]) == [11]
        assert list(given["laminar"]["layer_6_ids"]) == [16]
        assert given["laminar"]["settings"] is QUICK

    def test_tiles_are_described_at_the_long_side_of_the_settings(
        self, atlas: NDArray[np.uint8]
    ) -> None:
        asked: list[tuple[tuple[int, ...], int | None]] = []

        def extractor(image: NDArray[np.uint8], *, long_side: int | None = None) -> torch.Tensor:
            asked.append((image.shape, long_side))
            return synthetic.derivative_features(image, long_side=long_side)

        settings = QUICK.model_copy(update={"tile_iterations": 1, "tile_long_side": 120})
        refiner = SectionRefiner(extractor, NO_CORTEX, settings)

        refiner.refine_map(
            atlas,
            atlas,
            np.full(atlas.shape, ELSEWHERE, np.uint32),
            _identity_map(atlas.shape),
            np.ones(atlas.shape, bool),
        )

        # 0.34 of the long side of 320 pixels; four tiles down, five across, two images each.
        assert asked == [((109, 109), 120)] * (2 * 4 * 5)

    def test_section_narrower_than_a_tile_is_refined(self) -> None:
        atlas = _texture((40, 240), seed=7)
        true_map = _identity_map(atlas.shape)
        off = true_map + np.array([2.5, -2.0], np.float32)
        labels = np.full(atlas.shape, ELSEWHERE, np.uint32)
        refiner = SectionRefiner(synthetic.derivative_features, NO_CORTEX, QUICK)

        refined = refiner.refine_map(atlas, atlas, labels, off, np.ones(atlas.shape, bool))

        inside = (slice(10, 30), slice(20, -20))
        assert refined.shape == off.shape
        assert np.median(np.linalg.norm(refined - true_map, axis=-1)[inside]) < 1.0

    @pytest.mark.parametrize("shape", [(1, 1), (2, 3), (9, 7)])
    def test_section_of_a_few_pixels_keeps_its_labels(self, shape: tuple[int, int]) -> None:
        tissue = np.full(shape, 90, np.uint8)
        labels = np.full(shape, ELSEWHERE, np.uint32)
        labels[0, 0] = synthetic.STRIATUM
        refiner = SectionRefiner(synthetic.derivative_features, NO_CORTEX, QUICK)

        refined = refiner(
            tissue, tissue, labels, sitk.Transform(2, sitk.sitkIdentity), np.ones(shape, bool), 0.0
        )

        np.testing.assert_array_equal(refined.labels, labels)
        np.testing.assert_array_equal(refined.positions, _identity_map(shape))

    @pytest.mark.parametrize(
        "tissue",
        [np.zeros((240, 320, 3), np.uint8), np.zeros(240, np.uint8), np.zeros((240, 320), float)],
        ids=["three channels", "one axis", "not bytes"],
    )
    def test_section_image_that_is_not_grayscale_is_named(
        self, atlas: NDArray[np.uint8], tissue: NDArray
    ) -> None:
        refiner = SectionRefiner(synthetic.derivative_features, NO_CORTEX, QUICK)
        labels = np.zeros(atlas.shape, np.uint32)
        mask = np.ones(atlas.shape, bool)
        named = (
            "the section must be an 8-bit grayscale image, "
            rf"got {tissue.dtype} with shape {re.escape(str(tissue.shape))}"
        )

        with pytest.raises(ValueError, match=named):
            refiner(tissue, atlas, labels, sitk.Transform(2, sitk.sitkIdentity), mask, 1.5)
        with pytest.raises(ValueError, match=named):
            refiner.refine_map(tissue, atlas, labels, _identity_map(atlas.shape), mask)

    def test_atlas_slice_that_is_not_grayscale_is_named(self, atlas: NDArray[np.uint8]) -> None:
        refiner = SectionRefiner(synthetic.derivative_features, NO_CORTEX, QUICK)
        colour = np.zeros((*atlas.shape, 3), np.uint8)

        with pytest.raises(ValueError, match="the atlas slice must be an 8-bit grayscale image"):
            refiner.refine_map(
                atlas,
                colour,
                np.zeros(atlas.shape, np.uint32),
                _identity_map(atlas.shape),
                np.ones(atlas.shape, bool),
            )

    @pytest.mark.parametrize(
        ("changed", "message"),
        [
            ({"atlas_labels": np.zeros((10, 10), np.uint32)}, "atlas labels have shape"),
            ({"positions": np.zeros((10, 10, 2), np.float32)}, "dense map has shape"),
            ({"positions": np.zeros((240, 320), np.float32)}, "dense map has shape"),
            ({"tissue_mask": np.ones((10, 10), bool)}, "tissue mask has shape"),
            ({"tissue": np.zeros((240, 320), np.float32)}, "section must be an 8-bit"),
        ],
        ids=lambda value: value if isinstance(value, str) else None,
    )
    def test_inputs_that_do_not_belong_together_are_refused(
        self, atlas: NDArray[np.uint8], changed: dict[str, NDArray], message: str
    ) -> None:
        inputs: dict[str, NDArray] = {
            "tissue": atlas,
            "atlas": atlas,
            "atlas_labels": np.zeros(atlas.shape, np.uint32),
            "positions": _identity_map(atlas.shape),
            "tissue_mask": np.ones(atlas.shape, bool),
        }
        inputs.update(changed)
        refiner = SectionRefiner(synthetic.derivative_features, NO_CORTEX, QUICK)

        with pytest.raises(ValueError, match=message):
            refiner.refine_map(**inputs)


class TestRefinerInAnAlignment:
    SETTINGS = DenseRegistrationConfig(
        feature_components=6, exact=True, field_iterations=40, polish_iterations=5
    )
    VENTRICLE_IDS = np.array([synthetic.VENTRICLE])

    @pytest.fixture(scope="class")
    def slide(self) -> synthetic.SyntheticSlide:
        return synthetic.synthetic_slide(torn=False)

    @pytest.fixture(scope="class")
    def refiner(self) -> SectionRefiner:
        refiner = label_refiner(synthetic.derivative_features, GROUPS, QUICK)
        assert refiner is not None
        return refiner

    def _align(self, slide: synthetic.SyntheticSlide, refine: Any) -> SectionAlignment:
        return align_section(
            slide.tissue,
            slide.atlas,
            slide.atlas_labels,
            predictor=synthetic.ScriptedPredictor([slide.section]),
            extractor=synthetic.derivative_features,
            ventricle_ids=self.VENTRICLE_IDS,
            settings=self.SETTINGS,
            refine=refine,
        )

    def test_labels_of_the_alignment_are_the_refined_ones_off_the_gaps(
        self, slide: synthetic.SyntheticSlide, refiner: SectionRefiner
    ) -> None:
        received: list[tuple[Any, ...]] = []

        def recording(*arguments: Any) -> Refinement:
            received.append(arguments)
            return refiner(*arguments)

        result = self._align(slide, recording)
        plain = self._align(slide, None)

        ((tissue, atlas, atlas_labels, transform, tissue_mask, sigma),) = received
        refined = refiner(tissue, atlas, atlas_labels, transform, tissue_mask, sigma).labels
        assert refined.shape == slide.tissue.shape
        assert refined.dtype == np.uint32
        assert set(np.unique(refined)) <= set(np.unique(slide.atlas_labels))
        np.testing.assert_array_equal(
            result.labels, clear_gaps(refined, result.masks.gaps, self.VENTRICLE_IDS)
        )
        np.testing.assert_array_equal(result.registration.labels, plain.registration.labels)
        # The refinement moved boundaries, and not far: the registration was already good.
        changed = (result.labels != plain.labels).mean()
        assert 0 < changed < 0.05

    def test_map_of_the_alignment_is_the_refined_one_the_labels_were_looked_up_through(
        self, slide: synthetic.SyntheticSlide, refiner: SectionRefiner
    ) -> None:
        result = self._align(slide, refiner)
        plain = self._align(slide, None)

        chosen, shape = result.registration, slide.tissue.shape
        before = dense_map(chosen.transform, (shape[0], shape[1]))
        expected = refiner.refine_map(
            slide.tissue, chosen.atlas, chosen.atlas_labels, before, result.masks.tissue
        )
        np.testing.assert_array_equal(result.positions, expected)
        np.testing.assert_array_equal(plain.positions, before)
        assert (result.positions != before).any()
        np.testing.assert_array_equal(
            result.labels,
            clear_gaps(
                smooth_labels(
                    sample_labels(chosen.atlas_labels, result.positions),
                    self.SETTINGS.label_vote_sigma,
                ),
                result.masks.gaps,
                self.VENTRICLE_IDS,
            ),
        )
        assert result.report.refined is True and plain.report.refined is False
        assert result.report.final_folding == map_folding_share(
            result.positions, result.masks.tissue
        )

    def test_refiner_of_a_cut_section_is_handed_the_cut_atlas_and_its_labels(
        self, refiner: SectionRefiner
    ) -> None:
        slide = synthetic.synthetic_slide(torn=True)
        received: list[tuple[Any, ...]] = []

        def recording(*arguments: Any) -> Refinement:
            received.append(arguments)
            return refiner(*arguments)

        result = self._align(slide, recording)

        cut, chosen = result.cut, result.registration
        assert result.report.candidate is not Candidate.FIRST
        assert cut is not None
        ((tissue, atlas, atlas_labels, transform, tissue_mask, sigma),) = received
        assert atlas is chosen.atlas
        assert atlas_labels is chosen.atlas_labels
        assert transform is chosen.transform
        assert slide.atlas[cut].any() and slide.atlas_labels[cut].any()
        assert not atlas[cut].any()
        assert not atlas_labels[cut].any()
        np.testing.assert_array_equal(atlas[~cut], slide.atlas[~cut])
        np.testing.assert_array_equal(atlas_labels[~cut], slide.atlas_labels[~cut])
        np.testing.assert_array_equal(tissue_mask, result.masks.tissue)
        refined = refiner(tissue, atlas, atlas_labels, transform, tissue_mask, sigma)
        np.testing.assert_array_equal(
            result.labels, clear_gaps(refined.labels, result.masks.gaps, self.VENTRICLE_IDS)
        )
        np.testing.assert_array_equal(result.positions, refined.positions)
        # Through the whole atlas the same map reads the labels the cut took away.
        whole = refiner(tissue, slide.atlas, slide.atlas_labels, transform, tissue_mask, sigma)
        assert (whole.labels != refined.labels).any()

    def test_large_structure_ids_come_through_exactly(
        self, slide: synthetic.SyntheticSlide, refiner: SectionRefiner
    ) -> None:
        result = self._align(slide, refiner)

        assert synthetic.STRIATUM > 2**24
        assert (result.labels == synthetic.STRIATUM).sum() > 1000
        assert (result.labels == synthetic.WHITE_MATTER).sum() > 100

    def test_refinement_that_moves_nothing_gives_the_labels_of_the_registration(
        self, slide: synthetic.SyntheticSlide, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        shape = slide.tissue.shape

        def still(*_: Any, **__: Any) -> NDArray[np.float32]:
            return np.zeros((*shape, 2), np.float32)

        monkeypatch.setattr(refine_module, "tile_residual", still)
        monkeypatch.setattr(refine_module, "laminar_residual", still)
        refiner = SectionRefiner(synthetic.derivative_features, GROUPS, QUICK)
        plain = self._align(slide, None).registration
        sigma = self.SETTINGS.label_vote_sigma

        refined = refiner(
            slide.tissue, plain.atlas, plain.atlas_labels, plain.transform, slide.section, sigma
        )

        # Both look the labels up at the nearest atlas pixel; one rounds a position held in
        # single precision, the other the position as the transform computes it.
        assert (refined.labels != plain.labels).mean() < 0.001
        np.testing.assert_array_equal(refined.positions, dense_map(plain.transform, shape))
        through_the_map = sample_labels(plain.atlas_labels, refined.positions)
        np.testing.assert_array_equal(refined.labels, smooth_labels(through_the_map, sigma))
        resampled = resample_labels(plain.atlas_labels, plain.transform, shape)
        assert (through_the_map != resampled).mean() < 0.001

    def test_vote_width_is_the_one_handed_in(
        self, slide: synthetic.SyntheticSlide, refiner: SectionRefiner
    ) -> None:
        # The affine the section was cut through, moved by the margin of the slide around it.
        matrix, shift = synthetic.affine_parameters()
        margin = synthetic.SLIDE_MARGIN
        affine = sitk.AffineTransform(2)
        affine.SetMatrix(matrix)
        affine.SetTranslation(
            (
                shift[0] - margin * (matrix[0] + matrix[1]),
                shift[1] - margin * (matrix[2] + matrix[3]),
            )
        )
        arguments = (slide.tissue, slide.atlas, slide.atlas_labels, affine, slide.section)

        unvoted = refiner(*arguments, 0.0)
        voted = refiner(*arguments, 3.0)

        assert (unvoted.labels != voted.labels).any()
        np.testing.assert_array_equal(voted.labels, smooth_labels(unvoted.labels, 3.0))
        np.testing.assert_array_equal(voted.positions, unvoted.positions)
