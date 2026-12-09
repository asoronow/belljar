"""Alignment of a whole section on synthetic slides, with stand-ins for both models."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest
import SimpleITK as sitk

from belljar.config import AtlasCutConfig, DenseRegistrationConfig
from belljar.evaluation.measures import variance_explained
from belljar.registration import dense as dense_module
from belljar.registration import section as section_module
from belljar.registration.atlas_cut import (
    Candidate,
    CutLengths,
    clear_gaps,
    near_ventricles,
    tissue_fit,
    torn_tissue,
)
from belljar.registration.dense import DenseResult, Prepared, register_once
from belljar.registration.labels import dense_map, folding_share, map_folding_share
from belljar.registration.section import (
    AlignmentReport,
    CutOrigin,
    Refinement,
    SectionAlignment,
    align_section,
)
from belljar.registration.section_mask import SectionMasks, isolate_section
from tests import registration_synthetic as synthetic

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from belljar.registration.features import FeatureExtractor

    BoolImage = NDArray[np.bool_]

VENTRICLE_IDS = np.array([synthetic.VENTRICLE])
BOTH_POLISHED = AtlasCutConfig(polish_both_candidates=True)
MIN_DAMAGE = AtlasCutConfig().min_damage

# Enough steps for the fits to settle on a synthetic section.
SETTINGS = {
    "feature_components": 6,
    "exact": True,
    "field_iterations": 40,
    "polish_iterations": 5,
}
# No fit at all: the outline affine and nothing after it.
BARE = {"feature_field": False, "polish": False}

MAX_CUT_PX_FROM_THE_TEAR = 10
MIN_PIECE_COVERAGE = 0.95


@dataclass(frozen=True, eq=False)
class FirstPass:
    """What an alignment starts from, worked out apart from it."""

    masks: SectionMasks
    result: DenseResult

    @property
    def labels_off_the_gaps(self) -> NDArray[np.uint32]:
        return clear_gaps(self.result.labels, self.masks.gaps, VENTRICLE_IDS)


def _settings(**changes: Any) -> DenseRegistrationConfig:
    return DenseRegistrationConfig(**{**SETTINGS, **changes})


def _predictor(slide: synthetic.SyntheticSlide) -> synthetic.ScriptedPredictor:
    return synthetic.ScriptedPredictor([slide.section])


def _align(
    slide: synthetic.SyntheticSlide,
    *,
    settings: DenseRegistrationConfig | None = None,
    extractor: FeatureExtractor | None = synthetic.derivative_features,
    atlas_pixel_um: float = 10.0,
    **arguments: Any,
) -> SectionAlignment:
    return align_section(
        slide.tissue,
        slide.atlas,
        slide.atlas_labels,
        atlas_pixel_um=atlas_pixel_um,
        predictor=_predictor(slide),
        extractor=extractor,
        ventricle_ids=VENTRICLE_IDS,
        settings=_settings() if settings is None else settings,
        **arguments,
    )


def _first_pass(slide: synthetic.SyntheticSlide) -> FirstPass:
    masks = isolate_section(slide.tissue, slide.atlas_labels > 0, _predictor(slide))
    result = register_once(
        slide.tissue,
        masks.outline,
        slide.atlas,
        slide.atlas_labels,
        synthetic.derivative_features,
        _settings(),
    )
    return FirstPass(masks=masks, result=result)


def _tear_in_the_atlas(slide: synthetic.SyntheticSlide) -> BoolImage:
    """Where the tear lies in the atlas slice, by the map the section was made with."""
    positions = np.rint(slide.atlas_positions[slide.tear]).astype(int)
    height, width = slide.atlas.shape
    inside = (
        (positions[:, 0] >= 0)
        & (positions[:, 0] < width)
        & (positions[:, 1] >= 0)
        & (positions[:, 1] < height)
    )
    landed = np.zeros(slide.atlas.shape, np.uint8)
    landed[positions[inside, 1], positions[inside, 0]] = 1
    return cv2.morphologyEx(landed, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)


def _grown(mask: BoolImage, reach: int) -> BoolImage:
    kernel = np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def _stage_parameters(transform: sitk.Transform) -> list[tuple[float, ...]]:
    composite = sitk.CompositeTransform(transform)
    return [
        composite.GetNthTransform(index).GetParameters()
        for index in range(composite.GetNumberOfTransforms())
    ]


def _counting(calls: list[NDArray[np.uint8]]) -> FeatureExtractor:
    def extractor(image: NDArray[np.uint8], *, long_side: int | None = None) -> Any:
        calls.append(image)
        return synthetic.derivative_features(image, long_side=long_side)

    return extractor


@pytest.fixture(scope="module")
def intact_slide() -> synthetic.SyntheticSlide:
    return synthetic.synthetic_slide(torn=False)


@pytest.fixture(scope="module")
def torn_slide() -> synthetic.SyntheticSlide:
    return synthetic.synthetic_slide(torn=True)


@pytest.fixture(scope="module")
def intact(intact_slide: synthetic.SyntheticSlide) -> SectionAlignment:
    return _align(intact_slide)


@pytest.fixture(scope="module")
def torn(torn_slide: synthetic.SyntheticSlide) -> SectionAlignment:
    return _align(torn_slide)


@pytest.fixture(scope="module")
def torn_polished(torn_slide: synthetic.SyntheticSlide) -> SectionAlignment:
    """The torn slide aligned with both cut candidates polished before the choice."""
    return _align(torn_slide, cut_settings=BOTH_POLISHED)


@pytest.fixture(scope="module")
def intact_first(intact_slide: synthetic.SyntheticSlide) -> FirstPass:
    return _first_pass(intact_slide)


@pytest.fixture(scope="module")
def torn_first(torn_slide: synthetic.SyntheticSlide) -> FirstPass:
    return _first_pass(torn_slide)


class TestSyntheticSlides:
    def test_tear_is_found_as_a_gap_inside_the_outline(
        self, torn_slide: synthetic.SyntheticSlide, torn: SectionAlignment
    ) -> None:
        masks = torn.masks

        np.testing.assert_array_equal(masks.outline, torn_slide.section)
        assert (masks.gaps & torn_slide.tear).sum() > 0.8 * torn_slide.tear.sum()
        assert (masks.gaps & torn_slide.tear).sum() > 0.9 * masks.gaps.sum()
        assert cv2.connectedComponents(masks.tissue.astype(np.uint8))[0] - 1 == 2
        assert not masks.rebuilt

    def test_intact_section_has_next_to_no_gaps(self, intact: SectionAlignment) -> None:
        assert intact.report.gap_share < 0.005


class TestIntactSection:
    def test_no_cut_is_attempted(self, intact: SectionAlignment) -> None:
        report = intact.report

        assert report.damage < MIN_DAMAGE
        assert report.cut_origin is CutOrigin.NONE
        assert report.candidate is Candidate.FIRST
        assert report.cut_px == 0
        assert report.fit_cut is None and report.fit_cut_refit is None
        assert report.explained_cut is None and report.explained_cut_refit is None
        assert intact.cut is None

    def test_result_is_the_first_pass_with_labels_off_the_gaps(
        self, intact: SectionAlignment, intact_first: FirstPass
    ) -> None:
        np.testing.assert_array_equal(intact.registration.labels, intact_first.result.labels)
        np.testing.assert_array_equal(intact.labels, intact_first.labels_off_the_gaps)
        assert intact.labels.dtype == np.uint32

    def test_section_is_registered_once(self, intact_slide: synthetic.SyntheticSlide) -> None:
        calls: list[NDArray[np.uint8]] = []

        _align(intact_slide, extractor=_counting(calls))

        assert len(calls) == 2

    def test_report_describes_the_first_pass(
        self, intact: SectionAlignment, intact_first: FirstPass
    ) -> None:
        report, masks = intact.report, intact_first.masks

        assert report.gap_share == masks.gaps.sum() / masks.hull.sum()
        assert report.outline_rebuilt is False
        assert report.fit_first == tissue_fit(intact_first.result.labels, masks.tissue)
        assert report.tissue_coverage > 0.99
        assert report.folding == intact_first.result.folding
        assert report.check_folding is False
        assert report.used_affine_fallback is False


class TestTornSection:
    def test_cut_is_attempted(
        self, torn: SectionAlignment, torn_slide: synthetic.SyntheticSlide
    ) -> None:
        report = torn.report

        assert report.damage >= MIN_DAMAGE
        assert report.cut_origin is CutOrigin.AUTOMATIC
        assert torn.cut is not None
        assert torn.cut.shape == torn_slide.atlas.shape and torn.cut.dtype == np.bool_
        assert report.cut_px == torn.cut.sum() > 0
        assert report.fit_cut is not None and report.fit_cut_refit is not None
        assert report.explained_cut is not None and report.explained_cut_refit is not None

    def test_registration_to_the_cut_atlas_that_explains_the_tissue_better_is_used(
        self, torn_polished: SectionAlignment, torn_slide: synthetic.SyntheticSlide
    ) -> None:
        report = torn_polished.report

        assert report.candidate in (Candidate.CUT, Candidate.CUT_REFIT)
        explained = {
            Candidate.CUT: report.explained_cut,
            Candidate.CUT_REFIT: report.explained_cut_refit,
        }
        assert explained[report.candidate] == max(report.explained_cut, report.explained_cut_refit)
        assert explained[report.candidate] == variance_explained(
            torn_slide.tissue, torn_polished.registration.labels, torn_polished.masks.tissue
        )
        fits = {Candidate.CUT: report.fit_cut, Candidate.CUT_REFIT: report.fit_cut_refit}
        assert fits[report.candidate] > report.fit_first
        assert fits[report.candidate] == tissue_fit(
            torn_polished.registration.labels, torn_polished.masks.tissue
        )

    def test_labels_on_the_tear_do_not_count_towards_the_brightness_explained(
        self, torn: SectionAlignment, torn_slide: synthetic.SyntheticSlide
    ) -> None:
        tissue = torn.masks.tissue
        as_registered = variance_explained(torn_slide.tissue, torn.registration.labels, tissue)

        assert (torn.labels != torn.registration.labels).any()
        assert variance_explained(torn_slide.tissue, torn.labels, tissue) == as_registered

    def test_cut_lies_where_the_section_tore(
        self, torn: SectionAlignment, torn_slide: synthetic.SyntheticSlide
    ) -> None:
        assert torn.cut is not None
        tear = _tear_in_the_atlas(torn_slide)

        assert not (torn.cut & ~_grown(tear, MAX_CUT_PX_FROM_THE_TEAR)).any()
        cut_rows, tear_rows = np.flatnonzero(torn.cut.any(axis=1)), np.flatnonzero(tear.any(axis=1))
        assert np.ptp(cut_rows) > 0.8 * np.ptp(tear_rows)

    def test_cut_spares_the_ventricle_the_tear_crosses(
        self, torn: SectionAlignment, torn_slide: synthetic.SyntheticSlide
    ) -> None:
        assert torn.cut is not None
        ventricle = torn_slide.atlas_labels == synthetic.VENTRICLE

        assert (_tear_in_the_atlas(torn_slide) & ventricle).any()
        margin = CutLengths.for_pixel(10.0).ventricle_margin
        assert not (
            torn.cut & near_ventricles(torn_slide.atlas_labels, VENTRICLE_IDS, margin)
        ).any()

    def test_chosen_registration_maps_into_the_cut_atlas(
        self, torn: SectionAlignment, torn_slide: synthetic.SyntheticSlide
    ) -> None:
        assert torn.cut is not None
        chosen = torn.registration

        assert not chosen.atlas[torn.cut].any() and not chosen.atlas_labels[torn.cut].any()
        np.testing.assert_array_equal(chosen.atlas[~torn.cut], torn_slide.atlas[~torn.cut])
        np.testing.assert_array_equal(
            chosen.atlas_labels[~torn.cut], torn_slide.atlas_labels[~torn.cut]
        )

    def test_labels_do_not_remain_on_the_tear(
        self, torn: SectionAlignment, torn_first: FirstPass
    ) -> None:
        gaps = torn.masks.gaps
        first, chosen = torn_first.result.labels, torn.registration.labels

        assert (~np.isin(first[gaps], [0, *VENTRICLE_IDS])).sum() > 0.2 * gaps.sum()
        assert (~np.isin(chosen[gaps], [0, *VENTRICLE_IDS])).any()
        assert np.isin(torn.labels[gaps], [0, *VENTRICLE_IDS]).all()
        np.testing.assert_array_equal(torn.labels, clear_gaps(chosen, gaps, VENTRICLE_IDS))

    def test_ventricle_labels_stay_on_the_tear(self, torn: SectionAlignment) -> None:
        assert (torn.labels[torn.masks.gaps] == synthetic.VENTRICLE).any()

    def test_both_pieces_are_labelled(self, torn: SectionAlignment) -> None:
        count, pieces = cv2.connectedComponents(torn.masks.tissue.astype(np.uint8))

        assert count - 1 == 2
        for piece in (1, 2):
            assert (torn.labels > 0)[pieces == piece].mean() > MIN_PIECE_COVERAGE
        assert torn.report.tissue_coverage > MIN_PIECE_COVERAGE


class TestRegistrationsRun:
    """Which mask, which atlas and which affine each registration of a torn section gets."""

    @pytest.fixture
    def prepared(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> list[tuple[Prepared, sitk.Transform | None]]:
        real = section_module.prepare
        calls: list[tuple[Prepared, sitk.Transform | None]] = []

        def recording(*arguments: Any, affine: sitk.Transform | None = None) -> Prepared:
            result = real(*arguments, affine=affine)
            calls.append((result, affine))
            return result

        monkeypatch.setattr(section_module, "prepare", recording)
        return calls

    @pytest.fixture
    def field_fits(self, monkeypatch: pytest.MonkeyPatch) -> list[BoolImage]:
        """The section mask of every feature field that is fitted."""
        real = dense_module.optimise_field
        masks: list[BoolImage] = []

        def recording(*arguments: Any, **settings: Any) -> Any:
            masks.append(arguments[2])
            return real(*arguments, **settings)

        monkeypatch.setattr(dense_module, "optimise_field", recording)
        return masks

    @pytest.fixture
    def located(self, monkeypatch: pytest.MonkeyPatch) -> list[tuple[BoolImage, sitk.Transform]]:
        real = section_module.locate_cut
        calls: list[tuple[BoolImage, sitk.Transform]] = []

        def recording(torn: BoolImage, transform: sitk.Transform, *rest: Any) -> BoolImage:
            calls.append((torn, transform))
            return real(torn, transform, *rest)

        monkeypatch.setattr(section_module, "locate_cut", recording)
        return calls

    def test_first_pass_takes_the_outline_and_the_cut_candidates_the_solid_tissue(
        self,
        torn_slide: synthetic.SyntheticSlide,
        torn: SectionAlignment,
        prepared: list[tuple[Prepared, sitk.Transform | None]],
        field_fits: list[BoolImage],
    ) -> None:
        extracted: list[NDArray[np.uint8]] = []

        result = _align(torn_slide, extractor=_counting(extracted))

        assert result.cut is not None
        (first, first_affine), (kept, kept_affine), (refit, refit_affine) = prepared
        np.testing.assert_array_equal(first.section.mask, result.masks.outline)
        np.testing.assert_array_equal(kept.section.mask, result.masks.tissue)
        np.testing.assert_array_equal(refit.section.mask, result.masks.tissue)

        assert first.atlas is torn_slide.atlas
        for candidate in (kept, refit):
            np.testing.assert_array_equal(candidate.atlas == 0, (first.atlas == 0) | result.cut)
            np.testing.assert_array_equal(
                candidate.atlas_labels, np.where(result.cut, 0, torn_slide.atlas_labels)
            )

        assert first_affine is None and refit_affine is None
        assert kept_affine is first.affine
        assert kept.affine.GetParameters() == first.affine.GetParameters()
        assert refit.affine.GetParameters() != first.affine.GetParameters()

        for fitted, registered in zip(field_fits, (first, kept, refit), strict=True):
            assert fitted is registered.section.mask
        for candidate in (kept, refit):
            assert candidate.section.raw_features is first.section.raw_features
            assert candidate.section.contrast_tissue is first.section.contrast_tissue
        assert len(extracted) == 4
        np.testing.assert_array_equal(result.labels, torn.labels)

    def test_chosen_registration_starts_from_the_affine_its_candidate_was_given(
        self, torn: SectionAlignment, torn_first: FirstPass
    ) -> None:
        chosen_affine = _stage_parameters(torn.registration.transform)[0]
        kept_the_affine = chosen_affine == _stage_parameters(torn_first.result.transform)[0]

        assert kept_the_affine == (torn.report.candidate is Candidate.CUT)

    def test_torn_pixels_go_into_the_atlas_through_the_first_pass_without_its_polish(
        self,
        torn_slide: synthetic.SyntheticSlide,
        torn_first: FirstPass,
        located: list[tuple[BoolImage, sitk.Transform]],
    ) -> None:
        _align(torn_slide)

        ((torn_pixels, transform),) = located
        np.testing.assert_array_equal(
            torn_pixels, torn_tissue(torn_first.result.labels, torn_first.masks, VENTRICLE_IDS)
        )
        assert _stage_parameters(transform) == _stage_parameters(torn_first.result.before_polish)
        assert _stage_parameters(transform) == _stage_parameters(torn_first.result.transform)[:2]
        assert len(_stage_parameters(torn_first.result.transform)) == 3

    @pytest.mark.parametrize("pixel_um", [10.0, 20.0])
    def test_cut_is_located_with_its_limits_in_pixels_of_the_atlas_slice(
        self,
        torn_slide: synthetic.SyntheticSlide,
        monkeypatch: pytest.MonkeyPatch,
        pixel_um: float,
    ) -> None:
        real = section_module.locate_cut
        limits: list[CutLengths] = []

        def recording(*arguments: Any) -> BoolImage:
            limits.append(arguments[-1])
            return real(*arguments)

        monkeypatch.setattr(section_module, "locate_cut", recording)

        _align(torn_slide, atlas_pixel_um=pixel_um)

        assert limits == [CutLengths.for_pixel(pixel_um)]

    def test_atlas_pixel_that_is_no_length_is_refused_before_anything_is_registered(
        self, intact_slide: synthetic.SyntheticSlide
    ) -> None:
        extracted: list[NDArray[np.uint8]] = []

        with pytest.raises(ValueError, match="pixel of an atlas slice"):
            _align(intact_slide, extractor=_counting(extracted), atlas_pixel_um=0.0)

        assert extracted == []

    def test_torn_pixels_of_a_fallen_back_first_pass_go_through_its_affine(
        self,
        torn_slide: synthetic.SyntheticSlide,
        monkeypatch: pytest.MonkeyPatch,
        located: list[tuple[BoolImage, sitk.Transform]],
    ) -> None:
        real = section_module.register_dense
        registered: list[DenseResult] = []

        def falling_back(prepared: Prepared, settings: DenseRegistrationConfig) -> DenseResult:
            result = real(prepared, settings)
            if not registered:
                result = replace(result, transform=prepared.affine, used_affine_fallback=True)
            registered.append(result)
            return result

        monkeypatch.setattr(section_module, "register_dense", falling_back)

        result = _align(torn_slide)

        assert result.report.cut_origin is CutOrigin.AUTOMATIC
        assert [transform for _, transform in located] == [registered[0].transform]
        assert registered[0].transform is not registered[0].before_polish


class TestSwitchedOff:
    @pytest.fixture(scope="class")
    def switched_off(self, torn_slide: synthetic.SyntheticSlide) -> SectionAlignment:
        return _align(torn_slide, cut_settings=AtlasCutConfig(enabled=False))

    def test_no_cut_is_attempted_on_a_damaged_section(
        self, switched_off: SectionAlignment, torn: SectionAlignment
    ) -> None:
        report = switched_off.report

        assert report.damage == torn.report.damage >= MIN_DAMAGE
        assert report.cut_origin is CutOrigin.NONE
        assert report.candidate is Candidate.FIRST
        assert report.cut_px == 0
        assert report.fit_cut is None and report.fit_cut_refit is None
        assert switched_off.cut is None

    def test_result_is_the_first_pass_with_labels_off_the_gaps(
        self, switched_off: SectionAlignment, torn_first: FirstPass
    ) -> None:
        np.testing.assert_array_equal(switched_off.registration.labels, torn_first.result.labels)
        np.testing.assert_array_equal(switched_off.labels, torn_first.labels_off_the_gaps)
        assert np.isin(switched_off.labels[switched_off.masks.gaps], [0, *VENTRICLE_IDS]).all()

    def test_damage_below_the_limit_of_the_settings_attempts_no_cut(
        self, torn_slide: synthetic.SyntheticSlide, torn: SectionAlignment
    ) -> None:
        above = AtlasCutConfig(min_damage=min(2 * torn.report.damage, 1.0))

        result = _align(torn_slide, settings=_settings(polish=False), cut_settings=above)

        assert result.report.damage < above.min_damage
        assert result.report.cut_origin is CutOrigin.NONE
        assert result.cut is None

    def test_damage_at_the_limit_attempts_the_cut(
        self, torn_slide: synthetic.SyntheticSlide, torn: SectionAlignment
    ) -> None:
        at = AtlasCutConfig(min_damage=torn.report.damage)

        result = _align(torn_slide, cut_settings=at)

        assert result.report.cut_origin is CutOrigin.AUTOMATIC
        np.testing.assert_array_equal(result.labels, torn.labels)


class TestSearchWithoutACut:
    def test_search_that_finds_nothing_to_cut_keeps_the_first_pass(
        self, intact_slide: synthetic.SyntheticSlide, intact_first: FirstPass
    ) -> None:
        result = _align(intact_slide, cut_settings=AtlasCutConfig(min_damage=0.0))

        report = result.report
        assert 0.0 < report.damage < MIN_DAMAGE
        assert report.cut_origin is CutOrigin.AUTOMATIC
        assert report.candidate is Candidate.FIRST
        assert report.cut_px == 0
        assert report.fit_cut is None and report.fit_cut_refit is None
        assert result.cut is None
        np.testing.assert_array_equal(result.registration.labels, intact_first.result.labels)
        np.testing.assert_array_equal(result.labels, intact_first.labels_off_the_gaps)

    def test_search_whose_cut_would_erase_the_whole_atlas_keeps_the_first_pass(
        self,
        torn_slide: synthetic.SyntheticSlide,
        torn_first: FirstPass,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def everything(*_: object) -> BoolImage:
            return torn_slide.atlas_labels > 0

        monkeypatch.setattr(section_module, "locate_cut", everything)

        result = _align(torn_slide)

        report = result.report
        assert report.damage >= MIN_DAMAGE
        assert report.cut_origin is CutOrigin.AUTOMATIC
        assert report.candidate is Candidate.FIRST
        assert report.cut_px == 0
        assert report.fit_cut is None and report.fit_cut_refit is None
        assert result.cut is None
        np.testing.assert_array_equal(result.registration.labels, torn_first.result.labels)
        np.testing.assert_array_equal(result.labels, torn_first.labels_off_the_gaps)


class TestSuppliedCut:
    @staticmethod
    def _no_search(monkeypatch: pytest.MonkeyPatch) -> None:
        def refuse(*_: object) -> BoolImage:
            raise AssertionError("a supplied cut must not be searched for")

        monkeypatch.setattr(section_module, "locate_cut", refuse)

    def test_supplied_cut_is_used_in_place_of_a_search_and_reported_as_supplied(
        self,
        torn_slide: synthetic.SyntheticSlide,
        torn: SectionAlignment,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        assert torn.cut is not None
        edited = _grown(torn.cut, 1)
        assert edited.sum() > torn.cut.sum()
        self._no_search(monkeypatch)

        result = _align(torn_slide, cut=edited)

        assert result.report.cut_origin is CutOrigin.SUPPLIED
        assert result.cut is not None
        np.testing.assert_array_equal(result.cut, edited)
        assert result.report.cut_px == edited.sum()
        assert result.report.candidate in (Candidate.CUT, Candidate.CUT_REFIT)
        assert not result.registration.atlas_labels[edited].any()
        assert np.isin(result.labels[result.masks.gaps], [0, *VENTRICLE_IDS]).all()

    def test_supplied_cut_is_used_on_an_undamaged_section_with_the_search_switched_off(
        self, intact_slide: synthetic.SyntheticSlide, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        drawn = np.zeros(intact_slide.atlas.shape, bool)
        drawn[20:120, 66:69] = True
        self._no_search(monkeypatch)

        result = _align(
            intact_slide,
            settings=_settings(polish=False),
            cut_settings=AtlasCutConfig(enabled=False),
            cut=drawn,
        )

        assert result.report.damage < MIN_DAMAGE
        assert result.report.cut_origin is CutOrigin.SUPPLIED
        assert result.report.fit_cut is not None and result.report.fit_cut_refit is not None
        assert result.cut is not None
        np.testing.assert_array_equal(result.cut, drawn)

    def test_supplied_cut_changed_afterwards_leaves_the_result_as_it_was(
        self, intact_slide: synthetic.SyntheticSlide
    ) -> None:
        drawn = np.zeros(intact_slide.atlas.shape, bool)
        drawn[20:120, 66:69] = True
        as_supplied = drawn.copy()

        result = _align(intact_slide, settings=_settings(**BARE), extractor=None, cut=drawn)
        drawn[:] = False

        assert result.cut is not None
        np.testing.assert_array_equal(result.cut, as_supplied)
        assert result.report.cut_px == as_supplied.sum()

    def test_empty_supplied_cut_asks_for_none_on_a_damaged_section(
        self,
        torn_slide: synthetic.SyntheticSlide,
        torn_first: FirstPass,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._no_search(monkeypatch)

        result = _align(torn_slide, cut=np.zeros(torn_slide.atlas.shape, bool))

        assert result.report.damage >= MIN_DAMAGE
        assert result.report.cut_origin is CutOrigin.SUPPLIED
        assert result.report.candidate is Candidate.FIRST
        assert result.report.cut_px == 0
        assert result.report.fit_cut is None
        assert result.cut is None
        np.testing.assert_array_equal(result.labels, torn_first.labels_off_the_gaps)

    @pytest.mark.parametrize(
        ("cut", "message"),
        [
            (np.zeros(synthetic.ATLAS_SHAPE, np.uint8), "boolean image"),
            (np.zeros(synthetic.SECTION_SHAPE, bool), "boolean image"),
            (np.ones(synthetic.ATLAS_SHAPE, bool), "no labelled atlas pixels"),
        ],
        ids=["not boolean", "not of the atlas shape", "erases the whole atlas"],
    )
    def test_unusable_cut_is_refused(
        self, intact_slide: synthetic.SyntheticSlide, cut: NDArray, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            _align(intact_slide, cut=cut)


def _map_of(result: SectionAlignment) -> NDArray[np.float32]:
    """The dense map of the registration an alignment chose."""
    shape = result.labels.shape
    return dense_map(result.registration.transform, (shape[0], shape[1]))


def _flat_map(shape: tuple[int, ...]) -> NDArray[np.float32]:
    return np.zeros((*shape, 2), np.float32)


class TestFinalMap:
    def test_alignment_without_a_refiner_hands_back_the_map_of_its_registration(
        self, intact: SectionAlignment, torn: SectionAlignment
    ) -> None:
        for result in (intact, torn):
            assert result.positions.dtype == np.float32
            assert result.positions.shape == (*result.labels.shape, 2)
            np.testing.assert_array_equal(result.positions, _map_of(result))
            assert result.report.refined is False

    def test_final_folding_is_that_of_the_map_inside_the_tissue(
        self, intact_slide: synthetic.SyntheticSlide, intact: SectionAlignment
    ) -> None:
        tissue = intact.masks.tissue
        shape = intact_slide.tissue.shape

        assert intact.report.final_folding == map_folding_share(intact.positions, tissue)
        assert intact.report.final_folding == folding_share(
            intact.registration.transform, (shape[0], shape[1]), tissue
        )
        assert intact.report.final_folding == 0.0

    def test_fold_of_the_final_map_above_the_check_share_marks_the_section(
        self, intact_slide: synthetic.SyntheticSlide, intact: SectionAlignment
    ) -> None:
        tissue = intact.masks.tissue
        middle = int(np.median(np.flatnonzero(tissue.any(axis=0))))
        band = slice(middle, middle + 12)
        mirrored = intact.positions.copy()
        mirrored[:, band, 0] = mirrored[:, band, 0][:, ::-1]

        def refine(*_: Any) -> Refinement:
            return Refinement(labels=intact.registration.labels, positions=mirrored)

        result = _align(intact_slide, refine=refine)

        report = result.report
        assert report.refined is True
        assert report.folding == intact.report.folding <= _settings().folding_check
        assert report.final_folding == map_folding_share(mirrored, tissue)
        assert report.final_folding > _settings().folding_check
        assert report.check_folding is True
        assert intact.report.check_folding is False
        np.testing.assert_array_equal(result.positions, mirrored)


class TestRefine:
    def test_refiner_receives_the_chosen_registration_and_its_labels_and_map_are_the_result(
        self, torn_slide: synthetic.SyntheticSlide, torn: SectionAlignment
    ) -> None:
        received: list[tuple[Any, ...]] = []
        refined = np.full(torn_slide.tissue.shape, synthetic.THALAMUS, np.int64)
        refined[:, :100] = synthetic.VENTRICLE
        refined_map = torn.positions + np.float32(0.25)

        def refine(*arguments: Any) -> Refinement:
            received.append(arguments)
            return Refinement(labels=refined, positions=refined_map)

        result = _align(torn_slide, refine=refine)

        assert result.report.candidate is torn.report.candidate is not Candidate.FIRST
        chosen = result.registration
        ((tissue, atlas, atlas_labels, transform, tissue_mask, sigma),) = received
        assert tissue is torn_slide.tissue
        assert atlas is chosen.atlas and atlas_labels is chosen.atlas_labels
        assert transform is chosen.transform
        np.testing.assert_array_equal(tissue_mask, result.masks.tissue)
        assert sigma == _settings().label_vote_sigma

        gaps = result.masks.gaps
        np.testing.assert_array_equal(chosen.labels, torn.registration.labels)
        np.testing.assert_array_equal(result.labels, clear_gaps(refined, gaps, VENTRICLE_IDS))
        assert (result.labels[gaps] == synthetic.VENTRICLE).any()
        assert not (result.labels[gaps] == synthetic.THALAMUS).any()
        assert result.labels.dtype == np.uint32
        assert result.report.tissue_coverage == 1.0
        assert result.positions is refined_map
        assert result.report.refined is True
        assert result.report.final_folding == map_folding_share(refined_map, result.masks.tissue)

    def test_registration_that_fell_back_to_its_affine_is_not_refined(
        self, intact_slide: synthetic.SyntheticSlide, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = section_module.register_dense

        def falling_back(prepared: Prepared, settings: DenseRegistrationConfig) -> DenseResult:
            result = real(prepared, settings)
            return replace(
                result, transform=prepared.affine, folding=0.5, used_affine_fallback=True
            )

        def refine(*_: Any) -> Refinement:
            raise AssertionError("a registration that fell back to its affine is not refined")

        monkeypatch.setattr(section_module, "register_dense", falling_back)

        result = _align(intact_slide, refine=refine)

        report = result.report
        assert report.used_affine_fallback is True
        assert report.refined is False
        assert report.check_folding is True
        assert report.final_folding == 0.0
        np.testing.assert_array_equal(result.positions, _map_of(result))
        np.testing.assert_array_equal(
            result.labels,
            clear_gaps(result.registration.labels, result.masks.gaps, VENTRICLE_IDS),
        )

    @pytest.mark.parametrize(
        ("refined", "returned"),
        [
            (lambda _: None, "a Refinement; it returned NoneType"),
            (lambda shape: np.zeros(shape, np.uint32), "a Refinement; it returned ndarray"),
            (
                lambda shape: Refinement(np.zeros((4, 4), np.uint32), _flat_map(shape)),
                r"its labels.*uint32 with shape \(4, 4\)",
            ),
            (
                lambda shape: Refinement(np.zeros(shape, np.float32), _flat_map(shape)),
                "its labels.*float32",
            ),
            (
                lambda shape: Refinement(np.full(shape, -1, np.int64), _flat_map(shape)),
                "its labels.*int64 labels from -1 to -1",
            ),
            (
                lambda shape: Refinement(np.full(shape, 2**32, np.uint64), _flat_map(shape)),
                "its labels.*uint64 labels from 4294967296 to 4294967296",
            ),
            (
                lambda shape: Refinement(np.zeros(shape, np.uint32), None),  # type: ignore[arg-type]
                "its dense map.*NoneType",
            ),
            (
                lambda shape: Refinement(np.zeros(shape, np.uint32), _flat_map((4, 4))),
                r"its dense map.*float32 with shape \(4, 4, 2\)",
            ),
            (
                lambda shape: Refinement(
                    np.zeros(shape, np.uint32),
                    _flat_map(shape).astype(np.float64),  # type: ignore[arg-type]
                ),
                "its dense map.*float64",
            ),
        ],
        ids=[
            "nothing",
            "labels alone",
            "labels of another shape",
            "labels that are not integers",
            "a negative label",
            "a label too large",
            "no map",
            "a map of another shape",
            "a map in double precision",
        ],
    )
    def test_refiner_that_breaks_its_contract_is_named(
        self,
        intact_slide: synthetic.SyntheticSlide,
        refined: Callable[[tuple[int, ...]], Any],
        returned: str,
    ) -> None:
        with pytest.raises(ValueError, match=f"label refiner must return {returned}"):
            _align(
                intact_slide,
                settings=_settings(**BARE),
                extractor=None,
                refine=lambda tissue, *_: refined(tissue.shape),
            )


class _ScriptedLabels:
    """Labels made up for a registration, so that what they measure is known."""

    @pytest.fixture
    def masks(self, intact_slide: synthetic.SyntheticSlide) -> SectionMasks:
        return isolate_section(
            intact_slide.tissue, intact_slide.atlas_labels > 0, _predictor(intact_slide)
        )

    @pytest.fixture
    def following(
        self, intact_slide: synthetic.SyntheticSlide
    ) -> Callable[[BoolImage], NDArray[np.uint32]]:
        """Labels over an area that explain much of the tissue's brightness wherever it lies.

        One label holds the pixels brighter than the tissue's median and another the rest.
        """
        bright = intact_slide.tissue > np.median(intact_slide.tissue[intact_slide.section])

        def labels(area: BoolImage) -> NDArray[np.uint32]:
            split = np.where(bright, synthetic.CORTEX, synthetic.STRIATUM)
            return np.where(area, split, 0).astype(np.uint32)

        return labels

    @staticmethod
    def _blind(area: BoolImage) -> NDArray[np.uint32]:
        """One label over an area: labels that explain next to none of the tissue's brightness."""
        return np.where(area, synthetic.CORTEX, 0).astype(np.uint32)

    @staticmethod
    def _short_of(tissue: BoolImage, rows: int) -> BoolImage:
        """The tissue without its first rows: labels that fit it worse the more rows are left."""
        first_row = int(np.flatnonzero(tissue.any(axis=1))[0])
        shortened = tissue.copy()
        shortened[: first_row + rows] = False
        return shortened


class TestAcceptance(_ScriptedLabels):
    """The choice among registrations whose labels are scripted, so what they measure is known."""

    FOLDING = {"first": 0.001, "kept": 0.002, "refit": 0.06}

    @pytest.fixture
    def align_scripted(
        self, intact_slide: synthetic.SyntheticSlide, monkeypatch: pytest.MonkeyPatch
    ) -> Callable[..., SectionAlignment]:
        drawn = np.zeros(intact_slide.atlas.shape, bool)
        drawn[20:120, 66:69] = True

        def align(
            first: NDArray, kept: NDArray, refit: NDArray, **arguments: Any
        ) -> SectionAlignment:
            """Align with every registration scripted as its labels, or as the area of one label."""
            scripted = iter(zip(self.FOLDING.values(), (first, kept, refit), strict=True))

            def register(prepared: Prepared, settings: DenseRegistrationConfig) -> DenseResult:
                folding, labels = next(scripted)
                return DenseResult(
                    labels=self._blind(labels) if labels.dtype == np.bool_ else labels,
                    transform=prepared.affine,
                    before_polish=prepared.affine,
                    atlas=prepared.atlas,
                    atlas_labels=prepared.atlas_labels,
                    folding=folding,
                    used_affine_fallback=folding > settings.folding_limit,
                )

            monkeypatch.setattr(section_module, "register_dense", register)
            arguments.setdefault("settings", _settings(**BARE))
            return _align(intact_slide, extractor=None, cut=drawn, **arguments)

        return align

    def test_cut_candidates_worse_than_the_first_pass_by_more_than_the_margin_are_rejected(
        self,
        masks: SectionMasks,
        following: Callable[[BoolImage], NDArray[np.uint32]],
        align_scripted: Callable[..., SectionAlignment],
    ) -> None:
        worse, worst = self._short_of(masks.tissue, 30), self._short_of(masks.tissue, 40)
        margin = AtlasCutConfig().fit_margin

        result = align_scripted(masks.tissue, following(worse), worst)

        report = result.report
        assert report.fit_first == 1.0
        assert report.fit_cut == tissue_fit(worse.astype(np.uint8), masks.tissue)
        assert report.fit_cut_refit == tissue_fit(worst.astype(np.uint8), masks.tissue)
        assert report.fit_cut_refit < report.fit_cut < report.fit_first - margin
        assert report.candidate is Candidate.FIRST
        assert report.cut_origin is CutOrigin.SUPPLIED
        assert report.cut_px > 0 and result.cut is not None
        assert report.folding == self.FOLDING["first"]
        np.testing.assert_array_equal(result.registration.labels > 0, masks.tissue)
        np.testing.assert_array_equal(result.labels > 0, masks.tissue)

    def test_margin_is_the_one_of_the_settings(
        self,
        masks: SectionMasks,
        following: Callable[[BoolImage], NDArray[np.uint32]],
        align_scripted: Callable[..., SectionAlignment],
    ) -> None:
        worse, worst = self._short_of(masks.tissue, 30), self._short_of(masks.tissue, 40)

        result = align_scripted(
            masks.tissue, following(worse), worst, cut_settings=AtlasCutConfig(fit_margin=0.5)
        )

        assert result.report.explained_cut > result.report.explained_cut_refit
        assert result.report.candidate is Candidate.CUT
        np.testing.assert_array_equal(result.registration.labels > 0, worse)

    def test_cut_candidate_that_explains_more_of_the_tissue_is_used_though_the_other_fits_better(
        self,
        intact_slide: synthetic.SyntheticSlide,
        masks: SectionMasks,
        following: Callable[[BoolImage], NDArray[np.uint32]],
        align_scripted: Callable[..., SectionAlignment],
    ) -> None:
        first = self._short_of(masks.tissue, 30)
        explains = following(self._short_of(masks.tissue, 1))
        covers = self._blind(masks.tissue)

        kept_explains = align_scripted(first, explains, covers)
        refit_explains = align_scripted(first, covers, explains)

        report = kept_explains.report
        assert report.explained_cut == variance_explained(
            intact_slide.tissue, explains, masks.tissue
        )
        assert report.explained_cut_refit == variance_explained(
            intact_slide.tissue, covers, masks.tissue
        )
        assert report.explained_cut > report.explained_cut_refit
        assert report.fit_first < report.fit_cut < report.fit_cut_refit == 1.0
        assert report.candidate is Candidate.CUT
        np.testing.assert_array_equal(kept_explains.registration.labels, explains)

        report = refit_explains.report
        assert report.explained_cut_refit > report.explained_cut
        assert report.fit_first < report.fit_cut_refit < report.fit_cut == 1.0
        assert report.candidate is Candidate.CUT_REFIT
        np.testing.assert_array_equal(refit_explains.registration.labels, explains)

    def test_better_fitting_cut_candidate_is_used_when_the_brightness_explained_is_unknown(
        self,
        masks: SectionMasks,
        following: Callable[[BoolImage], NDArray[np.uint32]],
        align_scripted: Callable[..., SectionAlignment],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        first = self._short_of(masks.tissue, 30)
        explains = following(self._short_of(masks.tissue, 1))
        monkeypatch.setattr(section_module, "variance_explained", lambda *_: None)

        result = align_scripted(first, explains, self._blind(masks.tissue))

        report = result.report
        assert report.explained_cut is None and report.explained_cut_refit is None
        assert report.fit_first < report.fit_cut < report.fit_cut_refit == 1.0
        assert report.candidate is Candidate.CUT_REFIT

    def test_cut_candidate_within_the_margin_of_the_first_pass_is_used(
        self,
        masks: SectionMasks,
        following: Callable[[BoolImage], NDArray[np.uint32]],
        align_scripted: Callable[..., SectionAlignment],
    ) -> None:
        close, worse = following(self._short_of(masks.tissue, 1)), self._short_of(masks.tissue, 30)

        result = align_scripted(masks.tissue, worse, close)

        report = result.report
        assert report.explained_cut_refit > report.explained_cut
        assert report.fit_first - AtlasCutConfig().fit_margin < report.fit_cut_refit < 1.0
        assert report.candidate is Candidate.CUT_REFIT
        assert report.folding == self.FOLDING["refit"]
        assert report.check_folding is True
        assert report.used_affine_fallback is True
        np.testing.assert_array_equal(result.registration.labels, close)

    def test_cut_candidate_that_explains_more_is_rejected_below_the_margin_though_the_other_fits(
        self,
        masks: SectionMasks,
        following: Callable[[BoolImage], NDArray[np.uint32]],
        align_scripted: Callable[..., SectionAlignment],
    ) -> None:
        explains = following(self._short_of(masks.tissue, 30))
        margin = AtlasCutConfig().fit_margin

        result = align_scripted(masks.tissue, explains, masks.tissue)

        report = result.report
        assert report.explained_cut > report.explained_cut_refit
        assert report.fit_cut < report.fit_first - margin < report.fit_cut_refit
        assert report.candidate is Candidate.FIRST
        assert report.folding == self.FOLDING["first"]

    def test_cut_candidates_that_explain_the_tissue_alike_give_the_one_that_kept_the_affine(
        self,
        masks: SectionMasks,
        following: Callable[[BoolImage], NDArray[np.uint32]],
        align_scripted: Callable[..., SectionAlignment],
    ) -> None:
        worse = self._short_of(masks.tissue, 30)
        beyond_the_tissue = following(_grown(masks.tissue, 1))

        result = align_scripted(worse, beyond_the_tissue, following(masks.tissue))

        report = result.report
        assert report.explained_cut == report.explained_cut_refit
        assert report.fit_first < report.fit_cut < report.fit_cut_refit == 1.0
        assert report.candidate is Candidate.CUT
        assert report.folding == self.FOLDING["kept"]
        assert report.used_affine_fallback is False

    def test_fold_of_the_chosen_registration_above_the_check_share_marks_the_section(
        self, masks: SectionMasks, align_scripted: Callable[..., SectionAlignment]
    ) -> None:
        worse = self._short_of(masks.tissue, 30)
        check = (self.FOLDING["first"] + self.FOLDING["kept"]) / 2
        settings = _settings(**BARE, folding_check=check)

        first_chosen = align_scripted(masks.tissue, worse, worse, settings=settings)
        kept_chosen = align_scripted(worse, masks.tissue, masks.tissue, settings=settings)

        assert first_chosen.report.candidate is Candidate.FIRST
        assert first_chosen.report.folding < check
        assert first_chosen.report.check_folding is False
        assert kept_chosen.report.candidate is Candidate.CUT
        assert kept_chosen.report.folding > check
        assert kept_chosen.report.check_folding is True
        assert kept_chosen.report.used_affine_fallback is False

    def test_fold_at_the_check_share_does_not_mark_the_section(
        self, masks: SectionMasks, align_scripted: Callable[..., SectionAlignment]
    ) -> None:
        worse = self._short_of(masks.tissue, 30)
        settings = _settings(**BARE, folding_check=self.FOLDING["kept"])

        result = align_scripted(worse, masks.tissue, masks.tissue, settings=settings)

        assert result.report.candidate is Candidate.CUT
        assert result.report.folding == settings.folding_check
        assert result.report.check_folding is False


class TestChoiceBeforeThePolish(_ScriptedLabels):
    """The cut candidates chosen between without their polish, on a torn slide and scripted."""

    BEFORE = AtlasCutConfig(polish_both_candidates=False)

    @pytest.fixture
    def polishes(self, monkeypatch: pytest.MonkeyPatch) -> list[tuple[BoolImage, NDArray]]:
        """The section mask and the atlas slice of every polish that is fitted."""
        real = dense_module.polish_transform
        fitted: list[tuple[BoolImage, NDArray]] = []

        def recording(*arguments: Any, **settings: Any) -> sitk.Transform:
            fitted.append((arguments[2], arguments[1]))
            return real(*arguments, **settings)

        monkeypatch.setattr(dense_module, "polish_transform", recording)
        return fitted

    def test_only_the_first_pass_and_a_candidate_that_replaces_it_are_polished(
        self,
        torn_slide: synthetic.SyntheticSlide,
        polishes: list[tuple[BoolImage, NDArray]],
    ) -> None:
        result = _align(torn_slide, cut_settings=self.BEFORE)
        chosen_first = list(polishes)
        polishes.clear()
        both = _align(torn_slide, cut_settings=BOTH_POLISHED)

        assert result.cut is not None and both.cut is not None
        assert len(polishes) == 3
        first_mask, first_atlas = chosen_first[0]
        np.testing.assert_array_equal(first_mask, result.masks.outline)
        assert first_atlas is torn_slide.atlas
        replaced = result.report.candidate is not Candidate.FIRST
        assert len(chosen_first) == 1 + replaced
        for mask, atlas in chosen_first[1:]:
            np.testing.assert_array_equal(mask, result.masks.tissue)
            assert atlas is result.registration.atlas

    def test_report_says_whether_the_candidates_were_polished_when_they_were_chosen_between(
        self,
        torn: SectionAlignment,
        torn_polished: SectionAlignment,
        torn_first: FirstPass,
        intact: SectionAlignment,
    ) -> None:
        assert torn.report.polished_before_choice is False
        assert torn_polished.report.polished_before_choice is True
        assert intact.report.polished_before_choice is None
        assert torn_polished.report.fit_first == tissue_fit(
            torn_first.result.labels, torn_first.masks.tissue
        )

    def test_with_the_polish_off_both_settings_are_one_computation(
        self,
        masks: SectionMasks,
        following: Callable[[BoolImage], NDArray[np.uint32]],
        align_staged: Callable[..., tuple[SectionAlignment, list[tuple[str, bool]]]],
    ) -> None:
        tissue = masks.tissue
        unpolished = {
            "first": self._blind(self._short_of(tissue, 30)),
            "kept": following(self._short_of(tissue, 1)),
            "refit": self._blind(tissue),
        }
        settings = _settings(feature_field=False, polish=False)

        both, finished_both = align_staged(
            unpolished, {}, settings=settings, cut_settings=BOTH_POLISHED
        )
        before, finished_before = align_staged(
            unpolished, {}, settings=settings, cut_settings=self.BEFORE
        )

        assert finished_both == finished_before == []
        assert both.report.polished_before_choice is False
        assert before.report == both.report
        assert before.report.candidate is Candidate.CUT
        assert before.registration.labels is both.registration.labels is unpolished["kept"]

    FOLDED = 0.5

    @pytest.fixture
    def drawn_cut(self, intact_slide: synthetic.SyntheticSlide) -> BoolImage:
        drawn = np.zeros(intact_slide.atlas.shape, bool)
        drawn[20:120, 66:69] = True
        return drawn

    @pytest.fixture
    def align_staged(
        self,
        intact_slide: synthetic.SyntheticSlide,
        drawn_cut: BoolImage,
        monkeypatch: pytest.MonkeyPatch,
    ) -> Callable[..., tuple[SectionAlignment, list[tuple[str, bool]]]]:
        def align(
            unpolished: dict[str, NDArray[np.uint32]],
            polished: dict[str, NDArray[np.uint32]],
            *,
            fallen_back: tuple[tuple[str, bool], ...] = (),
            **arguments: Any,
        ) -> tuple[SectionAlignment, list[tuple[str, bool]]]:
            """Align with the labels of every registration scripted, without and with its polish.

            A registration named in ``fallen_back``, with whether it is the polished one, folds
            on ``FOLDED`` of the section and comes back as fallen back to its affine. The cut
            is the drawn one and the settings polish, unless others are handed in. Every
            registration has to be asked for under the settings of the alignment, or under
            those with the polish off.

            Returns the alignment and the registrations that were finished apart from their
            fit, each with whether it was polished.
            """
            run_settings = arguments.pop("settings", _settings(feature_field=False))
            without_polish = run_settings.model_copy(update={"polish": False})
            order = iter(("first", "kept", "refit"))
            names: dict[int, str] = {}
            fitted: dict[str, sitk.Transform] = {}
            finished: list[tuple[str, bool]] = []

            def result(prepared: Prepared, name: str, polish: bool) -> DenseResult:
                return DenseResult(
                    labels=(polished if polish else unpolished)[name],
                    transform=prepared.affine,
                    before_polish=fitted[name],
                    atlas=prepared.atlas,
                    atlas_labels=prepared.atlas_labels,
                    folding=self.FOLDED if (name, polish) in fallen_back else 0.0,
                    used_affine_fallback=(name, polish) in fallen_back,
                )

            def register(prepared: Prepared, settings: DenseRegistrationConfig) -> DenseResult:
                assert settings is run_settings or settings == without_polish
                name = next(order)
                names[id(prepared)] = name
                fitted[name] = sitk.TranslationTransform(2)
                return result(prepared, name, settings.polish)

            def finish(
                prepared: Prepared, before_polish: sitk.Transform, settings: DenseRegistrationConfig
            ) -> DenseResult:
                name = names[id(prepared)]
                assert before_polish is fitted[name]
                assert settings is run_settings or settings == without_polish
                finished.append((name, settings.polish))
                return result(prepared, name, settings.polish)

            monkeypatch.setattr(section_module, "register_dense", register)
            monkeypatch.setattr(section_module, "finish_registration", finish)
            arguments.setdefault("cut", drawn_cut)
            alignment = _align(intact_slide, settings=run_settings, extractor=None, **arguments)
            return alignment, finished

        return align

    def test_candidate_is_chosen_on_what_the_registrations_measure_without_their_polish(
        self,
        intact_slide: synthetic.SyntheticSlide,
        masks: SectionMasks,
        following: Callable[[BoolImage], NDArray[np.uint32]],
        align_staged: Callable[..., tuple[SectionAlignment, list[tuple[str, bool]]]],
    ) -> None:
        tissue = masks.tissue
        unpolished = {
            "first": self._blind(self._short_of(tissue, 30)),
            "kept": following(self._short_of(tissue, 1)),
            "refit": self._blind(tissue),
        }
        polished = {
            "first": self._blind(self._short_of(tissue, 20)),
            "kept": self._blind(self._short_of(tissue, 2)),
            "refit": following(tissue),
        }

        before, finished_before = align_staged(unpolished, polished, cut_settings=self.BEFORE)
        both, finished_both = align_staged(unpolished, polished, cut_settings=BOTH_POLISHED)

        report = before.report
        assert report.polished_before_choice is False
        assert report.candidate is Candidate.CUT
        assert finished_before == [("first", False), ("kept", True)]
        assert before.registration.labels is polished["kept"]
        assert report.fit_first == tissue_fit(unpolished["first"], tissue)
        assert report.fit_cut == tissue_fit(unpolished["kept"], tissue)
        assert report.fit_cut_refit == tissue_fit(unpolished["refit"], tissue)
        assert report.explained_cut == variance_explained(
            intact_slide.tissue, unpolished["kept"], tissue
        )
        assert report.explained_cut_refit == variance_explained(
            intact_slide.tissue, unpolished["refit"], tissue
        )
        assert report.explained_cut > report.explained_cut_refit

        report = both.report
        assert report.polished_before_choice is True
        assert report.candidate is Candidate.CUT_REFIT
        assert finished_both == []
        assert both.registration.labels is polished["refit"]
        assert report.fit_first == tissue_fit(polished["first"], tissue)
        assert report.fit_cut == tissue_fit(polished["kept"], tissue)
        assert report.explained_cut_refit > report.explained_cut

    def test_first_pass_is_kept_as_it_was_polished_and_no_candidate_is(
        self,
        masks: SectionMasks,
        following: Callable[[BoolImage], NDArray[np.uint32]],
        align_staged: Callable[..., tuple[SectionAlignment, list[tuple[str, bool]]]],
    ) -> None:
        tissue = masks.tissue
        unpolished = {
            "first": self._blind(tissue),
            "kept": following(self._short_of(tissue, 30)),
            "refit": self._blind(self._short_of(tissue, 40)),
        }
        polished = {
            "first": following(tissue),
            "kept": following(tissue),
            "refit": unpolished["refit"],
        }

        result, finished = align_staged(unpolished, polished, cut_settings=self.BEFORE)

        report = result.report
        assert report.fit_cut < report.fit_first - self.BEFORE.fit_margin
        assert report.candidate is Candidate.FIRST
        assert finished == [("first", False)]
        assert result.registration.labels is polished["first"]

    def test_margin_is_held_against_the_first_pass_without_its_polish(
        self,
        masks: SectionMasks,
        following: Callable[[BoolImage], NDArray[np.uint32]],
        align_staged: Callable[..., tuple[SectionAlignment, list[tuple[str, bool]]]],
    ) -> None:
        tissue = masks.tissue
        unpolished = {
            "first": self._blind(self._short_of(tissue, 30)),
            "kept": following(self._short_of(tissue, 20)),
            "refit": self._blind(self._short_of(tissue, 40)),
        }
        polished = {
            "first": self._blind(tissue),
            "kept": following(tissue),
            "refit": unpolished["refit"],
        }

        result, finished = align_staged(unpolished, polished, cut_settings=self.BEFORE)

        report = result.report
        polished_first = tissue_fit(polished["first"], tissue)
        assert report.fit_first < report.fit_cut < polished_first - self.BEFORE.fit_margin
        assert report.candidate is Candidate.CUT
        assert finished == [("first", False), ("kept", True)]
        assert result.registration.labels is polished["kept"]

    def test_first_pass_that_fell_back_gives_the_cut_through_its_affine_and_is_kept_as_it_is(
        self,
        masks: SectionMasks,
        following: Callable[[BoolImage], NDArray[np.uint32]],
        align_staged: Callable[..., tuple[SectionAlignment, list[tuple[str, bool]]]],
        drawn_cut: BoolImage,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        tissue = masks.tissue
        unpolished = {
            "first": self._blind(tissue),
            "kept": following(self._short_of(tissue, 30)),
            "refit": self._blind(self._short_of(tissue, 40)),
        }
        polished = {
            "first": self._blind(self._short_of(tissue, 10)),
            "kept": following(tissue),
            "refit": following(tissue),
        }
        located: list[sitk.Transform] = []

        def locate(torn: BoolImage, transform: sitk.Transform, *_: Any) -> BoolImage:
            located.append(transform)
            return drawn_cut

        monkeypatch.setattr(section_module, "locate_cut", locate)

        result, finished = align_staged(
            unpolished,
            polished,
            fallen_back=(("first", True),),
            cut=None,
            cut_settings=AtlasCutConfig(min_damage=0.0),
        )

        report, kept_first = result.report, result.registration
        assert report.cut_origin is CutOrigin.AUTOMATIC
        assert report.cut_px == drawn_cut.sum()
        assert located == [kept_first.transform]
        assert kept_first.transform is not kept_first.before_polish
        assert finished == [("first", False)]
        assert report.polished_before_choice is False
        assert report.fit_first == tissue_fit(unpolished["first"], tissue) == 1.0
        assert tissue_fit(polished["first"], tissue) < 1.0
        assert report.fit_cut < report.fit_first - AtlasCutConfig().fit_margin
        assert report.candidate is Candidate.FIRST
        assert kept_first.labels is polished["first"]
        assert kept_first.used_affine_fallback is True
        assert report.used_affine_fallback is True
        assert report.folding == self.FOLDED

    def test_chosen_candidate_that_folds_once_polished_is_kept_with_its_affine(
        self,
        intact_slide: synthetic.SyntheticSlide,
        masks: SectionMasks,
        following: Callable[[BoolImage], NDArray[np.uint32]],
        align_staged: Callable[..., tuple[SectionAlignment, list[tuple[str, bool]]]],
    ) -> None:
        tissue = masks.tissue
        unpolished = {
            "first": self._blind(self._short_of(tissue, 30)),
            "kept": following(self._short_of(tissue, 1)),
            "refit": self._blind(tissue),
        }
        polished = {
            "first": self._blind(self._short_of(tissue, 20)),
            "kept": self._blind(self._short_of(tissue, 10)),
            "refit": following(tissue),
        }

        def refine(*_: Any) -> Refinement:
            raise AssertionError("a registration that fell back to its affine is not refined")

        result, finished = align_staged(
            unpolished, polished, fallen_back=(("kept", True),), refine=refine
        )

        report = result.report
        assert report.candidate is Candidate.CUT
        assert finished == [("first", False), ("kept", True)]
        assert result.registration.labels is polished["kept"]
        assert result.registration.used_affine_fallback is True
        np.testing.assert_array_equal(
            result.labels, clear_gaps(polished["kept"], masks.gaps, VENTRICLE_IDS)
        )
        assert report.used_affine_fallback is True
        assert report.folding == self.FOLDED
        assert report.check_folding is True
        assert report.refined is False
        assert report.polished_before_choice is False
        assert report.fit_cut == tissue_fit(unpolished["kept"], tissue)
        assert report.fit_cut != tissue_fit(polished["kept"], tissue)
        assert report.fit_cut_refit == tissue_fit(unpolished["refit"], tissue)
        assert report.explained_cut == variance_explained(
            intact_slide.tissue, unpolished["kept"], tissue
        )
        assert report.explained_cut_refit == variance_explained(
            intact_slide.tissue, unpolished["refit"], tissue
        )


class TestReport:
    @staticmethod
    def _assert_plain(as_dict: dict[str, Any]) -> None:
        for key, value in as_dict.items():
            assert type(key) is str
            assert value is None or type(value) in (float, int, bool, str), (key, type(value))
        assert json.loads(json.dumps(as_dict, allow_nan=False)) == as_dict

    def test_report_of_a_cut_section_survives_strict_json(self, torn: SectionAlignment) -> None:
        as_dict = torn.report.to_dict()

        self._assert_plain(as_dict)
        assert None not in as_dict.values()
        assert as_dict["candidate"] == torn.report.candidate.value
        assert as_dict["cut_origin"] == "automatic"
        assert as_dict["cut_px"] == torn.report.cut_px
        assert as_dict["damage"] == torn.report.damage
        assert as_dict["explained_cut"] == torn.report.explained_cut
        assert as_dict["explained_cut_refit"] == torn.report.explained_cut_refit
        assert as_dict["polished_before_choice"] is False

    def test_report_of_an_intact_section_has_no_measures_of_cut_candidates(
        self, intact: SectionAlignment
    ) -> None:
        as_dict = intact.report.to_dict()

        self._assert_plain(as_dict)
        assert as_dict["fit_cut"] is None and as_dict["fit_cut_refit"] is None
        assert as_dict["explained_cut"] is None and as_dict["explained_cut_refit"] is None
        assert as_dict["polished_before_choice"] is None
        assert as_dict["candidate"] == "first" and as_dict["cut_origin"] == "none"

    def test_numpy_scalars_and_numbers_json_cannot_hold_become_plain(self) -> None:
        report = AlignmentReport(
            gap_share=np.float32(0.25),  # type: ignore[arg-type]
            outline_rebuilt=np.bool_(True),  # type: ignore[arg-type]
            damage=float("nan"),
            cut_px=np.int64(12),  # type: ignore[arg-type]
            candidate=Candidate.CUT_REFIT,
            cut_origin=CutOrigin.SUPPLIED,
            polished_before_choice=np.bool_(False),  # type: ignore[arg-type]
            fit_first=np.float64(0.5),  # type: ignore[arg-type]
            fit_cut=float("inf"),
            fit_cut_refit=None,
            explained_cut=np.float32(0.125),  # type: ignore[arg-type]
            explained_cut_refit=None,
            tissue_coverage=1.0,
            folding=0.0,
            check_folding=np.bool_(False),  # type: ignore[arg-type]
            used_affine_fallback=False,
            refined=np.bool_(True),  # type: ignore[arg-type]
            final_folding=np.float32(0.5),  # type: ignore[arg-type]
        )

        as_dict = report.to_dict()

        self._assert_plain(as_dict)
        assert as_dict == {
            "gap_share": 0.25,
            "outline_rebuilt": True,
            "damage": None,
            "cut_px": 12,
            "candidate": "cut_refit",
            "cut_origin": "supplied",
            "polished_before_choice": False,
            "fit_first": 0.5,
            "fit_cut": None,
            "fit_cut_refit": None,
            "explained_cut": 0.125,
            "explained_cut_refit": None,
            "tissue_coverage": 1.0,
            "folding": 0.0,
            "check_folding": False,
            "used_affine_fallback": False,
            "refined": True,
            "final_folding": 0.5,
        }
