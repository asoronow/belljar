"""Alignment of a whole section on synthetic slides, with stand-ins for both models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest

from belljar.config import AtlasCutConfig, DenseRegistrationConfig
from belljar.registration.atlas_cut import (
    Candidate,
)
from belljar.registration.section import (
    CutOrigin,
    SectionAlignment,
    align_section,
)
from tests import registration_synthetic as synthetic

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from belljar.registration.features import FeatureExtractor

    BoolImage = NDArray[np.bool_]

VENTRICLE_IDS = np.array([synthetic.VENTRICLE])
MIN_DAMAGE = AtlasCutConfig().min_damage

# Enough steps for the fits to settle on a synthetic section.
SETTINGS = {
    "feature_components": 6,
    "exact": True,
    "field_iterations": 40,
    "polish_iterations": 5,
}

MAX_CUT_PX_FROM_THE_TEAR = 10
MIN_PIECE_COVERAGE = 0.95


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

    def test_cut_lies_where_the_section_tore(
        self, torn: SectionAlignment, torn_slide: synthetic.SyntheticSlide
    ) -> None:
        assert torn.cut is not None
        tear = _tear_in_the_atlas(torn_slide)

        assert not (torn.cut & ~_grown(tear, MAX_CUT_PX_FROM_THE_TEAR)).any()
        cut_rows, tear_rows = np.flatnonzero(torn.cut.any(axis=1)), np.flatnonzero(tear.any(axis=1))
        assert np.ptp(cut_rows) > 0.8 * np.ptp(tear_rows)

    def test_both_pieces_are_labelled(self, torn: SectionAlignment) -> None:
        count, pieces = cv2.connectedComponents(torn.masks.tissue.astype(np.uint8))

        assert count - 1 == 2
        for piece in (1, 2):
            assert (torn.labels > 0)[pieces == piece].mean() > MIN_PIECE_COVERAGE
        assert torn.report.tissue_coverage > MIN_PIECE_COVERAGE
