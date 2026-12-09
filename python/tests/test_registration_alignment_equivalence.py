"""Alignment of a whole section must reproduce what the fixtures recorded for it.

The fixtures hold, for three sections, the labels recorded without refinement
and off the gaps, and beside them what was measured and decided on the way:
the share of gaps, whether the outline was rebuilt, the damage, the size of
the cut, the fit of every registration, how much of the tissue's brightness
the labels of each registration to the cut atlas explain, and the
registration the labels were taken from. One of the sections is intact and
two are damaged.

The recorded choice was made among registrations to the cut atlas that were
both polished, so the sections are aligned that way. One damaged section is
aligned once more with those registrations chosen between before their
polish. On it both ways take the same registration, and the labels are then
those of the first alignment to the pixel: the fits run on one thread here,
so the same fit gives the same transform.

Both models run as this machine's libraries compute them, so the alignment is
held to bounds. These tests need the fixture folder, the weights of both
models and their libraries, are skipped without any of them, and never
download.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from belljar.config import AtlasCutConfig, DenseRegistrationConfig
from belljar.evaluation.structures import StructureGroups
from belljar.registration.atlas_cut import Candidate
from belljar.registration.section import CutOrigin, SectionAlignment, align_section
from tests import registration_fixtures as fixtures
from tests import registration_recorded as recorded_runs
from tests.registration_recorded import EXACT_STEMS, RECORDED_CUT_SETTINGS

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from belljar.registration.features import FeatureExtractor
    from belljar.registration.section_mask import PointPromptPredictor

pytestmark = pytest.mark.slow

SETTINGS = DenseRegistrationConfig(exact=True)

# Builds of torch round the features of the model in their last bits, and every fit after
# them moves a little with that. The damage and the fits are shares of the tissue area.
MAX_SHARE_DIFFERENCE = 0.005
# The brightness that labels explain depends on where every label boundary lies, not on the
# outline alone, so it moves more than a fit does, and most where the affine was fitted again.
MAX_EXPLAINED_DIFFERENCE = 0.025
# The cut follows the first pass, so its line lies a few pixels aside under other features.
MAX_CUT_PX_DIFFERENCE = 0.05
# A section that keeps its first pass differs as one dense registration does. On a cut
# section the cut moves as well, and the registrations to the cut atlas start from it.
MAX_DIFFERING_SHARE_OF_LABELLED = {"281": 0.03, "R219_s010": 0.07, "R309_s004": 0.09}
# A damaged section on which the choice before the polish and the choice among polished
# registrations take the same candidate. On R219_s010 they do not.
CHOSEN_ALIKE = "R309_s004"


@dataclass(frozen=True, eq=False)
class Case:
    """One section of the fixtures, aligned, with what was recorded for it.

    ``align`` aligns the section again under other settings of the cut.
    """

    stem: str
    alignment: SectionAlignment
    align: Callable[[AtlasCutConfig], SectionAlignment]
    labels: NDArray[np.uint32]
    info: dict[str, Any]

    @property
    def candidate(self) -> Candidate:
        """The registration the recorded labels were taken from."""
        used = self.info["cut_used"]
        return Candidate(used) if used else Candidate.FIRST


@pytest.fixture(scope="module")
def manifest() -> fixtures.RegistrationManifest:
    return recorded_runs.manifest()


@pytest.fixture(scope="module")
def predictor() -> PointPromptPredictor:
    return recorded_runs.sam_predictor()


@pytest.fixture(scope="module")
def extractor() -> FeatureExtractor:
    return recorded_runs.feature_extractor(SETTINGS)


@pytest.fixture(scope="module")
def ventricle_ids() -> NDArray[np.int64]:
    try:
        structure_map = fixtures.load_structure_map()
    except FileNotFoundError as missing:
        pytest.skip(str(missing))
    return StructureGroups.from_structure_map(structure_map).ventricles


@pytest.fixture(scope="module")
def aligned(
    manifest: fixtures.RegistrationManifest,
    predictor: PointPromptPredictor,
    extractor: FeatureExtractor,
    ventricle_ids: NDArray[np.int64],
) -> Callable[[str], Case]:
    """The case of a stem, aligned the first time it is asked for."""
    cases: dict[str, Case] = {}

    def case(stem: str) -> Case:
        if stem not in cases:
            cases[stem] = _case(stem, manifest, predictor, extractor, ventricle_ids)
        return cases[stem]

    return case


@pytest.fixture(scope="module", params=EXACT_STEMS)
def case(request: pytest.FixtureRequest, aligned: Callable[[str], Case]) -> Case:
    return aligned(request.param)


def _case(
    stem: str,
    manifest: fixtures.RegistrationManifest,
    predictor: PointPromptPredictor,
    extractor: FeatureExtractor,
    ventricle_ids: NDArray[np.int64],
) -> Case:
    with np.load(recorded_runs.recorded_file(stem, "stages.npz")) as stages:
        labels = stages["after_cut"]
    info = json.loads(recorded_runs.recorded_file(stem, "info.json").read_text(encoding="utf-8"))
    section = fixtures.load_section(manifest.exact[stem].section, manifest)

    def align(cut_settings: AtlasCutConfig) -> SectionAlignment:
        return align_section(
            section.tissue,
            section.atlas,
            section.labels,
            atlas_pixel_um=10.0,
            predictor=predictor,
            extractor=extractor,
            ventricle_ids=ventricle_ids,
            settings=SETTINGS,
            cut_settings=cut_settings,
        )

    return Case(
        stem=stem, alignment=align(RECORDED_CUT_SETTINGS), align=align, labels=labels, info=info
    )


def test_labels_are_taken_from_the_recorded_registration(case: Case) -> None:
    report = case.alignment.report

    assert report.candidate is case.candidate
    assert report.outline_rebuilt is case.info["outline_rebuilt"]
    assert report.cut_origin is (CutOrigin.AUTOMATIC if case.info["cut_px"] else CutOrigin.NONE)
    assert not report.used_affine_fallback


def test_recorded_measures_are_reproduced(case: Case) -> None:
    report, info = case.alignment.report, case.info

    assert report.gap_share == pytest.approx(info["gap_frac"], abs=MAX_SHARE_DIFFERENCE)
    assert report.damage == pytest.approx(info["damage"], abs=MAX_SHARE_DIFFERENCE)
    assert report.fit_first == pytest.approx(info["fit_first"], abs=MAX_SHARE_DIFFERENCE)
    for name, bound in (
        ("fit_cut", MAX_SHARE_DIFFERENCE),
        ("fit_cut_refit", MAX_SHARE_DIFFERENCE),
        ("explained_cut", MAX_EXPLAINED_DIFFERENCE),
        ("explained_cut_refit", MAX_EXPLAINED_DIFFERENCE),
    ):
        if name in info:
            assert getattr(report, name) == pytest.approx(info[name], abs=bound)
        else:
            assert getattr(report, name) is None
    assert abs(report.cut_px - info["cut_px"]) <= MAX_CUT_PX_DIFFERENCE * info["cut_px"]


def test_recorded_labels_are_reproduced(case: Case) -> None:
    labels = case.alignment.labels
    assert case.labels.any()

    differing = labels != case.labels
    labelled = (labels > 0) | (case.labels > 0)
    assert differing.sum() <= MAX_DIFFERING_SHARE_OF_LABELLED[case.stem] * labelled.sum()


def test_choice_before_the_polish_takes_the_same_candidate_and_gives_the_same_labels(
    aligned: Callable[[str], Case],
) -> None:
    case = aligned(CHOSEN_ALIKE)
    polished = case.alignment

    unpolished = case.align(AtlasCutConfig(polish_both_candidates=False))

    assert polished.cut is not None
    assert polished.report.polished_before_choice is True
    assert unpolished.report.polished_before_choice is False
    np.testing.assert_array_equal(unpolished.cut, polished.cut)
    assert unpolished.report.candidate is polished.report.candidate is not Candidate.FIRST
    np.testing.assert_array_equal(unpolished.labels, polished.labels)
    np.testing.assert_array_equal(unpolished.positions, polished.positions)
