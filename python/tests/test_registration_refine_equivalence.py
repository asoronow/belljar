"""An alignment with the refinement must reproduce the labels the fixtures recorded for it.

The fixtures hold, for three sections, the labels recorded with and without
the refinement. Both models run as this machine's libraries compute them, so
the alignment is held to bounds. These tests need the fixture folder, the
weights of both models and their libraries, are skipped without any of them,
and never download.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from belljar.atlas.structure_groups import StructureGroups
from belljar.config import DenseRegistrationConfig, RefinementConfig
from belljar.registration.refine import SectionRefiner, label_refiner
from belljar.registration.section import SectionAlignment, align_section
from tests import registration_fixtures as fixtures
from tests import registration_recorded as recorded_runs
from tests.registration_recorded import EXACT_STEMS

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray

    from belljar.registration.features import FeatureExtractor
    from belljar.registration.section_mask import PointPromptPredictor

pytestmark = pytest.mark.slow

SETTINGS = DenseRegistrationConfig(exact=True)
# torch splits a sum over an image among its threads, so their number decides the last bits
# of the sum, and the laminar fit carries them into its residual: on the two larger sections
# it moves by up to 0.05 px between four threads and ten. The fixtures were recorded with four.
RECORDED_TORCH_THREADS = 4

# In a whole alignment the registration that is refined differs as well, as an alignment
# without refinement does, and on a cut section the cut with it.
MAX_DIFFERING_SHARE_OF_LABELLED = {"281": 0.03, "R219_s010": 0.07, "R309_s004": 0.09}


@dataclass(frozen=True, eq=False)
class Case:
    """One section of the fixtures with what was recorded of its refinement."""

    stem: str
    section: fixtures.FixtureSection
    labels: NDArray[np.uint32]
    labels_without_refinement: NDArray[np.uint32]


@pytest.fixture(scope="module", autouse=True)
def torch_threads_of_the_recorded_runs() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(RECORDED_TORCH_THREADS)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def manifest() -> fixtures.RegistrationManifest:
    return recorded_runs.manifest()


@pytest.fixture(scope="module")
def groups() -> StructureGroups:
    try:
        structure_map = fixtures.load_structure_map()
    except FileNotFoundError as missing:
        pytest.skip(str(missing))
    return StructureGroups.from_structure_map(structure_map)


@pytest.fixture(scope="module")
def predictor() -> PointPromptPredictor:
    return recorded_runs.sam_predictor()


@pytest.fixture(scope="module")
def extractor() -> FeatureExtractor:
    return recorded_runs.feature_extractor(SETTINGS)


@pytest.fixture(scope="module")
def refiner(extractor: FeatureExtractor, groups: StructureGroups) -> SectionRefiner:
    refiner = label_refiner(extractor, groups, RefinementConfig())
    assert refiner is not None
    return refiner


@pytest.fixture(scope="module", params=EXACT_STEMS)
def case(request: pytest.FixtureRequest, manifest: fixtures.RegistrationManifest) -> Case:
    stem = request.param
    with np.load(recorded_runs.recorded_file(stem, "stages.npz")) as stages:
        labels, unrefined = stages["final"], stages["after_cut"]
    return Case(
        stem=stem,
        section=fixtures.load_section(manifest.exact[stem].section, manifest),
        labels=labels,
        labels_without_refinement=unrefined,
    )


@pytest.fixture(scope="module")
def alignment(
    case: Case,
    predictor: PointPromptPredictor,
    extractor: FeatureExtractor,
    refiner: SectionRefiner,
    groups: StructureGroups,
) -> SectionAlignment:
    return align_section(
        case.section.tissue,
        case.section.atlas,
        case.section.labels,
        atlas_pixel_um=10.0,
        predictor=predictor,
        extractor=extractor,
        ventricle_ids=groups.ventricles,
        settings=SETTINGS,
        cut_settings=recorded_runs.RECORDED_CUT_SETTINGS,
        refine=refiner,
    )


def test_recorded_labels_are_reproduced_by_the_whole_alignment(
    case: Case, alignment: SectionAlignment
) -> None:
    labels = alignment.labels
    assert case.labels.any()

    differing = labels != case.labels
    labelled = (labels > 0) | (case.labels > 0)
    assert differing.sum() <= MAX_DIFFERING_SHARE_OF_LABELLED[case.stem] * labelled.sum()


def test_whole_alignment_is_nearer_the_refined_labels_than_the_unrefined_ones(
    case: Case, alignment: SectionAlignment
) -> None:
    labels = alignment.labels

    from_refined = (labels != case.labels).sum()
    from_unrefined = (labels != case.labels_without_refinement).sum()
    assert (case.labels != case.labels_without_refinement).any()
    assert from_refined < from_unrefined
