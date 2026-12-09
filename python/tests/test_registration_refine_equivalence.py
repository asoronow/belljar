"""The refinement must reproduce what the fixtures recorded for it.

The fixtures hold, for three sections, what the refinement of the chosen
registration was handed and what it made of it: the atlas slice the
registration maps into, the tissue mask and the dense map; the reduced
features of every fitted tile; the residual of each step and the map it left;
and the labels, before and after they come off the gaps.

    from the recorded features  No model runs: the tiles are fitted on the
                                recorded features and the laminar step on the
                                recorded map, so every stage must be
                                identical. Needs the fixture folder only.
    with the model              The tile features come from the model as this
                                machine's libraries compute it, so the
                                refinement of the recorded map and the
                                alignment of the whole section are held to
                                bounds. Needs the libraries and weights of
                                the models as well, and never downloads.

Either is skipped when what it needs is missing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest
import torch

from belljar.config import DenseRegistrationConfig, RefinementConfig
from belljar.evaluation.structures import StructureGroups
from belljar.registration.atlas_cut import clear_gaps
from belljar.registration.labels import map_folding_share, sample_labels, smooth_labels
from belljar.registration.refine import SectionRefiner, label_refiner, sample_image, shift_map
from belljar.registration.refine_laminar import laminar_residual
from belljar.registration.refine_tiles import tile_residual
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

# Builds of torch round the model's features differently in their last bits, and the fit of
# each tile turns that into a residual a fraction of a pixel apart. Both bounds are on the
# distance, inside the tissue, between where a pixel is sent and where it was recorded to be.
MAX_MEAN_PX_FROM_THE_RECORDED_MAP = 0.2
MAX_P99_PX_FROM_THE_RECORDED_MAP = 2.0
# A map a fraction of a pixel apart moves labels along region boundaries only.
MAX_DIFFERING_SHARE_FROM_THE_RECORDED_MAP = 0.01
MAX_PX_FROM_A_BOUNDARY = 3.0
# In a whole alignment the registration that is refined differs as well, as an alignment
# without refinement does, and on a cut section the cut with it.
MAX_DIFFERING_SHARE_OF_LABELLED = {"281": 0.03, "R219_s010": 0.07, "R309_s004": 0.09}
# The map an alignment hands back lies as far from the recorded one as its registration does,
# further where the cut moved with it. The mean distance inside the tissue was measured at
# 0.42, 1.27 and 1.69 px.
MAX_MEAN_PX_FROM_THE_RECORDED_MAP_OF_AN_ALIGNMENT = {
    "281": 0.6,
    "R219_s010": 1.8,
    "R309_s004": 2.4,
}


@dataclass(frozen=True, eq=False)
class Case:
    """One section of the fixtures with what was recorded of its refinement."""

    stem: str
    section: fixtures.FixtureSection
    atlas: NDArray[np.uint8]
    atlas_labels: NDArray[np.uint32]
    tissue_mask: NDArray[np.bool_]
    gaps: NDArray[np.bool_]
    map_before: NDArray[np.float32]
    tile_features: tuple[NDArray[np.float32], NDArray[np.float32]]
    tile_residual: NDArray[np.float32]
    map_after_tiles: NDArray[np.float32]
    laminar_residual: NDArray[np.float32]
    map_after: NDArray[np.float32]
    labels_before_clearing: NDArray[np.uint32]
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
        gaps, labels, unrefined = stages["gaps"], stages["final"], stages["after_cut"]
    with np.load(recorded_runs.recorded_file(stem, "refine.npz")) as recorded:
        return Case(
            stem=stem,
            section=fixtures.load_section(manifest.exact[stem].section, manifest),
            atlas=recorded["atlas"],
            atlas_labels=recorded["atlas_labels"],
            tissue_mask=recorded["tissue_mask"],
            gaps=gaps,
            map_before=recorded["map_before"],
            tile_features=(recorded["tile_tissue_features"], recorded["tile_atlas_features"]),
            tile_residual=recorded["tile_residual"],
            map_after_tiles=recorded["map_after_tiles"],
            laminar_residual=recorded["laminar_residual"],
            map_after=recorded["map_after"],
            labels_before_clearing=recorded["labels_before_clearing"],
            labels=labels,
            labels_without_refinement=unrefined,
        )


@pytest.fixture(scope="module")
def refined_with_the_model(case: Case, refiner: SectionRefiner) -> NDArray[np.float32]:
    return refiner.refine_map(
        case.section.tissue, case.atlas, case.atlas_labels, case.map_before, case.tissue_mask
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


def _distance_to_a_boundary(labels: NDArray[np.uint32]) -> NDArray[np.float32]:
    """Distance from every pixel to the nearest pixel that touches another label."""
    boundary = np.zeros(labels.shape, bool)
    down = labels[:-1] != labels[1:]
    right = labels[:, :-1] != labels[:, 1:]
    boundary[:-1] |= down
    boundary[1:] |= down
    boundary[:, :-1] |= right
    boundary[:, 1:] |= right
    return cv2.distanceTransform((~boundary).astype(np.uint8), cv2.DIST_L2, 5)


def test_tile_residual_is_identical_from_the_recorded_tile_features(
    case: Case, groups: StructureGroups
) -> None:
    replayed = iter(zip(*case.tile_features, strict=True))

    def recorded_features(*_: NDArray[np.uint8]) -> tuple[torch.Tensor, torch.Tensor]:
        tissue_features, atlas_features = next(replayed)
        return torch.from_numpy(tissue_features)[None], torch.from_numpy(atlas_features)[None]

    residual = tile_residual(
        case.section.tissue,
        sample_image(case.atlas, case.map_before),
        sample_labels(case.atlas_labels, case.map_before),
        case.tissue_mask,
        pair_features=recorded_features,
        isocortex_ids=groups.isocortex,
    )

    assert next(replayed, None) is None
    assert np.abs(case.tile_residual).max() > 1.0
    np.testing.assert_array_equal(residual, case.tile_residual)


def test_laminar_residual_is_identical_from_the_recorded_map(
    case: Case, groups: StructureGroups
) -> None:
    residual = laminar_residual(
        case.section.tissue,
        sample_image(case.atlas, case.map_after_tiles),
        sample_labels(case.atlas_labels, case.map_after_tiles),
        case.tissue_mask,
        isocortex_ids=groups.isocortex,
        layer_1_ids=groups.layer_1,
        layer_6_ids=groups.layer_6,
    )

    assert np.abs(case.laminar_residual).max() > 1.0
    np.testing.assert_array_equal(residual, case.laminar_residual)


def test_recorded_residuals_shift_the_recorded_maps_into_each_other(case: Case) -> None:
    after_tiles = shift_map(case.map_before, case.tile_residual)
    after_both = shift_map(case.map_after_tiles, case.laminar_residual)

    np.testing.assert_array_equal(after_tiles, case.map_after_tiles)
    np.testing.assert_array_equal(after_both, case.map_after)


def test_recorded_labels_are_identical_through_the_recorded_map(
    case: Case, groups: StructureGroups
) -> None:
    looked_up = sample_labels(case.atlas_labels, case.map_after)

    labels = smooth_labels(looked_up, SETTINGS.label_vote_sigma)

    assert case.labels.any()
    np.testing.assert_array_equal(labels, case.labels_before_clearing)
    np.testing.assert_array_equal(clear_gaps(labels, case.gaps, groups.ventricles), case.labels)


def test_recorded_map_is_reproduced_with_the_model(
    case: Case, refined_with_the_model: NDArray[np.float32]
) -> None:
    apart = np.linalg.norm(refined_with_the_model - case.map_after, axis=-1)[case.tissue_mask]
    moved = np.linalg.norm(case.map_after - case.map_before, axis=-1)[case.tissue_mask]

    assert np.percentile(moved, 99) > 3 * MAX_P99_PX_FROM_THE_RECORDED_MAP
    assert apart.mean() <= MAX_MEAN_PX_FROM_THE_RECORDED_MAP
    assert np.percentile(apart, 99) <= MAX_P99_PX_FROM_THE_RECORDED_MAP


def test_recorded_labels_are_reproduced_from_the_recorded_map_with_the_model(
    case: Case, refined_with_the_model: NDArray[np.float32]
) -> None:
    recorded = case.labels_before_clearing

    labels = smooth_labels(
        sample_labels(case.atlas_labels, refined_with_the_model), SETTINGS.label_vote_sigma
    )

    differing = labels != recorded
    labelled = (labels > 0) | (recorded > 0)
    assert differing.sum() <= MAX_DIFFERING_SHARE_FROM_THE_RECORDED_MAP * labelled.sum()
    inside = differing & case.tissue_mask
    if inside.any():
        assert _distance_to_a_boundary(recorded)[inside].max() <= MAX_PX_FROM_A_BOUNDARY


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


def test_whole_alignment_hands_back_the_refined_map_its_labels_came_through(
    case: Case, alignment: SectionAlignment, groups: StructureGroups
) -> None:
    positions, tissue = alignment.positions, alignment.masks.tissue
    assert alignment.report.refined is True
    assert positions.dtype == np.float32
    assert positions.shape == case.map_after.shape

    apart = np.linalg.norm(positions - case.map_after, axis=-1)[tissue]
    assert apart.mean() <= MAX_MEAN_PX_FROM_THE_RECORDED_MAP_OF_AN_ALIGNMENT[case.stem]

    looked_up = sample_labels(alignment.registration.atlas_labels, positions)
    labels = smooth_labels(looked_up, SETTINGS.label_vote_sigma)
    np.testing.assert_array_equal(
        alignment.labels, clear_gaps(labels, alignment.masks.gaps, groups.ventricles)
    )
    assert alignment.report.final_folding == map_folding_share(positions, tissue)
    assert alignment.report.final_folding < SETTINGS.folding_check
