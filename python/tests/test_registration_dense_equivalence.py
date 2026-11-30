"""Dense registration with the real model must reproduce the labels recorded in the fixtures.

The fixtures hold, for three sections, the labels recorded with one thread,
with and without the polish, and the section mask they were recorded with.
These tests need the fixture folder, the model library and the model weights
in the local Hugging Face cache, and are skipped without any of them; they
never download.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest

from belljar.config import DenseRegistrationConfig
from belljar.registration.dense import (
    Prepared,
    load_feature_extractor,
    prepare,
    prepare_section,
    register_dense,
)
from belljar.registration.features import DINOV2_MODEL
from tests import registration_fixtures as fixtures

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from belljar.registration.features import FeatureExtractor

pytestmark = pytest.mark.slow

EXACT_STEMS = ("281", "R219_s010", "R309_s004")
WEIGHTS_REPOSITORY = f"timm/{DINOV2_MODEL}"
WEIGHTS_FILE = "model.safetensors"

# Builds of torch round the model's features differently in their last bits, and the field's
# optimiser turns that into region boundaries a few pixels apart; the polish then starts from
# another field and adds to it. Keyed by whether the polish runs.
MAX_DIFFERING_SHARE_OF_LABELLED = {False: 0.03, True: 0.05}
# Outside the section mask nothing holds the transform, so only pixels inside it are bounded.
MAX_PX_FROM_A_BOUNDARY = 10.0

POLISH = pytest.mark.parametrize("polish", [False, True], ids=["without_polish", "with_polish"])


@dataclass(frozen=True, eq=False)
class Case:
    """One section of the fixtures with what was recorded for it."""

    stem: str
    section: fixtures.FixtureSection
    mask: NDArray[np.bool_]
    labels: dict[bool, NDArray[np.uint32]]


@pytest.fixture(scope="module")
def manifest() -> fixtures.RegistrationManifest:
    try:
        return fixtures.load_manifest()
    except FileNotFoundError as missing:
        pytest.skip(str(missing))


@pytest.fixture(scope="module")
def extractor() -> FeatureExtractor:
    pytest.importorskip("timm", exc_type=ImportError)
    hub = pytest.importorskip("huggingface_hub", exc_type=ImportError)
    if not isinstance(hub.try_to_load_from_cache(WEIGHTS_REPOSITORY, WEIGHTS_FILE), str):
        pytest.skip(f"{WEIGHTS_REPOSITORY} is not in the Hugging Face cache")
    with pytest.MonkeyPatch.context() as patch:
        # Offline, the hub library serves the cached file and cannot fetch a newer revision.
        patch.setattr(hub.constants, "HF_HUB_OFFLINE", True)
        return load_feature_extractor(DenseRegistrationConfig(exact=True))


@pytest.fixture(scope="module", params=EXACT_STEMS)
def case(request: pytest.FixtureRequest, manifest: fixtures.RegistrationManifest) -> Case:
    stem = request.param
    with np.load(_recorded_file(stem, "stages")) as stages:
        mask = stages["outline"]
        labels = {True: stages["first_pass"], False: stages["first_pass_no_polish"]}
    section = fixtures.load_section(manifest.exact[stem].section, manifest)
    return Case(stem=stem, section=section, mask=mask, labels=labels)


@pytest.fixture(scope="module")
def with_the_model(case: Case, extractor: FeatureExtractor) -> Prepared:
    settings = DenseRegistrationConfig(exact=True)
    section = prepare_section(case.section.tissue, case.mask, extractor, settings)
    return prepare(section, case.section.atlas, case.section.labels, extractor, settings)


def _recorded_file(stem: str, kind: str) -> Path:
    path = fixtures.registration_fixtures_dir() / "exact" / f"{stem}_{kind}.npz"
    if not path.is_file():
        pytest.skip(f"registration fixture file not found: {path}")
    return path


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


@POLISH
def test_recorded_labels_are_reproduced_with_the_model(
    case: Case, with_the_model: Prepared, polish: bool
) -> None:
    recorded = case.labels[polish]
    assert recorded.any()

    result = register_dense(with_the_model, DenseRegistrationConfig(exact=True, polish=polish))

    assert not result.used_affine_fallback
    differing = result.labels != recorded
    labelled = (result.labels > 0) | (recorded > 0)
    assert differing.sum() <= MAX_DIFFERING_SHARE_OF_LABELLED[polish] * labelled.sum()
    inside = differing & case.mask
    if inside.any():
        assert _distance_to_a_boundary(recorded)[inside].max() <= MAX_PX_FROM_A_BOUNDARY
