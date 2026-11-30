"""The first registration pass with the real model must reproduce the labels in the fixtures.

The fixtures hold, for three sections, the labels a single-threaded reference
run gave after the first pass, with and without the polish, and the section
mask that run used. These tests need the fixture folder, the model library and
the model weights in the local Hugging Face cache, and are skipped without any
of them; they never download.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest

from belljar.config import DenseRegistrationConfig
from belljar.registration.dense import Prepared, prepare, register_dense
from belljar.registration.features import DINOV2_MODEL, load_dinov2_extractor
from tests import registration_fixtures as fixtures

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray

    from belljar.registration.features import FeatureExtractor

pytestmark = pytest.mark.slow

EXACT_STEMS = ("281", "R219_s010", "R309_s004")
WEIGHTS_REPOSITORY = f"timm/{DINOV2_MODEL}"
WEIGHTS_FILE = "model.safetensors"

# Torch builds round the model's features differently in their last bits, and the field's
# optimiser turns that into region boundaries a few pixels apart; the polish then starts from
# another field and adds to it. Keyed by whether the polish runs.
MAX_DIFFERING_SHARE_OF_LABELLED = {False: 0.03, True: 0.05}
# Outside the section mask nothing holds the transform, so only pixels inside it are bounded.
MAX_PX_FROM_A_BOUNDARY = 10.0


@dataclass(frozen=True, eq=False)
class Case:
    """One reference section, prepared with the mask of the reference run."""

    mask: NDArray[np.bool_]
    prepared: Prepared
    recorded: dict[bool, NDArray[np.uint32]]


@pytest.fixture(scope="module")
def manifest() -> fixtures.RegistrationManifest:
    try:
        return fixtures.load_manifest()
    except FileNotFoundError as missing:
        pytest.skip(str(missing))


@pytest.fixture(scope="module")
def extractor() -> FeatureExtractor:
    pytest.importorskip("torch", exc_type=ImportError)
    pytest.importorskip("timm", exc_type=ImportError)
    hub = pytest.importorskip("huggingface_hub", exc_type=ImportError)
    if not isinstance(hub.try_to_load_from_cache(WEIGHTS_REPOSITORY, WEIGHTS_FILE), str):
        pytest.skip(f"{WEIGHTS_REPOSITORY} is not in the Hugging Face cache")
    with pytest.MonkeyPatch.context() as patch:
        # Offline, the hub library serves the cached file and cannot fetch a newer revision.
        patch.setattr(hub.constants, "HF_HUB_OFFLINE", True)
        return load_dinov2_extractor()


@pytest.fixture(scope="module", params=EXACT_STEMS)
def case(
    request: pytest.FixtureRequest,
    manifest: fixtures.RegistrationManifest,
    extractor: FeatureExtractor,
) -> Iterator[Case]:
    stem = request.param
    path = fixtures.registration_fixtures_dir() / "exact" / f"{stem}_stages.npz"
    if not path.is_file():
        pytest.skip(f"registration fixture file not found: {path}")
    with np.load(path) as stages:
        mask = stages["outline"]
        recorded = {True: stages["first_pass"], False: stages["first_pass_no_polish"]}
    section = fixtures.load_section(manifest.exact[stem].section, manifest)
    prepared = prepare(
        section.tissue,
        section.atlas,
        section.labels,
        mask,
        extractor,
        DenseRegistrationConfig(exact=True),
    )
    yield Case(mask=mask, prepared=prepared, recorded=recorded)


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


@pytest.mark.parametrize("polish", [False, True], ids=["without_polish", "with_polish"])
def test_recorded_first_pass_labels_are_reproduced(case: Case, polish: bool) -> None:
    recorded = case.recorded[polish]
    assert recorded.any()

    result = register_dense(case.prepared, DenseRegistrationConfig(exact=True, polish=polish))

    assert not result.used_affine_fallback
    differing = result.labels != recorded
    labelled = (result.labels > 0) | (recorded > 0)
    assert differing.sum() <= MAX_DIFFERING_SHARE_OF_LABELLED[polish] * labelled.sum()
    inside = differing & case.mask
    if inside.any():
        assert _distance_to_a_boundary(recorded)[inside].max() <= MAX_PX_FROM_A_BOUNDARY
