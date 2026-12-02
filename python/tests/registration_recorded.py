"""What the tests that compare with recorded runs share: the models and the recorded files.

Every function here skips the calling test when what it needs is missing, and
none of them downloads anything.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from belljar.registration.dense import load_feature_extractor
from belljar.registration.features import DINOV2_MODEL
from belljar.registration.sam import load_sam_predictor
from tests import registration_fixtures as fixtures

if TYPE_CHECKING:
    from belljar.config import DenseRegistrationConfig
    from belljar.registration.features import FeatureExtractor
    from belljar.registration.section_mask import PointPromptPredictor

EXACT_STEMS = ("281", "R219_s010", "R309_s004")
SAM_WEIGHTS = Path.home() / ".belljar" / "models" / "sam_vit_b.pth"
WEIGHTS_REPOSITORY = f"timm/{DINOV2_MODEL}"
WEIGHTS_FILE = "model.safetensors"


def manifest() -> fixtures.RegistrationManifest:
    """The fixture manifest."""
    try:
        return fixtures.load_manifest()
    except FileNotFoundError as missing:
        pytest.skip(str(missing))


def recorded_file(stem: str, kind: str) -> Path:
    """The file ``exact/<stem>_<kind>`` recorded beside a section's exact labels."""
    path = fixtures.registration_fixtures_dir() / "exact" / f"{stem}_{kind}"
    if not path.is_file():
        pytest.skip(f"registration fixture file not found: {path}")
    return path


def sam_predictor() -> PointPromptPredictor:
    """The segmentation model, from its weights under the Belljar home directory."""
    pytest.importorskip("torch", exc_type=ImportError)
    pytest.importorskip("segment_anything", exc_type=ImportError)
    try:
        return load_sam_predictor(SAM_WEIGHTS)
    except FileNotFoundError as missing:
        pytest.skip(str(missing))


def feature_extractor(settings: DenseRegistrationConfig) -> FeatureExtractor:
    """The feature model, from its weights in the local Hugging Face cache."""
    pytest.importorskip("timm", exc_type=ImportError)
    hub = pytest.importorskip("huggingface_hub", exc_type=ImportError)
    if not isinstance(hub.try_to_load_from_cache(WEIGHTS_REPOSITORY, WEIGHTS_FILE), str):
        pytest.skip(f"{WEIGHTS_REPOSITORY} is not in the Hugging Face cache")
    with pytest.MonkeyPatch.context() as patch:
        # Offline, the hub library serves the cached file and cannot fetch a newer revision.
        patch.setattr(hub.constants, "HF_HUB_OFFLINE", True)
        return load_feature_extractor(settings)
