"""What the tests that compare with the recorded fixtures share: the models and the files.

Every function here skips the calling test when what it needs is missing, and
none of them downloads anything.
"""

from __future__ import annotations

import atexit
import functools
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import pytest

from belljar.config import AtlasCutConfig, BelljarConfig
from belljar.io.model_files import (
    DINOV2_VIT_S14,
    REGISTRATION_WEIGHTS,
    SAM_VIT_B,
)
from belljar.io.verified_files import FileUnavailableError, ensure_file
from belljar.registration.features import load_dinov2_extractor
from belljar.registration.sam import load_sam_predictor
from tests import registration_fixtures as fixtures

if TYPE_CHECKING:
    from belljar.config import DenseRegistrationConfig
    from belljar.io.model_files import WeightFile
    from belljar.registration.features import FeatureExtractor
    from belljar.registration.section_mask import PointPromptPredictor

EXACT_STEMS = ("281", "R219_s010", "R309_s004")
# The recorded labels come from registrations to the cut atlas that were compared after their
# polish, so every test that holds an alignment to them has to polish both.
RECORDED_CUT_SETTINGS = AtlasCutConfig(polish_both_candidates=True)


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


def weights_file(weight: WeightFile) -> Path:
    """A weight file of the registration, verified, from where it is on this machine.

    The file is looked for in the models directory under the Belljar home
    directory, and the feature model's also in the local Hugging Face cache.
    Each file is hashed once per test run, the first time it is asked for:
    the 375 MB of the segmentation model's take a second or two.
    """
    try:
        return ensure_file(weight, _models_dir(), fetch=False)
    except FileUnavailableError:
        pytest.skip(f"{weight.title} weights not found: {_home_models_dir() / weight.file_name}")


def sam_predictor() -> PointPromptPredictor:
    """The segmentation model."""
    pytest.importorskip("torch", exc_type=ImportError)
    pytest.importorskip("segment_anything", exc_type=ImportError)
    return load_sam_predictor(weights_file(SAM_VIT_B))


def feature_extractor(settings: DenseRegistrationConfig) -> FeatureExtractor:
    """The feature model."""
    pytest.importorskip("timm", exc_type=ImportError)
    return load_dinov2_extractor(
        weights_file(DINOV2_VIT_S14), long_side=settings.feature_long_side
    )


def _home_models_dir() -> Path:
    return BelljarConfig().models_dir


@functools.cache
def _models_dir() -> Path:
    """A models directory of this test run, linking to the weight files found on this machine.

    The files are verified through the links, so the manifest of the checks is
    written here and the directory the files are in is left as it is.
    """
    models_dir = Path(tempfile.mkdtemp(prefix="belljar-weights-"))
    atexit.register(shutil.rmtree, models_dir, ignore_errors=True)
    for weight in REGISTRATION_WEIGHTS:
        found = _home_models_dir() / weight.file_name
        if not found.is_file() and weight is DINOV2_VIT_S14:
            found = _in_hub_cache(weight)
        if found is not None and found.is_file():
            (models_dir / weight.file_name).symlink_to(found)
    return models_dir


def _in_hub_cache(weight: WeightFile) -> Path | None:
    """The file of the revision the weight's URL names, when the Hugging Face cache holds it."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    _, owner, repository, _, revision, file_name = urlsplit(weight.url).path.split("/")
    cached = try_to_load_from_cache(f"{owner}/{repository}", file_name, revision=revision)
    return Path(cached) if isinstance(cached, str) else None
