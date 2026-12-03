"""The synthetic slide as the align step meets it: its atlas, its settings and its models.

The atlas is a volume whose every plane holds the synthetic atlas slice in its
left half and the mirror of it in its right, so the section of the synthetic
slide lies in the left hemisphere of any plane. The models are the stand-ins
of :mod:`tests.registration_synthetic`, put where the step loads the real
ones from their weight files.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from belljar.config import (
    AlignConfig,
    BelljarConfig,
    DenseRegistrationConfig,
    RefinementConfig,
    RegistrationConfig,
)
from belljar.pipeline import align as align_module
from belljar.registration import weights as registration_weights
from belljar.registration.weights import WeightFile
from tests import registration_synthetic as synthetic
from tests.atlas_source import ArrayAtlas

if TYPE_CHECKING:
    from pathlib import Path

    import pytest
    from numpy.typing import NDArray

    from belljar.registration.features import FeatureExtractor

PLANES = 8
# The plane and the hemisphere the synthetic section lies in, in either tilt model.
SLICE: dict[str, Any] = {"ap_position": 4.0, "x_angle": 0.0, "y_angle": 0.0, "hemisphere": "L"}

SAM_FILE, SAM_BODY = "sam_stand_in.pth", b"stand-in for the segmentation weights\n" * 20
DINOV2_FILE, DINOV2_BODY = "dinov2_stand_in.safetensors", b"stand-in for the feature weights\n" * 15


def atlas() -> ArrayAtlas:
    """The atlas the synthetic slide was cut from."""
    reference, labels = synthetic.atlas_slice()
    whole_reference = np.concatenate([reference, reference[:, ::-1]], axis=1)
    whole_labels = np.concatenate([labels, labels[:, ::-1]], axis=1)
    return ArrayAtlas(
        np.repeat(whole_reference[np.newaxis], PLANES, axis=0),
        np.repeat(whole_labels[np.newaxis], PLANES, axis=0),
        synthetic.STRUCTURES,
    )


def config(home: Path, **changes: Any) -> BelljarConfig:
    """Settings under which every fit settles on a synthetic section within a few seconds.

    The home directory is the one given, and no weight file is ever fetched.
    """
    settings: dict[str, Any] = {
        "home_dir": home,
        "dense_registration": DenseRegistrationConfig(
            feature_components=6, exact=True, field_iterations=40, polish_iterations=5
        ),
        "refinement": RefinementConfig(
            tile_iterations=30, tile_long_side=160, tile_feature_components=6, laminar_iterations=5
        ),
        "registration": RegistrationConfig(
            processing_resolution=128,
            rigid_iterations=5,
            affine_iterations=5,
            bspline_iterations=5,
            bspline_grid_size=3,
        ),
        "align": AlignConfig(fetch_weights=False),
        **changes,
    }
    return BelljarConfig(**settings)


@dataclass
class StandInModels:
    """What the step loaded in place of the models.

    Attributes:
        sam_paths: The weight file of every load of the segmentation model.
        dinov2_paths: The weight file of every load of the feature model.
        torch_threads: The number of threads torch computed on at every call
            of the feature model.
    """

    sam_paths: list[Path] = field(default_factory=list)
    dinov2_paths: list[Path] = field(default_factory=list)
    torch_threads: list[int] = field(default_factory=list)


def stand_in_weights() -> tuple[WeightFile, WeightFile]:
    """Two small weight files, the segmentation model's first.

    They are registered under an address on this machine that nothing
    listens at, so a step that tries to fetch one finds it unavailable
    without a request leaving the machine.
    """
    return _weight(SAM_BODY, SAM_FILE), _weight(DINOV2_BODY, DINOV2_FILE)


def register_stand_in_weights(monkeypatch: pytest.MonkeyPatch) -> tuple[WeightFile, WeightFile]:
    """Put the two small weight files in the place of the registration's own."""
    sam, dinov2 = stand_in_weights()
    monkeypatch.setattr(registration_weights, "SAM_VIT_B", sam)
    monkeypatch.setattr(registration_weights, "DINOV2_VIT_S14", dinov2)
    monkeypatch.setattr(registration_weights, "REGISTRATION_WEIGHTS", (sam, dinov2))
    return sam, dinov2


def place_weights(home: Path) -> None:
    """Put the two small weight files into the models directory of a home directory."""
    models_dir = home / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / SAM_FILE).write_bytes(SAM_BODY)
    (models_dir / DINOV2_FILE).write_bytes(DINOV2_BODY)


def stand_in_loaders(monkeypatch: pytest.MonkeyPatch) -> StandInModels:
    """Make the step load the stand-in models, whatever weight files it loads them from."""
    models = StandInModels()
    section = synthetic.synthetic_slide(torn=False).section

    def load_sam_predictor(weights_path: Path) -> synthetic.ScriptedPredictor:
        models.sam_paths.append(weights_path)
        return synthetic.ScriptedPredictor([section])

    def features(image: NDArray[np.uint8], *, long_side: int | None = None) -> torch.Tensor:
        models.torch_threads.append(torch.get_num_threads())
        return synthetic.derivative_features(image, long_side=long_side)

    def load_feature_extractor(weights_path: Path, settings: object) -> FeatureExtractor:
        models.dinov2_paths.append(weights_path)
        return features

    monkeypatch.setattr(align_module, "load_sam_predictor", load_sam_predictor)
    monkeypatch.setattr(align_module, "load_feature_extractor", load_feature_extractor)
    return models


def _weight(body: bytes, file_name: str) -> WeightFile:
    return WeightFile(
        name=file_name.partition(".")[0],
        title=f"Test weights {file_name}",
        file_name=file_name,
        url=f"http://127.0.0.1:1/{file_name}",
        sha256=hashlib.sha256(body).hexdigest(),
        size=len(body),
        licence="Apache-2.0",
    )
