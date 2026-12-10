"""Every model file the app keeps in its models directory.

Beside the pretrained weights of the registration, which
:mod:`belljar.registration.weights` registers, the pipeline runs on weights
trained for Belljar: the position estimator and the two cell detectors. They
are registered here in the same way, and are published in the bucket the app
downloads its own files from.
"""

from __future__ import annotations

from belljar.registration import weights
from belljar.registration.weights import WeightFile

__all__ = [
    "ANKOU",
    "CHAOSDRUID",
    "MODELS_URL",
    "PIPELINE_WEIGHTS",
    "PREDICTOR",
    "model_files",
]

MODELS_URL = "https://storage.googleapis.com/belljar_updates/models"

PREDICTOR = WeightFile(
    name="predictor",
    title="Position estimator",
    file_name="predictor.pt",
    url=f"{MODELS_URL}/predictor.pt",
    sha256="c11cc50a49b5cdb2e94501321a49b2012a339c1548ffd101e2568a2b4fc70980",
    size=170879492,
    licence="MIT",
)

CHAOSDRUID = WeightFile(
    name="chaosdruid",
    title="Cell body detector",
    file_name="chaosdruid.pt",
    url=f"{MODELS_URL}/chaosdruid.pt",
    sha256="479b8910d6005c8da806db45d4dc8ee63a9c327366631d611c9885cba63a39be",
    size=87655273,
    licence="MIT",
)

ANKOU = WeightFile(
    name="ankou",
    title="Nucleus detector",
    file_name="ankou.pt",
    url=f"{MODELS_URL}/ankou.pt",
    sha256="c5115b062378b855f829381dffde4e5ecc537fa948ecb29b9bb75e3035457bc2",
    size=136759145,
    licence="MIT",
)

PIPELINE_WEIGHTS = (PREDICTOR, CHAOSDRUID, ANKOU)


def model_files() -> tuple[WeightFile, ...]:
    """The files of the models directory: the registration's weights, then the pipeline's."""
    return (*weights.REGISTRATION_WEIGHTS, *PIPELINE_WEIGHTS)
