"""Every model file the app keeps in its models directory.

The pretrained weights of the registration, and the weights trained for
Belljar: the position estimator and the two cell detectors. Each is registered
with its name, the file it is stored as, the URL it is downloaded from, its
SHA-256, its size and its licence; `belljar.io.verified_files` checks and
fetches them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from belljar.io.verified_files import RegisteredFile, ensure_file

if TYPE_CHECKING:
    from pathlib import Path

__all__ = [
    "ANKOU",
    "CHAOSDRUID",
    "DINOV2_VIT_S14",
    "MODELS_URL",
    "PIPELINE_WEIGHTS",
    "PREDICTOR",
    "REGISTRATION_WEIGHTS",
    "SAM_VIT_B",
    "WeightFile",
    "model_file",
    "model_files",
]

MODELS_URL = "https://storage.googleapis.com/belljar_updates/models"
"""Where the weights trained for Belljar are downloaded from."""


@dataclass(frozen=True)
class WeightFile(RegisteredFile):
    """One file of model weights."""

    noun: ClassVar[str] = "weights"
    kind: ClassVar[str] = "weights"
    fetch_command: ClassVar[str] = "belljar models fetch"


SAM_VIT_B = WeightFile(
    name="sam_vit_b",
    title="Segment Anything ViT-B",
    file_name="sam_vit_b.pth",
    url="https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
    sha256="ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912",
    size=375042383,
    licence="Apache-2.0",
)

DINOV2_VIT_S14 = WeightFile(
    name="dinov2_vit_s14",
    title="DINOv2 ViT-S/14",
    file_name="dinov2_vit_s14.safetensors",
    url=(
        "https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/"
        "4610ca143709d58a633b6397a74412c2c3842454/model.safetensors"
    ),
    sha256="04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081",
    size=88240510,
    licence="Apache-2.0",
)

REGISTRATION_WEIGHTS = (SAM_VIT_B, DINOV2_VIT_S14)
"""The pretrained weights the registration loads."""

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
"""The weights trained for Belljar: the position estimator and the two cell detectors."""


def model_files() -> tuple[WeightFile, ...]:
    """Return the files of the models directory: the registration's weights, then the pipeline's."""
    return (*REGISTRATION_WEIGHTS, *PIPELINE_WEIGHTS)


def model_file(file_name: str, models_dir: Path, given: Path | None = None) -> Path:
    """Return the model file a step loads: the one given, else the named one of the models folder.

    A registered file is checked against its registration and never fetched
    here. A given file, and one of a name that is not registered, are taken
    as they are.

    Raises:
        FileNotFoundError: If the given file, or an unregistered one, is not there.
        FileUnavailableError: If a registered file is not there.
        FileMismatchError: If a registered file is not the registered one.
    """
    registered = {file.file_name: file for file in model_files()}.get(file_name)
    if given is None and registered is not None:
        return ensure_file(registered, models_dir, fetch=False)
    path = models_dir / file_name if given is None else given
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    return path
