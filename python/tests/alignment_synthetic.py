"""The synthetic slide as the align step meets it: its atlas, its settings and its models.

The atlas is a volume whose every plane holds the synthetic atlas slice in its
left half and the mirror of it in its right, so the section of the synthetic
slide lies in the left hemisphere of any plane. The models are the stand-ins
of :mod:`tests.registration_synthetic`, put where the step loads the real
ones from their weight files. `run_step` takes the step over a project of
such slides once, for every test that reads what it wrote.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest
import torch

from belljar.config import (
    AlignConfig,
    BelljarConfig,
    DenseRegistrationConfig,
    RefinementConfig,
)
from belljar.io import model_files
from belljar.io.model_files import WeightFile
from belljar.io.project import Project
from belljar.pipeline import align as align_module
from belljar.pipeline.align import AlignStep
from belljar.pipeline.params import AlignParams
from belljar.pipeline.progress import NoProgress
from belljar.pipeline.project_run import run_in_project
from tests import registration_synthetic as synthetic
from tests.atlas_source import ArrayAtlas
from tests.progress_recording import RecordingProgress

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from belljar.registration.features import FeatureExtractor
    from belljar.types import StepResult

PLANES = 8
# The plane and the hemisphere the synthetic section lies in, in either tilt model.
SLICE: dict[str, Any] = {"ap_position": 4.0, "x_angle": 0.0, "y_angle": 0.0, "hemisphere": "L"}

# The sections of `run_step` in the order a project keeps them: a section without tissue
# first, a brightfield image, and two that have bright tissue.
ALIGNED = ["brightfield", "intact", "torn"]
NAMES = ["blank", *ALIGNED]
THREADS_BEFORE, THREADS_OF_THE_STEP = 3, 2

SAM_FILE, SAM_BODY = "sam_stand_in.pth", b"stand-in for the segmentation weights\n" * 20
DINOV2_FILE, DINOV2_BODY = "dinov2_stand_in.safetensors", b"stand-in for the feature weights\n" * 15


POSITIONS_ATLAS = {
    "name": ArrayAtlas.atlas_name,
    "planes": PLANES,
    "first_plane": 0,
    "last_plane": PLANES - 1,
}
"""The atlas of :func:`atlas`, as the alignments of a run name the one their positions count."""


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
    monkeypatch.setattr(model_files, "SAM_VIT_B", sam)
    monkeypatch.setattr(model_files, "DINOV2_VIT_S14", dinov2)
    monkeypatch.setattr(model_files, "REGISTRATION_WEIGHTS", (sam, dinov2))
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

    def load_dinov2_extractor(weights_path: Path, *, long_side: int) -> FeatureExtractor:
        models.dinov2_paths.append(weights_path)
        return features

    monkeypatch.setattr(align_module, "load_sam_predictor", load_sam_predictor)
    monkeypatch.setattr(align_module, "load_dinov2_extractor", load_dinov2_extractor)
    return models


def rows(names: list[str], **stated: Any) -> list[dict[str, Any]]:
    """The alignment of each named section, as the estimates of a run state it."""
    return [{"section_name": name, **SLICE, **stated} for name in names]


def write_slides(folder: Path, names: list[str]) -> Path:
    """Write the named slides into a folder as ``<name>.png``; return the folder.

    The names are ``intact``, ``torn``, ``brightfield``, the intact slide with
    dark tissue on a bright slide, and ``blank``, a slide without a section.
    """
    intact = synthetic.synthetic_slide(torn=False).tissue
    images = {
        "intact": intact,
        "torn": synthetic.synthetic_slide(torn=True).tissue,
        "brightfield": 255 - intact,
        "blank": np.zeros_like(intact),
    }
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        assert cv2.imwrite(str(folder / f"{name}.png"), images[name])
    return folder


def align(
    root: Path,
    names: list[str],
    settings: BelljarConfig,
    progress: Any = None,
    step: AlignStep | None = None,
    **asked: Any,
) -> StepResult:
    """Align the named slides in the project at ``root/brain``, made of them when not there.

    The positions are those of `rows` unless ``asked`` gives others, stated
    in the planes of `atlas`.
    """
    folder = root / "brain"
    if not (folder / "project.json").exists():
        slides = write_slides(root / "sections", names)
        Project.create(folder, [slides / f"{name}.png" for name in names])
    step = step or AlignStep(settings, atlas_provider=atlas())
    return run_in_project(
        "align",
        settings,
        AlignParams.model_validate(
            {
                "project": folder,
                "alignments": rows(names),
                "positions_atlas": POSITIONS_ATLAS,
                **asked,
            }
        ),
        progress or NoProgress(),
        lambda config: step,
    )


def summaries(root: Path) -> dict[str, dict[str, Any]]:
    """What the project at ``root/brain`` keeps of each section the align step did."""
    return {
        section.stem: section.steps["align"].summary
        for section in Project.open(root / "brain").state.sections
        if "align" in section.steps and section.steps["align"].status == "done"
    }


@dataclass
class Run:
    """One run of the step over the synthetic slides.

    Attributes:
        result: What the step returned.
        root: The directory the project of the run is under, as ``brain``.
        home: The home directory of the run, with the stand-in weights.
        output_dir: The directory the step wrote into.
        models: What the step loaded in place of the models.
        progress: What the step reported.
        threads_after: The number of threads of torch once the step was done.
    """

    result: StepResult
    root: Path
    home: Path
    output_dir: Path
    models: StandInModels
    progress: RecordingProgress
    threads_after: int


def run_step(root: Path) -> Run:
    """Run the step over the sections of ``NAMES`` with the stand-in models, under ``root``.

    The sections of ``ALIGNED`` come out aligned. torch has
    ``THREADS_BEFORE`` threads when the step starts and the settings give
    the step ``THREADS_OF_THE_STEP``; the number the session had is restored
    afterwards.
    """
    home = root / "home"
    place_weights(home)
    progress = RecordingProgress()
    settings = config(
        home, align=AlignConfig(fetch_weights=False, torch_threads=THREADS_OF_THE_STEP)
    )
    threads_of_the_session = torch.get_num_threads()
    with pytest.MonkeyPatch.context() as patch:
        register_stand_in_weights(patch)
        models = stand_in_loaders(patch)
        torch.set_num_threads(THREADS_BEFORE)
        try:
            result = align(root, NAMES, settings, progress)
            threads_after = torch.get_num_threads()
        finally:
            torch.set_num_threads(threads_of_the_session)
    return Run(
        result, root, home, root / "brain" / "annotations", models, progress, threads_after
    )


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
