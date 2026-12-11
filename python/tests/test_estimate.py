"""The slice position estimator and the estimate step."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from belljar.config import BelljarConfig, EstimationConfig
from belljar.estimation.predictor import (
    LegacySliceEstimator,
    first_version_input,
    predict_slice_position,
)
from belljar.io.model_files import PREDICTOR, model_file
from belljar.io.project import Project
from belljar.pipeline.estimate import EstimateStep
from belljar.pipeline.params import EstimateParams
from belljar.pipeline.progress import NoProgress
from belljar.pipeline.project_run import run_in_project
from belljar.types import SliceAlignment


class _FixedFirstVersion(LegacySliceEstimator):
    """An estimator of the first version that answers one thing, without its layers."""

    def __init__(self) -> None:
        torch.nn.Module.__init__(self)
        self.seen: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen.append(x)
        return torch.tensor([[0.5, 0.25, 0.75]])


def _synthetic_section() -> np.ndarray:
    y, x = np.mgrid[0:300, 0:400]
    image = ((x * 7 + y * 13) % 256).astype(np.uint8)
    image[(x - 200) ** 2 + (y - 150) ** 2 < 90**2] = 200
    return image


class TestFirstVersionEstimator:
    """The installed estimator is fed and read as the desktop app does it.

    The numbers are what lines 566 to 598 of ``py/map.py`` (the Sobel
    function and the transforms of ``predict_sample_slices``), run as they
    stand on the same synthetic image, give; that module cannot be imported
    here, since it opens its viewer.
    """

    def test_input_is_the_one_the_desktop_app_computes(self) -> None:
        tensor = first_version_input(_synthetic_section())

        assert tuple(tensor.shape) == (1, 1, 256, 256)
        assert float(tensor.sum()) == pytest.approx(209281.71875, rel=1e-5)
        picked = [float(tensor[0, 0, r, c]) for r, c in ((0, 0), (10, 200), (128, 60))]
        assert picked == pytest.approx([-0.276479, 1.274649, 3.382591], abs=1e-5)

    def test_outputs_become_plane_and_angles_and_no_setting_changes_the_input(self) -> None:
        model = _FixedFirstVersion()
        config = EstimationConfig(preprocessing="none", normalization_mean=0.5)

        told = predict_slice_position(_synthetic_section(), model, config, torch.device("cpu"))

        assert (told["z_position"], told["x_angle"], told["y_angle"]) == (662.0, -5.0, 5.0)
        assert torch.equal(model.seen[0], first_version_input(_synthetic_section()))


@pytest.fixture
def fake_model(tmp_path):
    """Create a minimal model checkpoint for testing."""
    from belljar.estimation.predictor import SliceEstimator

    model = SliceEstimator(num_outputs=9, dropout_rate=0.2, orthogonalize=True, pretrained=False)
    model_path = tmp_path / "test_model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": 1,
            "val_loss": 0.5,
            "val_metrics": {"oz_mae": 0.1, "u_mae": 0.2, "v_mae": 0.15},
            "config": EstimationConfig().model_dump(),
            "training_config": {},
        },
        str(model_path),
    )
    return model_path


CONSTANT_OUTPUT = [0.5, 0.5, 0.05, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
@pytest.fixture
def section_images(tmp_path):
    """Create a few fake section images."""
    import cv2

    img_dir = tmp_path / "sections"
    img_dir.mkdir()
    rng = np.random.default_rng(42)
    for i in range(5):
        img = rng.integers(0, 256, (256, 256), dtype=np.uint8)
        cv2.imwrite(str(img_dir / f"section_{i:03d}.png"), img)
    return img_dir


def test_estimator_is_the_installed_one_whatever_else_is_in_the_folder(tmp_path):
    installed = tmp_path / PREDICTOR.file_name
    installed.write_bytes(b"weights")
    (tmp_path / "best_model.pt").write_bytes(b"weights")

    assert model_file(PREDICTOR.file_name, tmp_path) == installed


class TestEstimateStep:
    def test_run_writes_a_table_and_a_file_of_each_section_that_align_reads(
        self, section_images, fake_model, tmp_path
    ):
        images = sorted(section_images.iterdir())
        Project.create(tmp_path / "brain", images)

        result = run_in_project(
            "estimate",
            BelljarConfig(home_dir=tmp_path / "home"),
            EstimateParams(project=tmp_path / "brain", model_path=fake_model),
            NoProgress(),
            EstimateStep,
        )

        assert result.success
        assert result.output_path == str(tmp_path / "brain" / "estimates" / "estimates.json")
        data = json.loads(Path(result.output_path).read_text())
        assert data["positions_atlas"] == {
            "name": "allen_ccfv3_2022_10um",
            "planes": 1320,
            "first_plane": 1,
            "last_plane": 1319,
        }
        assert [alignment["section_name"] for alignment in data["alignments"]] == [
            image.stem for image in images
        ]
        assert data["metadata"]["total_sections"] == 5
        for alignment in data["alignments"]:
            own = json.loads(
                (tmp_path / "brain" / "estimates" / f"{alignment['section_name']}.json").read_text()
            )
            assert own == {"alignment": alignment, "positions_atlas": data["positions_atlas"]}
            stated = SliceAlignment(**own["alignment"])
            assert isinstance(stated.ap_position, float)
            assert isinstance(stated.x_angle, float)
