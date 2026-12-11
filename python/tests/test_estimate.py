"""The slice position estimator and the estimate step."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from belljar.config import BelljarConfig, EstimationConfig
from belljar.estimation.model_manager import ensure_model
from belljar.estimation.predictor import (
    LegacySliceEstimator,
    first_version_input,
    predict_slice_position,
)
from belljar.pipeline.estimate import EstimateStep
from belljar.pipeline.params import EstimateParams
from belljar.pipeline.progress import NoProgress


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


def test_estimator_of_the_desktop_app_is_taken_when_there_is_no_other(tmp_path):
    installed = tmp_path / "predictor.pt"
    installed.write_bytes(b"weights")

    alone = ensure_model(models_dir=tmp_path)
    (tmp_path / "best_model.pt").write_bytes(b"weights")

    assert alone == installed
    assert ensure_model(models_dir=tmp_path) == tmp_path / "best_model.pt"


class TestEstimateStep:
    def test_run_produces_estimates(self, section_images, fake_model, tmp_path):
        config = BelljarConfig()
        step = EstimateStep(config)
        output_dir = tmp_path / "estimates_out"

        result = step.run(
            NoProgress(),
            EstimateParams(
                input_dir=section_images, output_dir=output_dir, model_path=fake_model
            ),
        )

        assert result.success
        assert result.output_path is not None
        assert Path(result.output_path).exists()

        # Check output JSON structure
        with open(result.output_path) as f:
            data = json.load(f)

        assert "alignments" in data
        assert "metadata" in data
        assert data["positions_atlas"] == {
            "name": "allen_ccfv3_2022_10um",
            "planes": 1320,
            "first_plane": 1,
            "last_plane": 1319,
        }
        assert len(data["alignments"]) == 5
        assert data["metadata"]["total_sections"] == 5

        # Check alignment fields
        alignment = data["alignments"][0]
        assert "section_name" in alignment
        assert "ap_position" in alignment
        assert "x_angle" in alignment
        assert "y_angle" in alignment

    def test_output_usable_by_align(self, section_images, fake_model, tmp_path):
        """Estimates output should be parseable as AlignStep input."""
        from belljar.types import SliceAlignment

        config = BelljarConfig()
        step = EstimateStep(config)
        output_dir = tmp_path / "est_out"

        result = step.run(
            NoProgress(),
            EstimateParams(
                input_dir=section_images, output_dir=output_dir, model_path=fake_model
            ),
        )

        with open(result.output_path) as f:
            data = json.load(f)

        # Each alignment should be constructable as SliceAlignment
        for alignment_data in data["alignments"]:
            # Remove anchoring_vectors since it's not in SliceAlignment
            a = {k: v for k, v in alignment_data.items() if k != "anchoring_vectors"}
            sa = SliceAlignment(**a)
            assert isinstance(sa.ap_position, float)
            assert isinstance(sa.x_angle, float)
