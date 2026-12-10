"""Tests for slice position estimator modules."""

import numpy as np
import pytest
import torch

from belljar.config import EstimationConfig
from belljar.estimation.postprocess import (
    denormalize_predictions,
    integrate_angles,
    regularize_spacing,
)
from belljar.estimation.predictor import (
    LegacySliceEstimator,
    SliceEstimator,
    _preprocess_image,
    anchoring_to_legacy,
    first_version_input,
    legacy_to_anchoring,
    predict_slice_position,
)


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


class TestSliceEstimator:
    """Tests for the SliceEstimator model."""

    def test_output_shape(self) -> None:
        model = SliceEstimator(num_outputs=9)
        x = torch.randn(2, 1, 256, 256)
        out = model(x)
        assert out.shape == (2, 9)

    def test_legacy_output_shape(self) -> None:
        model = SliceEstimator(num_outputs=3)
        x = torch.randn(1, 1, 256, 256)
        out = model(x)
        assert out.shape == (1, 3)

    def test_feature_extraction(self) -> None:
        model = SliceEstimator(num_outputs=9)
        x = torch.randn(1, 1, 256, 256)
        features = model.extract_features(x)
        assert features.shape == (1, 2048)

    def test_dropout_produces_variation(self) -> None:
        """MC Dropout should produce different outputs in train mode."""
        model = SliceEstimator(num_outputs=9, dropout_rate=0.5)
        x = torch.randn(1, 1, 256, 256)
        model.train()
        with torch.no_grad():
            outputs = [model(x).numpy().copy() for _ in range(5)]
        # With 50% dropout, outputs should vary
        stacked = np.array(outputs)
        assert stacked.std(axis=0).sum() > 0

    def test_eval_mode_is_deterministic(self) -> None:
        model = SliceEstimator(num_outputs=9)
        x = torch.randn(1, 1, 256, 256)
        model.eval()
        with torch.no_grad():
            o1 = model(x).numpy()
            o2 = model(x).numpy()
        np.testing.assert_array_equal(o1, o2)


class TestPredictWithUncertainty:
    """MC dropout must perturb only dropout layers, never BatchNorm state."""

    def _bn_buffers(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        return {
            name: buf.detach().clone()
            for name, buf in model.named_buffers()
            if name.endswith(("running_mean", "running_var", "num_batches_tracked"))
        }

    def test_batchnorm_buffers_untouched_and_dropout_active(self) -> None:
        from belljar.estimation.predictor import predict_with_uncertainty

        torch.manual_seed(0)
        model = SliceEstimator(num_outputs=9, dropout_rate=0.5)
        config = EstimationConfig(mc_dropout_samples=4)
        image = np.random.default_rng(0).integers(0, 256, (256, 256), dtype=np.uint8)

        before = self._bn_buffers(model)
        assert before, "model is expected to contain BatchNorm layers"

        result = predict_with_uncertainty(
            image, model, config, device=torch.device("cpu")
        )

        after = self._bn_buffers(model)
        for name, buf in before.items():
            assert torch.equal(buf, after[name]), f"{name} changed during MC dropout"

        samples = np.asarray(result["mc_samples"])
        assert samples.shape == (4, 9)
        assert not np.allclose(samples, samples[0]), "dropout was not active"

        assert not model.training
        assert all(not m.training for m in model.modules())


class TestPreprocessImage:
    def test_output_shape(self) -> None:
        config = EstimationConfig()
        img = np.random.randint(0, 255, (512, 512), dtype=np.uint8)
        tensor = _preprocess_image(img, config)
        assert tensor.shape == (1, 1, 256, 256)

    def test_handles_bgr_input(self) -> None:
        config = EstimationConfig()
        img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        tensor = _preprocess_image(img, config)
        assert tensor.shape == (1, 1, 256, 256)

    def test_handles_uint16_input(self) -> None:
        config = EstimationConfig()
        img = np.random.randint(0, 65535, (512, 512), dtype=np.uint16)
        tensor = _preprocess_image(img, config)
        assert tensor.shape == (1, 1, 256, 256)


class TestAnchoringConversion:
    def test_roundtrip(self) -> None:
        """Converting to anchoring and back should approximately recover the originals."""
        z_pos, x_angle, y_angle = 500.0, 3.0, -2.0
        anchoring = legacy_to_anchoring(z_pos, x_angle, y_angle)
        assert len(anchoring) == 9
        z_rec, x_rec, y_rec = anchoring_to_legacy(anchoring)
        assert abs(z_rec - z_pos) < 1.0

    def test_zero_angles(self) -> None:
        anchoring = legacy_to_anchoring(662.0, 0.0, 0.0)
        z_rec, x_rec, y_rec = anchoring_to_legacy(anchoring)
        assert abs(z_rec - 662.0) < 1.0
        assert abs(x_rec) < 0.1
        assert abs(y_rec) < 0.1


class TestAngleIntegration:
    def test_smooths_outliers(self) -> None:
        preds = [
            {"z_position": 100, "x_angle": 2.0, "y_angle": 1.0},
            {"z_position": 105, "x_angle": 2.1, "y_angle": 1.1},
            {"z_position": 110, "x_angle": 15.0, "y_angle": 1.0},  # outlier
            {"z_position": 115, "x_angle": 2.0, "y_angle": 0.9},
            {"z_position": 120, "x_angle": 2.1, "y_angle": 1.1},
        ]
        smoothed = integrate_angles(preds, window_size=3)
        # The outlier at index 2 should be smoothed toward 2.0
        assert abs(smoothed[2]["x_angle"] - 2.0) < abs(15.0 - 2.0)

    def test_preserves_raw_values(self) -> None:
        preds = [
            {"z_position": 100, "x_angle": 2.0, "y_angle": 1.0},
            {"z_position": 105, "x_angle": 3.0, "y_angle": 2.0},
            {"z_position": 110, "x_angle": 4.0, "y_angle": 3.0},
        ]
        smoothed = integrate_angles(preds, window_size=3)
        for s in smoothed:
            assert "x_angle_raw" in s
            assert "y_angle_raw" in s

    def test_short_list_unchanged(self) -> None:
        preds = [{"z_position": 100, "x_angle": 2.0, "y_angle": 1.0}]
        result = integrate_angles(preds)
        assert result == preds


class TestRegularizeSpacing:
    def test_smooths_positions(self) -> None:
        # Positions with a bump that should get smoothed
        preds = [
            {"z_position": float(i * 5)} for i in range(10)
        ]
        preds[5]["z_position"] = 50.0  # jump from expected 25
        result = regularize_spacing(preds)
        # The jump at index 5 should be partially smoothed
        assert result[5]["z_position"] < 50.0

    def test_preserves_raw(self) -> None:
        preds = [{"z_position": float(i)} for i in range(5)]
        result = regularize_spacing(preds)
        for r in result:
            assert "z_position_raw" in r


class TestDenormalize:
    def test_denormalize_position(self) -> None:
        preds = [{"z_position": 0.5, "x_angle": 0.5, "y_angle": 0.5}]
        result = denormalize_predictions(preds)
        assert result[0]["z_position"] == 662.0
        assert result[0]["x_angle"] == 0.0
        assert result[0]["y_angle"] == 0.0

    def test_denormalize_edges(self) -> None:
        preds = [{"z_position": 0.0, "x_angle": 0.0, "y_angle": 1.0}]
        result = denormalize_predictions(preds)
        assert result[0]["z_position"] == 0.0
        assert result[0]["x_angle"] == -10.0
        assert result[0]["y_angle"] == 10.0
