"""The first registration pass on a synthetic section, with a stand-in for the feature model."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest
import SimpleITK as sitk
import torch

from belljar.config import DenseRegistrationConfig
from belljar.registration import dense
from belljar.registration.dense import DenseResult, Prepared, prepare, register_dense
from belljar.registration.labels import (
    dense_map,
    folding_share,
    resample_labels,
    sample_labels,
    smooth_labels,
)
from tests import registration_synthetic as synthetic

if TYPE_CHECKING:
    from numpy.typing import NDArray

COMPONENTS = 6
ORACLE_PX = 2.0

AFFINE = sitk.sitkAffine
FIELD = sitk.sitkDisplacementField
SPLINE = sitk.sitkBSplineTransform


def _settings(**changes: Any) -> DenseRegistrationConfig:
    return DenseRegistrationConfig(feature_components=COMPONENTS, exact=True, **changes)


def _run(pair: synthetic.SyntheticPair, settings: DenseRegistrationConfig) -> DenseResult:
    prepared = prepare(
        pair.tissue, pair.atlas, pair.labels, pair.mask, synthetic.derivative_features, settings
    )
    return register_dense(prepared, settings)


def _landmark_error(pair: synthetic.SyntheticPair, transform: sitk.Transform) -> NDArray:
    """Distance in atlas pixels between where landmarks are sent and where they came from."""
    rows, columns = synthetic.landmarks(pair.mask)
    found = dense_map(transform, pair.mask.shape)[rows, columns]
    return np.linalg.norm(found - pair.atlas_positions[rows, columns], axis=-1)


def _stages(transform: sitk.Transform) -> list[int]:
    composite = sitk.CompositeTransform(transform)
    return [
        composite.GetNthTransform(index).GetTransformEnum()
        for index in range(composite.GetNumberOfTransforms())
    ]


def _folding_field(*_: object, **__: object) -> torch.Tensor:
    """A control grid whose neighbouring columns pull in opposite directions."""
    field = torch.zeros(1, 2, 9, 9)
    field[0, 0, :, ::2] = 0.4
    field[0, 0, :, 1::2] = -0.4
    return field


@pytest.fixture(scope="module")
def pair() -> synthetic.SyntheticPair:
    return synthetic.synthetic_pair()


@pytest.fixture(scope="module")
def prepared(pair: synthetic.SyntheticPair) -> Prepared:
    return prepare(
        pair.tissue, pair.atlas, pair.labels, pair.mask, synthetic.derivative_features, _settings()
    )


@pytest.fixture(scope="module")
def full(prepared: Prepared) -> DenseResult:
    return register_dense(prepared, _settings())


class TestOracle:
    def test_known_deformation_is_recovered_to_under_two_atlas_pixels(
        self, pair: synthetic.SyntheticPair, full: DenseResult
    ) -> None:
        error = _landmark_error(pair, full.transform)

        assert len(error) > 50
        assert error.mean() < ORACLE_PX

    def test_outline_affine_alone_does_not_recover_it(
        self, pair: synthetic.SyntheticPair, prepared: Prepared
    ) -> None:
        assert _landmark_error(pair, prepared.affine).mean() > ORACLE_PX

    def test_feature_field_alone_recovers_it(
        self, pair: synthetic.SyntheticPair, prepared: Prepared
    ) -> None:
        result = register_dense(prepared, _settings(polish=False))

        assert _landmark_error(pair, result.transform).mean() < ORACLE_PX

    def test_labels_land_on_the_regions_they_were_cut_from(
        self, pair: synthetic.SyntheticPair, full: DenseResult
    ) -> None:
        truth = sample_labels(pair.labels, pair.atlas_positions)

        assert full.labels.shape == pair.tissue.shape
        assert full.labels.dtype == np.uint32
        assert set(np.unique(full.labels)) <= set(np.unique(pair.labels))
        assert (full.labels == truth)[pair.mask].mean() > 0.97


class TestResult:
    def test_labels_are_the_atlas_labels_resampled_through_the_transform_and_voted(
        self, pair: synthetic.SyntheticPair, full: DenseResult
    ) -> None:
        resampled = resample_labels(pair.labels, full.transform, pair.tissue.shape)

        np.testing.assert_array_equal(full.labels, smooth_labels(resampled, 1.5))
        assert (full.labels != resampled).any()

    def test_vote_can_be_switched_off(
        self, pair: synthetic.SyntheticPair, prepared: Prepared
    ) -> None:
        result = register_dense(prepared, _settings(polish=False, label_vote_sigma=0.0))

        np.testing.assert_array_equal(
            result.labels, resample_labels(pair.labels, result.transform, pair.tissue.shape)
        )

    def test_result_names_the_atlas_the_transform_maps_into(
        self, pair: synthetic.SyntheticPair, full: DenseResult
    ) -> None:
        assert full.atlas is pair.atlas
        np.testing.assert_array_equal(full.atlas_labels, pair.labels)

    def test_smooth_transform_is_kept(self, full: DenseResult) -> None:
        assert full.folding <= DenseRegistrationConfig().folding_limit
        assert not full.used_affine_fallback


class TestPreparation:
    def test_inputs_are_kept_with_the_contrast_enhanced_section(
        self, pair: synthetic.SyntheticPair, prepared: Prepared
    ) -> None:
        assert prepared.tissue is pair.tissue
        assert prepared.atlas is pair.atlas
        np.testing.assert_array_equal(prepared.labels, pair.labels)
        np.testing.assert_array_equal(prepared.mask, pair.mask)
        np.testing.assert_array_equal(
            prepared.contrast_tissue, cv2.createCLAHE(2.0, (8, 8)).apply(pair.tissue)
        )

    def test_atlas_mask_lies_over_the_section_under_the_affine(
        self, pair: synthetic.SyntheticPair, prepared: Prepared
    ) -> None:
        overlap = (prepared.atlas_mask & pair.mask).sum() / (prepared.atlas_mask | pair.mask).sum()

        assert prepared.atlas_mask.shape == pair.tissue.shape
        assert prepared.atlas_mask.dtype == bool
        assert overlap > 0.9

    def test_both_images_are_described_on_the_section_grid_with_reduced_features(
        self, pair: synthetic.SyntheticPair, prepared: Prepared
    ) -> None:
        rows = pair.tissue.shape[0] // synthetic.FEATURE_CELL
        columns = pair.tissue.shape[1] // synthetic.FEATURE_CELL

        assert prepared.tissue_features is not None
        assert prepared.atlas_features is not None
        assert prepared.tissue_features.shape == (1, COMPONENTS, rows, columns)
        assert prepared.atlas_features.shape == (1, COMPONENTS, rows, columns)

    def test_features_are_taken_from_the_enhanced_section_and_the_atlas_under_the_affine(
        self, pair: synthetic.SyntheticPair, prepared: Prepared
    ) -> None:
        seen: list[NDArray[np.uint8]] = []

        def recording(image: NDArray[np.uint8]) -> torch.Tensor:
            seen.append(image)
            return synthetic.derivative_features(image)

        prepare(pair.tissue, pair.atlas, pair.labels, pair.mask, recording, _settings())

        assert len(seen) == 2
        np.testing.assert_array_equal(seen[0], prepared.contrast_tissue)
        assert seen[1].shape == pair.tissue.shape
        on_section = seen[1][prepared.atlas_mask & pair.mask].astype(float)
        assert np.corrcoef(on_section, pair.tissue[prepared.atlas_mask & pair.mask])[0, 1] > 0.8

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"tissue": np.zeros((210, 190), np.uint16)}, "section must be an 8-bit grayscale"),
            ({"atlas": np.zeros((160, 140, 3), np.uint8)}, "atlas slice must be an 8-bit"),
            ({"labels": np.ones((20, 20), np.uint32)}, "labels have shape"),
            ({"mask": np.ones((20, 20), bool)}, "section mask has shape"),
            ({"mask": np.zeros((210, 190), bool)}, "tissue mask is empty"),
            ({"labels": np.zeros((160, 140), np.uint32)}, "atlas mask is empty"),
        ],
    )
    def test_unusable_inputs_are_refused(
        self, pair: synthetic.SyntheticPair, change: dict[str, NDArray], message: str
    ) -> None:
        inputs = {
            "tissue": pair.tissue,
            "atlas": pair.atlas,
            "labels": pair.labels,
            "mask": pair.mask,
        }
        inputs.update(change)

        with pytest.raises(ValueError, match=message):
            prepare(
                inputs["tissue"],
                inputs["atlas"],
                inputs["labels"],
                inputs["mask"],
                synthetic.derivative_features,
                _settings(),
            )

    def test_feature_field_without_an_extractor_is_refused(
        self, pair: synthetic.SyntheticPair
    ) -> None:
        with pytest.raises(ValueError, match="needs a feature extractor"):
            prepare(pair.tissue, pair.atlas, pair.labels, pair.mask, None, _settings())


class TestStageSwitches:
    def test_all_stages_run_by_default(self, full: DenseResult) -> None:
        assert _stages(full.transform) == [AFFINE, FIELD, SPLINE]

    def test_without_the_feature_field_the_affine_goes_to_the_polish(
        self, pair: synthetic.SyntheticPair
    ) -> None:
        settings = _settings(feature_field=False)

        prepared = prepare(pair.tissue, pair.atlas, pair.labels, pair.mask, None, settings)
        result = register_dense(prepared, settings)

        assert prepared.tissue_features is None
        assert prepared.atlas_features is None
        assert _stages(result.transform) == [AFFINE, SPLINE]
        assert _landmark_error(pair, result.transform).mean() < ORACLE_PX

    def test_without_the_polish_the_feature_field_is_the_last_stage(
        self, prepared: Prepared
    ) -> None:
        result = register_dense(prepared, _settings(polish=False))

        assert _stages(result.transform) == [AFFINE, FIELD]

    def test_without_either_the_labels_come_through_the_outline_affine(
        self, pair: synthetic.SyntheticPair, prepared: Prepared
    ) -> None:
        result = register_dense(prepared, _settings(feature_field=False, polish=False))

        assert _stages(result.transform) == [AFFINE]
        through_affine = resample_labels(pair.labels, prepared.affine, pair.tissue.shape)
        np.testing.assert_array_equal(result.labels, smooth_labels(through_affine, 1.5))

    def test_feature_field_on_a_preparation_without_features_is_refused(
        self, pair: synthetic.SyntheticPair
    ) -> None:
        without = prepare(
            pair.tissue, pair.atlas, pair.labels, pair.mask, None, _settings(feature_field=False)
        )

        with pytest.raises(ValueError, match="holds no features"):
            register_dense(without, _settings())


class TestSettingsReachTheStages:
    @pytest.fixture
    def calls(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, Any]]:
        """Replace the three fits by recorders that return a transform that changes nothing."""
        recorded: dict[str, dict[str, Any]] = {}

        def outline(tissue_mask: NDArray, atlas_mask: NDArray, **arguments: Any) -> sitk.Transform:
            recorded["outline"] = arguments
            return sitk.AffineTransform(2)

        def field(*_: object, **arguments: Any) -> torch.Tensor:
            recorded["field"] = arguments
            return torch.zeros(1, 2, 3, 3)

        def polish(*_: object, **arguments: Any) -> sitk.Transform:
            recorded["polish"] = arguments
            return sitk.Transform(2, sitk.sitkIdentity)

        monkeypatch.setattr(dense, "outline_affine", outline)
        monkeypatch.setattr(dense, "optimise_field", field)
        monkeypatch.setattr(dense, "polish_transform", polish)
        return recorded

    def test_every_setting_is_handed_to_its_stage(
        self, pair: synthetic.SyntheticPair, calls: dict[str, dict[str, Any]]
    ) -> None:
        settings = DenseRegistrationConfig(
            feature_components=COMPONENTS,
            control_grids=(3, 6),
            bending_weight=0.7,
            outline_weight=2.5,
            field_iterations=11,
            field_learning_rate=0.02,
            polish_mesh=5,
            polish_levels=3,
            polish_iterations=13,
            itk_threads=2,
        )

        _run(pair, settings)

        assert calls["outline"] == {"threads": 2}
        assert calls["field"] == {
            "grids": (3, 6),
            "iterations": 11,
            "bending_weight": 0.7,
            "outline_weight": 2.5,
            "learning_rate": 0.02,
        }
        assert calls["polish"] == {
            "sampling": (0.3, 0.3, 0.3),
            "threads": 2,
            "mesh": 5,
            "levels": 3,
            "iterations": 13,
        }

    def test_exact_mode_runs_every_fit_on_one_thread(
        self, pair: synthetic.SyntheticPair, calls: dict[str, dict[str, Any]]
    ) -> None:
        _run(pair, _settings(itk_threads=8))

        assert calls["outline"]["threads"] == 1
        assert calls["polish"]["threads"] == 1
        assert calls["polish"]["sampling"] == (0.3, 0.1)


class TestFoldingGuard:
    def test_folding_transform_falls_back_to_the_outline_affine(
        self,
        pair: synthetic.SyntheticPair,
        prepared: Prepared,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setattr(dense, "optimise_field", _folding_field)
        settings = _settings(polish=False)

        with caplog.at_level(logging.WARNING, logger="belljar.registration.dense"):
            result = register_dense(prepared, settings)

        assert result.used_affine_fallback
        assert result.folding > 0.3
        assert _stages(result.transform) == [AFFINE]
        through_affine = resample_labels(pair.labels, prepared.affine, pair.tissue.shape)
        np.testing.assert_array_equal(result.labels, smooth_labels(through_affine, 1.5))
        assert [record.levelname for record in caplog.records] == ["WARNING"]
        assert "falling back to the outline affine" in caplog.records[0].getMessage()

    def test_folding_is_measured_inside_the_section_mask(
        self, pair: synthetic.SyntheticPair, prepared: Prepared, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def folds_above_the_section(*_: object, **__: object) -> torch.Tensor:
            field = torch.zeros(1, 2, 17, 17)
            field[0, 1, 0, :] = 0.6
            return field

        monkeypatch.setattr(dense, "optimise_field", folds_above_the_section)

        result = register_dense(prepared, _settings(polish=False))

        assert folding_share(result.transform, pair.tissue.shape) > 0.03
        assert result.folding == 0.0
        assert not result.used_affine_fallback
        assert _stages(result.transform) == [AFFINE, FIELD]

    def test_fold_within_the_limit_is_kept(
        self, prepared: Prepared, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(dense, "optimise_field", _folding_field)

        result = register_dense(prepared, _settings(polish=False, folding_limit=1.0))

        assert result.folding > 0.3
        assert not result.used_affine_fallback
        assert _stages(result.transform) == [AFFINE, FIELD]

    def test_smooth_fit_logs_nothing(
        self, prepared: Prepared, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="belljar.registration.dense"):
            register_dense(prepared, _settings(polish=False))

        assert not caplog.records


class TestExactMode:
    def test_two_runs_give_identical_labels(
        self, pair: synthetic.SyntheticPair, full: DenseResult
    ) -> None:
        again = _run(pair, _settings())

        np.testing.assert_array_equal(again.labels, full.labels)
        assert again.transform.GetParameters() == full.transform.GetParameters()
        assert again.folding == full.folding

    def test_default_mode_recovers_the_deformation_too(self, pair: synthetic.SyntheticPair) -> None:
        result = _run(pair, DenseRegistrationConfig(feature_components=COMPONENTS))

        assert _landmark_error(pair, result.transform).mean() < ORACLE_PX
