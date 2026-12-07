"""Dense registration of a synthetic section, with a stand-in for the feature model."""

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
from belljar.registration.dense import (
    DenseResult,
    Prepared,
    SectionInput,
    finish_registration,
    load_feature_extractor,
    prepare,
    prepare_section,
    register_dense,
    register_once,
    transform_before_polish,
)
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

    from belljar.registration.features import FeatureExtractor

COMPONENTS = 6
ORACLE_PX = 2.0

AFFINE = sitk.sitkAffine
FIELD = sitk.sitkDisplacementField
SPLINE = sitk.sitkBSplineTransform

# Enough to show which stages run and that a run repeats; not enough to converge.
FEW_STEPS = {"field_iterations": 10, "polish_iterations": 3}


def _settings(**changes: Any) -> DenseRegistrationConfig:
    return DenseRegistrationConfig(feature_components=COMPONENTS, exact=True, **changes)


def _run(pair: synthetic.SyntheticPair, settings: DenseRegistrationConfig) -> DenseResult:
    return register_once(
        pair.tissue,
        pair.mask,
        pair.atlas,
        pair.atlas_labels,
        synthetic.derivative_features,
        settings,
    )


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


def _stage_parameters(transform: sitk.Transform) -> list[tuple[float, ...]]:
    composite = sitk.CompositeTransform(transform)
    return [
        composite.GetNthTransform(index).GetParameters()
        for index in range(composite.GetNumberOfTransforms())
    ]


def _folding_field(*_: object, **__: object) -> torch.Tensor:
    """A control grid whose neighbouring columns pull in opposite directions."""
    field = torch.zeros(1, 2, 9, 9)
    field[0, 0, :, ::2] = 0.4
    field[0, 0, :, 1::2] = -0.4
    return field


def _field_folding_in_a_patch(*_: object, **__: object) -> torch.Tensor:
    """A control grid still everywhere but at two neighbours in the middle, pulled together."""
    field = torch.zeros(1, 2, 9, 9)
    field[0, 0, 4, 4] = 0.2
    field[0, 0, 4, 5] = -0.2
    return field


def _counting(calls: list[NDArray[np.uint8]]) -> FeatureExtractor:
    def extractor(image: NDArray[np.uint8], *, long_side: int | None = None) -> torch.Tensor:
        calls.append(image)
        return synthetic.derivative_features(image, long_side=long_side)

    return extractor


@pytest.fixture(scope="module")
def pair() -> synthetic.SyntheticPair:
    return synthetic.synthetic_pair()


@pytest.fixture(scope="module")
def section(pair: synthetic.SyntheticPair) -> SectionInput:
    return prepare_section(pair.tissue, pair.mask, synthetic.derivative_features, _settings())


@pytest.fixture(scope="module")
def prepared(pair: synthetic.SyntheticPair, section: SectionInput) -> Prepared:
    return prepare(
        section, pair.atlas, pair.atlas_labels, synthetic.derivative_features, _settings()
    )


@pytest.fixture(scope="module")
def full(prepared: Prepared) -> DenseResult:
    return register_dense(prepared, _settings())


@pytest.fixture(scope="module")
def field_only(prepared: Prepared) -> DenseResult:
    return register_dense(prepared, _settings(polish=False))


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
        self, pair: synthetic.SyntheticPair, field_only: DenseResult
    ) -> None:
        assert _landmark_error(pair, field_only.transform).mean() < ORACLE_PX

    def test_labels_land_on_the_regions_they_were_cut_from(
        self, pair: synthetic.SyntheticPair, full: DenseResult
    ) -> None:
        truth = sample_labels(pair.atlas_labels, pair.atlas_positions)

        assert full.labels.shape == pair.tissue.shape
        assert full.labels.dtype == np.uint32
        assert set(np.unique(full.labels)) <= set(np.unique(pair.atlas_labels))
        assert (full.labels == truth)[pair.mask].mean() > 0.97

    @pytest.mark.slow
    def test_default_mode_recovers_it_too(self, pair: synthetic.SyntheticPair) -> None:
        result = _run(pair, DenseRegistrationConfig(feature_components=COMPONENTS))

        assert _landmark_error(pair, result.transform).mean() < ORACLE_PX


class TestResult:
    def test_labels_are_the_atlas_labels_resampled_through_the_transform_and_voted(
        self, pair: synthetic.SyntheticPair, full: DenseResult
    ) -> None:
        resampled = resample_labels(pair.atlas_labels, full.transform, pair.tissue.shape)

        np.testing.assert_array_equal(full.labels, smooth_labels(resampled, 1.5))
        assert (full.labels != resampled).any()

    def test_vote_can_be_switched_off(
        self, pair: synthetic.SyntheticPair, prepared: Prepared
    ) -> None:
        result = register_dense(
            prepared, _settings(feature_field=False, polish=False, label_vote_sigma=0.0)
        )

        np.testing.assert_array_equal(
            result.labels, resample_labels(pair.atlas_labels, prepared.affine, pair.tissue.shape)
        )

    def test_result_names_the_atlas_the_transform_maps_into(
        self, pair: synthetic.SyntheticPair, full: DenseResult
    ) -> None:
        assert full.atlas is pair.atlas
        np.testing.assert_array_equal(full.atlas_labels, pair.atlas_labels)

    def test_smooth_transform_is_kept(self, full: DenseResult) -> None:
        assert full.folding <= DenseRegistrationConfig().folding_check
        assert not full.used_affine_fallback

    def test_one_call_registers_a_section_as_the_three_steps_do(
        self, pair: synthetic.SyntheticPair, prepared: Prepared
    ) -> None:
        settings = _settings(**FEW_STEPS)

        in_one_call = _run(pair, settings)
        step_by_step = register_dense(prepared, settings)

        np.testing.assert_array_equal(in_one_call.labels, step_by_step.labels)
        assert _stages(in_one_call.transform) == [AFFINE, FIELD, SPLINE]


class TestSectionPreparation:
    def test_section_is_kept_with_its_contrast_enhanced_image(
        self, pair: synthetic.SyntheticPair, section: SectionInput
    ) -> None:
        assert section.tissue is pair.tissue
        np.testing.assert_array_equal(section.mask, pair.mask)
        np.testing.assert_array_equal(
            section.contrast_tissue, cv2.createCLAHE(2.0, (8, 8)).apply(pair.tissue)
        )

    def test_features_are_those_of_the_enhanced_image_before_any_reduction(
        self, section: SectionInput
    ) -> None:
        assert section.raw_features is not None
        assert torch.equal(
            section.raw_features, synthetic.derivative_features(section.contrast_tissue)
        )
        assert section.raw_features.shape[1] > COMPONENTS

    def test_without_the_feature_field_no_features_are_taken(
        self, pair: synthetic.SyntheticPair
    ) -> None:
        calls: list[NDArray[np.uint8]] = []
        off = _settings(feature_field=False)

        with_extractor = prepare_section(pair.tissue, pair.mask, _counting(calls), off)
        without_extractor = prepare_section(pair.tissue, pair.mask, None, off)

        assert not calls
        assert with_extractor.raw_features is None
        assert without_extractor.raw_features is None

    def test_another_mask_shares_the_images_and_the_features(
        self, pair: synthetic.SyntheticPair, section: SectionInput
    ) -> None:
        left = pair.mask.copy()
        left[:, pair.mask.shape[1] // 2 :] = False

        under_left = section.with_mask(left)

        np.testing.assert_array_equal(under_left.mask, left)
        np.testing.assert_array_equal(section.mask, pair.mask)
        assert under_left.tissue is section.tissue
        assert under_left.contrast_tissue is section.contrast_tissue
        assert under_left.raw_features is section.raw_features

    @pytest.mark.parametrize(
        ("mask", "message"),
        [
            (np.ones((20, 20), bool), "section mask has shape"),
            (np.zeros(synthetic.SECTION_SHAPE, bool), "section mask is empty"),
        ],
        ids=["another shape", "empty"],
    )
    def test_unusable_mask_is_refused_at_first_and_when_replaced(
        self, pair: synthetic.SyntheticPair, section: SectionInput, mask: NDArray, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            prepare_section(pair.tissue, mask, synthetic.derivative_features, _settings())
        with pytest.raises(ValueError, match=message):
            section.with_mask(mask)

    def test_section_that_is_not_8_bit_grey_is_refused(self, pair: synthetic.SyntheticPair) -> None:
        with pytest.raises(ValueError, match="section must be an 8-bit grayscale"):
            prepare_section(pair.tissue.astype(np.uint16), pair.mask, synthetic.derivative_features)

    def test_feature_field_without_an_extractor_is_refused(
        self, pair: synthetic.SyntheticPair
    ) -> None:
        with pytest.raises(ValueError, match="needs a feature extractor"):
            prepare_section(pair.tissue, pair.mask, None, _settings())

    @pytest.mark.parametrize(
        ("returned", "described"),
        [
            (torch.zeros(1, 9, 4, 4, dtype=torch.float64), "torch.float64 tensor"),
            (torch.zeros(9, 4, 4), r"shape \(9, 4, 4\)"),
            (torch.zeros(2, 9, 4, 4), r"shape \(2, 9, 4, 4\)"),
            (np.zeros((1, 9, 4, 4), np.float32), "ndarray"),
        ],
        ids=["float64", "three axes", "a batch of two", "an array"],
    )
    def test_extractor_that_breaks_its_contract_is_named(
        self, pair: synthetic.SyntheticPair, returned: Any, described: str
    ) -> None:
        with pytest.raises(ValueError, match=f"for the section it returned .*{described}"):
            prepare_section(
                pair.tissue, pair.mask, lambda image, *, long_side=None: returned, _settings()
            )


class TestPreparation:
    def test_atlas_side_is_kept_beside_the_section(
        self, pair: synthetic.SyntheticPair, section: SectionInput, prepared: Prepared
    ) -> None:
        assert prepared.section is section
        assert prepared.atlas is pair.atlas
        np.testing.assert_array_equal(prepared.atlas_labels, pair.atlas_labels)
        assert prepared.atlas_labels.dtype == np.uint32
        assert prepared.affine.GetTransformEnum() == AFFINE

    def test_atlas_mask_lies_over_the_section_under_the_affine(
        self, pair: synthetic.SyntheticPair, prepared: Prepared
    ) -> None:
        on_section = prepared.atlas_mask_on_section
        overlap = (on_section & pair.mask).sum() / (on_section | pair.mask).sum()

        assert on_section.shape == pair.tissue.shape
        assert on_section.dtype == bool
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

    def test_only_the_atlas_under_the_affine_goes_through_the_extractor(
        self, pair: synthetic.SyntheticPair, section: SectionInput, prepared: Prepared
    ) -> None:
        calls: list[NDArray[np.uint8]] = []

        again = prepare(section, pair.atlas, pair.atlas_labels, _counting(calls), _settings())

        assert len(calls) == 1
        assert calls[0].shape == pair.tissue.shape
        both = prepared.atlas_mask_on_section & pair.mask
        assert np.corrcoef(calls[0][both].astype(float), pair.tissue[both])[0, 1] > 0.8
        assert again.tissue_features is not None
        assert prepared.tissue_features is not None
        assert torch.equal(again.tissue_features, prepared.tissue_features)

    def test_given_affine_is_used_in_place_of_a_fit(
        self,
        pair: synthetic.SyntheticPair,
        section: SectionInput,
        prepared: Prepared,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def no_fit(*_: object, **__: object) -> sitk.Transform:
            raise AssertionError("the outline affine must not be fitted")

        monkeypatch.setattr(dense, "outline_affine", no_fit)

        reused = prepare(
            section,
            pair.atlas,
            pair.atlas_labels,
            synthetic.derivative_features,
            _settings(),
            affine=prepared.affine,
        )

        assert reused.affine.GetParameters() == prepared.affine.GetParameters()
        np.testing.assert_array_equal(reused.atlas_mask_on_section, prepared.atlas_mask_on_section)
        assert reused.atlas_features is not None
        assert prepared.atlas_features is not None
        assert torch.equal(reused.atlas_features, prepared.atlas_features)

    def test_section_is_prepared_again_for_a_changed_atlas_under_another_mask(
        self, pair: synthetic.SyntheticPair, section: SectionInput, prepared: Prepared
    ) -> None:
        calls: list[NDArray[np.uint8]] = []
        cut = synthetic.atlas_slice()[1] == synthetic.VENTRICLE
        cut_atlas = pair.atlas * ~cut
        cut_labels = pair.atlas_labels * ~cut
        smaller = pair.mask & (cv2.erode(pair.mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)

        again = prepare(
            section.with_mask(smaller),
            cut_atlas,
            cut_labels,
            _counting(calls),
            _settings(),
            affine=prepared.affine,
        )
        result = register_dense(again, _settings(polish=False, **FEW_STEPS))

        assert len(calls) == 1
        np.testing.assert_array_equal(again.section.mask, smaller)
        assert again.section.contrast_tissue is section.contrast_tissue
        assert again.atlas is cut_atlas
        assert not again.atlas_mask_on_section[prepared.atlas_mask_on_section].all()
        assert result.atlas_labels is again.atlas_labels
        assert synthetic.VENTRICLE not in result.labels

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"atlas": np.zeros((160, 140, 3), np.uint8)}, "atlas slice must be an 8-bit"),
            ({"atlas_labels": np.ones((20, 20), np.uint32)}, "atlas labels have shape"),
            ({"atlas_labels": np.zeros((160, 140), np.uint32)}, "no labelled atlas pixels"),
        ],
        ids=["colour atlas", "labels of another shape", "labels all zero"],
    )
    def test_unusable_atlas_inputs_are_refused(
        self,
        pair: synthetic.SyntheticPair,
        section: SectionInput,
        change: dict[str, NDArray],
        message: str,
    ) -> None:
        inputs = {"atlas": pair.atlas, "atlas_labels": pair.atlas_labels, **change}

        with pytest.raises(ValueError, match=message):
            prepare(
                section,
                inputs["atlas"],
                inputs["atlas_labels"],
                synthetic.derivative_features,
                _settings(),
            )

    def test_affine_that_is_not_of_the_plane_is_refused(
        self, pair: synthetic.SyntheticPair, section: SectionInput
    ) -> None:
        with pytest.raises(ValueError, match="transform of the plane"):
            prepare(
                section,
                pair.atlas,
                pair.atlas_labels,
                synthetic.derivative_features,
                _settings(),
                affine=sitk.AffineTransform(3),
            )

    def test_feature_field_on_a_section_without_features_is_refused(
        self, pair: synthetic.SyntheticPair
    ) -> None:
        bare = prepare_section(pair.tissue, pair.mask, None, _settings(feature_field=False))

        with pytest.raises(ValueError, match="section was prepared without features"):
            prepare(bare, pair.atlas, pair.atlas_labels, synthetic.derivative_features, _settings())

    def test_feature_field_without_an_extractor_is_refused(
        self, pair: synthetic.SyntheticPair, section: SectionInput
    ) -> None:
        with pytest.raises(ValueError, match="needs a feature extractor"):
            prepare(section, pair.atlas, pair.atlas_labels, None, _settings())

    def test_extractor_that_breaks_its_contract_on_the_atlas_is_named(
        self, pair: synthetic.SyntheticPair, section: SectionInput
    ) -> None:
        def halves(image: NDArray[np.uint8]) -> torch.Tensor:
            return synthetic.derivative_features(image).half()

        with pytest.raises(ValueError, match="for the atlas slice it returned a torch.float16"):
            prepare(section, pair.atlas, pair.atlas_labels, halves, _settings())


class TestFeatureExtractorFromSettings:
    def test_weights_and_long_side_of_the_settings_reach_the_loader(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        loaded: list[dict[str, Any]] = []

        def loader(weights_path: str, **arguments: Any) -> FeatureExtractor:
            loaded.append({"weights_path": weights_path, **arguments})
            return synthetic.derivative_features

        monkeypatch.setattr(dense, "load_dinov2_extractor", loader)

        extractor = load_feature_extractor(
            "one.safetensors", DenseRegistrationConfig(feature_long_side=700), device="cpu"
        )
        load_feature_extractor("other.safetensors")

        assert extractor is synthetic.derivative_features
        assert loaded == [
            {"weights_path": "one.safetensors", "device": "cpu", "long_side": 700},
            {"weights_path": "other.safetensors", "device": None, "long_side": 1260},
        ]


class TestStageSwitches:
    def test_all_stages_run_by_default(self, full: DenseResult) -> None:
        assert _stages(full.transform) == [AFFINE, FIELD, SPLINE]

    def test_without_the_feature_field_the_affine_goes_to_the_polish(
        self, pair: synthetic.SyntheticPair
    ) -> None:
        settings = _settings(feature_field=False, polish_iterations=FEW_STEPS["polish_iterations"])

        bare = prepare_section(pair.tissue, pair.mask, None, settings)
        prepared = prepare(bare, pair.atlas, pair.atlas_labels, None, settings)
        result = register_dense(prepared, settings)

        assert prepared.tissue_features is None
        assert prepared.atlas_features is None
        assert _stages(result.transform) == [AFFINE, SPLINE]
        assert any(_stage_parameters(result.transform)[1])

    def test_without_the_polish_the_feature_field_is_the_last_stage(
        self, field_only: DenseResult
    ) -> None:
        assert _stages(field_only.transform) == [AFFINE, FIELD]

    def test_without_either_the_labels_come_through_the_outline_affine(
        self, pair: synthetic.SyntheticPair, prepared: Prepared
    ) -> None:
        result = register_dense(prepared, _settings(feature_field=False, polish=False))

        assert _stages(result.transform) == [AFFINE]
        through_affine = resample_labels(pair.atlas_labels, prepared.affine, pair.tissue.shape)
        np.testing.assert_array_equal(result.labels, smooth_labels(through_affine, 1.5))

    def test_feature_field_on_a_preparation_without_features_is_refused(
        self, pair: synthetic.SyntheticPair
    ) -> None:
        off = _settings(feature_field=False)
        bare = prepare_section(pair.tissue, pair.mask, None, off)
        without = prepare(bare, pair.atlas, pair.atlas_labels, None, off)

        with pytest.raises(ValueError, match="holds no features"):
            register_dense(without, _settings())


class TestTransformBeforePolish:
    def test_it_is_the_affine_and_the_feature_field_of_the_full_registration(
        self, prepared: Prepared, full: DenseResult
    ) -> None:
        before = transform_before_polish(prepared, _settings())

        assert _stages(before) == [AFFINE, FIELD]
        assert _stage_parameters(before) == _stage_parameters(full.transform)[:2]

    def test_without_the_feature_field_it_is_the_affine(self, prepared: Prepared) -> None:
        before = transform_before_polish(prepared, _settings(feature_field=False))

        assert _stages(before) == [AFFINE]
        assert _stage_parameters(before) == [prepared.affine.GetParameters()]

    def test_registration_carries_it_beside_the_transform_it_polished(
        self, prepared: Prepared, full: DenseResult, field_only: DenseResult
    ) -> None:
        before = _stage_parameters(transform_before_polish(prepared, _settings()))

        assert _stage_parameters(full.before_polish) == before
        assert _stage_parameters(full.transform)[:2] == before
        assert len(_stage_parameters(full.transform)) == 3
        assert _stage_parameters(field_only.before_polish) == before
        assert _stage_parameters(field_only.transform) == before

    def test_registration_that_fell_back_to_its_affine_carries_what_was_fitted(
        self, prepared: Prepared, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(dense, "optimise_field", _folding_field)
        settings = _settings(polish=False, folding_limit=0.01)

        fallen_back = register_dense(prepared, settings)

        assert fallen_back.used_affine_fallback is True
        assert _stages(fallen_back.transform) == [AFFINE]
        assert _stages(fallen_back.before_polish) == [AFFINE, FIELD]
        assert _stage_parameters(fallen_back.before_polish) == _stage_parameters(
            transform_before_polish(prepared, settings)
        )


class TestFinishRegistration:
    def test_registration_fitted_without_the_polish_is_finished_to_the_full_one(
        self, prepared: Prepared, full: DenseResult, field_only: DenseResult
    ) -> None:
        finished = finish_registration(prepared, field_only.before_polish, _settings())

        assert _stage_parameters(finished.transform) == _stage_parameters(full.transform)
        np.testing.assert_array_equal(finished.labels, full.labels)
        assert finished.folding == full.folding
        assert finished.before_polish is field_only.before_polish

    def test_no_feature_field_is_fitted(
        self, prepared: Prepared, field_only: DenseResult, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(*_: object, **__: object) -> torch.Tensor:
            raise AssertionError("finishing a registration fits no feature field")

        monkeypatch.setattr(dense, "optimise_field", refuse)

        finished = finish_registration(
            prepared, field_only.before_polish, _settings(polish_iterations=1)
        )

        assert _stages(finished.transform) == [AFFINE, FIELD, SPLINE]

    def test_transform_handed_in_is_left_without_the_polish(
        self, prepared: Prepared, field_only: DenseResult
    ) -> None:
        before = _stage_parameters(field_only.before_polish)

        finish_registration(prepared, field_only.before_polish, _settings(polish_iterations=1))

        assert _stages(field_only.before_polish) == [AFFINE, FIELD]
        assert _stage_parameters(field_only.before_polish) == before
        assert _stages(field_only.transform) == [AFFINE, FIELD]

    def test_without_the_polish_the_labels_come_through_the_transform_handed_in(
        self, prepared: Prepared, full: DenseResult, field_only: DenseResult
    ) -> None:
        unpolished = finish_registration(prepared, full.before_polish, _settings(polish=False))

        assert _stage_parameters(unpolished.transform) == _stage_parameters(field_only.transform)
        np.testing.assert_array_equal(unpolished.labels, field_only.labels)
        assert unpolished.folding == field_only.folding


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
        _run(pair, _settings())

        assert calls["outline"]["threads"] == 1
        assert calls["polish"]["threads"] == 1
        assert calls["polish"]["sampling"] == (0.3, 0.1)


class TestFoldingGuard:
    def test_folding_transform_falls_back_to_the_affine(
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
        through_affine = resample_labels(pair.atlas_labels, prepared.affine, pair.tissue.shape)
        np.testing.assert_array_equal(result.labels, smooth_labels(through_affine, 1.5))
        assert [record.levelname for record in caplog.records] == ["WARNING"]
        assert "falling back to the affine" in caplog.records[0].getMessage()

    def test_field_that_is_not_a_number_falls_back_to_the_affine(
        self, prepared: Prepared, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def not_a_number(*_: object, **__: object) -> torch.Tensor:
            return torch.full((1, 2, 9, 9), float("nan"))

        monkeypatch.setattr(dense, "optimise_field", not_a_number)

        result = register_dense(prepared, _settings(polish=False))

        assert result.used_affine_fallback
        assert result.folding == 1.0
        assert _stages(result.transform) == [AFFINE]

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

    def test_fold_in_a_patch_is_kept_and_named_in_a_warning(
        self,
        prepared: Prepared,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setattr(dense, "optimise_field", _field_folding_in_a_patch)
        settings = _settings(polish=False)

        with caplog.at_level(logging.WARNING, logger="belljar.registration.dense"):
            result = register_dense(prepared, settings)

        assert settings.folding_check < result.folding < settings.folding_limit
        assert not result.used_affine_fallback
        assert _stages(result.transform) == [AFFINE, FIELD]
        assert [record.levelname for record in caplog.records] == ["WARNING"]
        message = caplog.records[0].getMessage()
        assert f"folds on {100 * result.folding:.2f}% of the section" in message
        assert "the section should be checked" in message
        assert "falling back" not in message

    def test_fold_in_a_patch_above_the_limit_of_the_settings_falls_back(
        self, prepared: Prepared, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(dense, "optimise_field", _field_folding_in_a_patch)

        result = register_dense(prepared, _settings(polish=False, folding_limit=0.01))

        assert result.folding > 0.01
        assert result.used_affine_fallback
        assert _stages(result.transform) == [AFFINE]

    def test_fold_within_the_check_share_logs_nothing(
        self,
        prepared: Prepared,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setattr(dense, "optimise_field", _field_folding_in_a_patch)

        with caplog.at_level(logging.WARNING, logger="belljar.registration.dense"):
            result = register_dense(prepared, _settings(polish=False, folding_check=0.03))

        assert 0.0 < result.folding <= 0.03
        assert not result.used_affine_fallback
        assert not caplog.records

    def test_smooth_fit_logs_nothing(
        self, prepared: Prepared, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="belljar.registration.dense"):
            register_dense(prepared, _settings(polish=False, **FEW_STEPS))

        assert not caplog.records


class TestExactMode:
    def test_two_runs_give_identical_labels(self, pair: synthetic.SyntheticPair) -> None:
        settings = _settings(**FEW_STEPS)

        one = _run(pair, settings)
        two = _run(pair, settings)

        np.testing.assert_array_equal(one.labels, two.labels)
        parameters = _stage_parameters(one.transform)
        assert _stages(one.transform) == [AFFINE, FIELD, SPLINE]
        assert all(len(stage) > 0 for stage in parameters)
        assert any(parameters[1])
        assert any(parameters[2])
        assert parameters == _stage_parameters(two.transform)
        assert one.folding == two.folding
