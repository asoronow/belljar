"""Settings of the dense registration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from belljar.config import BelljarConfig, DenseRegistrationConfig, ItkExecution
from belljar.registration import features, field, polish

if TYPE_CHECKING:
    from pathlib import Path


def test_defaults() -> None:
    settings = DenseRegistrationConfig()

    assert settings.model_dump() == {
        "feature_long_side": 1260,
        "feature_components": 24,
        "control_grids": (5, 9, 17),
        "bending_weight": 0.2,
        "outline_weight": 4.0,
        "field_iterations": 150,
        "field_learning_rate": 0.01,
        "feature_field": True,
        "polish": True,
        "polish_mesh": 4,
        "polish_levels": 2,
        "polish_iterations": 40,
        "label_vote_sigma": 1.5,
        "exact": False,
        "itk_threads": 4,
        "folding_check": 0.005,
        "folding_limit": 0.05,
    }


def test_defaults_are_the_defaults_of_the_functions_they_configure() -> None:
    settings = DenseRegistrationConfig()

    assert settings.feature_long_side == features.FEATURE_LONG_SIDE
    assert settings.feature_components == features.FEATURE_COMPONENTS
    assert settings.control_grids == field.CONTROL_GRIDS
    assert settings.bending_weight == field.BENDING_WEIGHT
    assert settings.outline_weight == field.OUTLINE_WEIGHT
    assert settings.field_iterations == field.FIELD_ITERATIONS
    assert settings.field_learning_rate == field.FIELD_LEARNING_RATE
    assert settings.polish_mesh == polish.POLISH_MESH
    assert settings.polish_levels == polish.POLISH_LEVELS
    assert settings.polish_iterations == polish.POLISH_ITERATIONS


def test_default_runs_on_the_configured_threads_and_samples_every_level_alike() -> None:
    assert DenseRegistrationConfig().itk_execution() == ItkExecution(4, (0.3, 0.3))
    assert DenseRegistrationConfig(itk_threads=8).itk_execution() == ItkExecution(8, (0.3, 0.3))


def test_exact_runs_on_one_thread_and_samples_the_finest_level_less() -> None:
    assert DenseRegistrationConfig(exact=True).itk_execution() == ItkExecution(1, (0.3, 0.1))


def test_exact_with_another_thread_count_is_refused() -> None:
    with pytest.raises(ValidationError, match="exact mode runs on one thread"):
        DenseRegistrationConfig(exact=True, itk_threads=8)


@pytest.mark.parametrize("threads", [1, 4], ids=["one", "the default"])
def test_exact_accepts_one_thread_and_the_default_a_saved_config_carries(threads: int) -> None:
    settings = DenseRegistrationConfig(exact=True, itk_threads=threads)

    assert settings.itk_execution().threads == 1
    assert DenseRegistrationConfig.model_validate(settings.model_dump()) == settings


@pytest.mark.parametrize(
    ("levels", "exact", "sampling"),
    [
        (1, False, (0.3,)),
        (1, True, (0.1,)),
        (3, False, (0.3, 0.3, 0.3)),
        (3, True, (0.3, 0.3, 0.1)),
    ],
)
def test_sampling_has_one_share_per_polish_level(
    levels: int, exact: bool, sampling: tuple[float, ...]
) -> None:
    settings = DenseRegistrationConfig(polish_levels=levels, exact=exact)

    assert settings.itk_execution().polish_sampling == sampling


@pytest.mark.parametrize(
    "values",
    [
        {"control_grids": ()},
        {"control_grids": (5, 1)},
        {"control_grids": (9, 5)},
        {"control_grids": (5, 5, 9)},
        {"feature_components": 0},
        {"feature_long_side": 13},
        {"polish_mesh": 0},
        {"polish_mesh": 33},
        {"polish_levels": 6},
        {"itk_threads": 0},
        {"polish_levels": 0},
        {"field_iterations": 0},
        {"field_learning_rate": 0.0},
        {"folding_limit": 1.5},
        {"folding_check": -0.1},
        {"folding_check": 0.06},
        {"folding_limit": 0.004},
        {"label_vote_sigma": -1.0},
        {"bspline_grid_size": 10},
    ],
    ids=lambda values: "{}={}".format(*next(iter(values.items()))),
)
def test_unusable_settings_are_refused(values: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        DenseRegistrationConfig(**values)


def test_check_share_above_the_folding_limit_is_refused() -> None:
    with pytest.raises(ValidationError, match="folding_check is 0.2, above the folding_limit"):
        DenseRegistrationConfig(folding_check=0.2, folding_limit=0.1)


@pytest.mark.parametrize(
    ("check", "limit"),
    [(0.0, 0.0), (0.01, 0.01), (0.0, 0.004), (0.02, 1.0)],
    ids=["both zero", "equal", "limit below the default check share", "apart"],
)
def test_check_share_up_to_the_folding_limit_is_accepted(check: float, limit: float) -> None:
    settings = DenseRegistrationConfig(folding_check=check, folding_limit=limit)

    assert (settings.folding_check, settings.folding_limit) == (check, limit)
    assert DenseRegistrationConfig.model_validate(settings.model_dump()) == settings


def test_application_config_carries_the_settings_through_a_file(tmp_path: Path) -> None:
    config = BelljarConfig(
        dense_registration=DenseRegistrationConfig(exact=True, control_grids=(5, 9))
    )

    config.save(tmp_path / "config.json")
    loaded = BelljarConfig.load(tmp_path / "config.json")

    assert loaded.dense_registration == config.dense_registration
    assert loaded.dense_registration.control_grids == (5, 9)
    assert BelljarConfig().dense_registration == DenseRegistrationConfig()
