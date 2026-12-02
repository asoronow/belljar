"""Settings of the refinement."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from belljar.config import BelljarConfig, DenseRegistrationConfig, RefinementConfig

if TYPE_CHECKING:
    from pathlib import Path


def test_defaults() -> None:
    assert RefinementConfig().model_dump() == {
        "enabled": True,
        "tile_side_share": 0.34,
        "tile_overlap": 0.5,
        "tile_min_tissue_share": 0.05,
        "tile_long_side": 840,
        "tile_feature_components": 24,
        "tile_control_grids": (5, 9),
        "tile_iterations": 100,
        "tile_learning_rate": 0.01,
        "tile_bending_weight": 0.2,
        "tile_outline_weight": 4.0,
        "tile_smoothing_sigma": 8.0,
        "cortex_growth_px": 25,
        "cortex_fade_sigma": 6.0,
        "laminar_working_side": 512,
        "laminar_depth_knots": 10,
        "laminar_grid": 13,
        "laminar_iterations": 100,
        "laminar_learning_rate": 0.05,
        "laminar_max_shift": 0.15,
        "laminar_window_share": 0.5,
        "laminar_along_cortex_weight": 3.0,
        "laminar_along_depth_weight": 1.0,
        "laminar_inversion_weight": 100.0,
    }


def test_a_tile_is_fitted_as_stiffly_and_as_bound_to_the_outline_as_the_whole_section() -> None:
    tiles, whole = RefinementConfig(), DenseRegistrationConfig()

    assert tiles.tile_bending_weight == whole.bending_weight
    assert tiles.tile_outline_weight == whole.outline_weight
    assert tiles.tile_learning_rate == whole.field_learning_rate
    assert tiles.tile_feature_components == whole.feature_components


@pytest.mark.parametrize(
    "values",
    [
        {"tile_side_share": 0.0},
        {"tile_side_share": 1.2},
        {"tile_overlap": -0.1},
        {"tile_overlap": 0.91},
        {"tile_overlap": 1.0},
        {"tile_min_tissue_share": 1.5},
        {"tile_long_side": 13},
        {"tile_feature_components": 0},
        {"tile_control_grids": ()},
        {"tile_control_grids": (1, 5)},
        {"tile_control_grids": (9, 5)},
        {"tile_control_grids": (5, 5)},
        {"tile_iterations": 0},
        {"tile_learning_rate": 0.0},
        {"tile_bending_weight": -0.1},
        {"tile_outline_weight": -1.0},
        {"tile_smoothing_sigma": -1.0},
        {"cortex_growth_px": 0},
        {"cortex_fade_sigma": 0.0},
        {"laminar_working_side": 8},
        {"laminar_depth_knots": 1},
        {"laminar_grid": 1},
        {"laminar_iterations": 0},
        {"laminar_learning_rate": 0.0},
        {"laminar_max_shift": 0.0},
        {"laminar_max_shift": 1.5},
        {"laminar_window_share": 0.0},
        {"laminar_along_cortex_weight": -1.0},
        {"laminar_along_depth_weight": -1.0},
        {"laminar_inversion_weight": -1.0},
        {"tile_overlp": 0.5},
    ],
    ids=lambda values: "{}={}".format(*next(iter(values.items()))),
)
def test_unusable_settings_are_refused(values: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RefinementConfig(**values)


def test_tiles_may_overlap_by_nine_tenths_and_no_more() -> None:
    assert RefinementConfig(tile_overlap=0.9).tile_overlap == 0.9
    with pytest.raises(ValidationError, match="tile_overlap"):
        RefinementConfig(tile_overlap=0.95)


def test_grids_that_do_not_get_finer_are_named() -> None:
    with pytest.raises(ValidationError, match="tile_control_grids must be strictly increasing"):
        RefinementConfig(tile_control_grids=(9, 5))


def test_application_config_carries_the_settings_through_a_file(tmp_path: Path) -> None:
    config = BelljarConfig(
        refinement=RefinementConfig(enabled=False, tile_control_grids=(3, 5, 9), laminar_grid=9)
    )

    config.save(tmp_path / "config.json")
    loaded = BelljarConfig.load(tmp_path / "config.json")

    assert loaded.refinement == config.refinement
    assert loaded.refinement.enabled is False
    assert loaded.refinement.tile_control_grids == (3, 5, 9)
    assert BelljarConfig().refinement == RefinementConfig()
