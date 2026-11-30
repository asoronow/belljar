"""Settings of the atlas cut."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from belljar.config import AtlasCutConfig, BelljarConfig
from belljar.registration import atlas_cut

if TYPE_CHECKING:
    from pathlib import Path


def test_defaults() -> None:
    assert AtlasCutConfig().model_dump() == {
        "enabled": True,
        "min_damage": 0.02,
        "fit_margin": 0.005,
    }


def test_defaults_are_the_defaults_of_the_functions_they_configure() -> None:
    settings = AtlasCutConfig()

    assert settings.min_damage == atlas_cut.MIN_DAMAGE
    assert settings.fit_margin == atlas_cut.FIT_MARGIN


@pytest.mark.parametrize(
    "values",
    [
        {"min_damage": -0.01},
        {"min_damage": 1.5},
        {"fit_margin": -0.001},
        {"fit_margin": 1.5},
        {"min_damge": 0.02},
    ],
    ids=lambda values: "{}={}".format(*next(iter(values.items()))),
)
def test_unusable_settings_are_refused(values: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        AtlasCutConfig(**values)


def test_application_config_carries_the_settings_through_a_file(tmp_path: Path) -> None:
    config = BelljarConfig(atlas_cut=AtlasCutConfig(enabled=False, min_damage=0.05))

    config.save(tmp_path / "config.json")
    loaded = BelljarConfig.load(tmp_path / "config.json")

    assert loaded.atlas_cut == config.atlas_cut
    assert loaded.atlas_cut.min_damage == 0.05
    assert BelljarConfig().atlas_cut == AtlasCutConfig()
