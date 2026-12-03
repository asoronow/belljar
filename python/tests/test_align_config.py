"""Settings of how the align step runs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from belljar.config import AlignConfig, BelljarConfig

if TYPE_CHECKING:
    from pathlib import Path


def test_defaults() -> None:
    assert AlignConfig().model_dump() == {
        "fetch_weights": True,
        "classical_fallback": True,
        "torch_threads": 4,
    }


@pytest.mark.parametrize(
    "values",
    [
        {"torch_threads": 0},
        {"torch_threads": -2},
        {"fetch_wieghts": False},
        {"classical_fallbak": False},
    ],
    ids=lambda values: "{}={}".format(*next(iter(values.items()))),
)
def test_unusable_settings_are_refused(values: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        AlignConfig(**values)


def test_application_config_carries_the_settings_through_a_file(tmp_path: Path) -> None:
    config = BelljarConfig(
        align=AlignConfig(fetch_weights=False, classical_fallback=False, torch_threads=2)
    )

    config.save(tmp_path / "config.json")
    loaded = BelljarConfig.load(tmp_path / "config.json")

    assert loaded.align == config.align
    assert loaded.align.fetch_weights is False
    assert loaded.align.classical_fallback is False
    assert BelljarConfig().align == AlignConfig()
