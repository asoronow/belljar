"""The credits of the desktop shell against what the registries state.

The shell shows its credits from ``shell/credits.json``, which is written by
hand. Every atlas file and every weight file the registries know must be
credited there, with the licence its registration states.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from belljar.atlas.files import ATLAS_FILES
from belljar.registration.weights import REGISTRATION_WEIGHTS

CREDITS = Path(__file__).parents[2] / "shell" / "credits.json"
NOT_RECORDED = "not recorded"


def _credited() -> dict[str, dict[str, Any]]:
    data = json.loads(CREDITS.read_text(encoding="utf-8"))["data"]
    return {entry["id"]: entry for entry in data}


def _letters(text: str) -> str:
    """The letters and digits of a licence, so "CC-BY-4.0" and "CC BY 4.0" read the same."""
    return "".join(character for character in text.lower() if character.isalnum())


@pytest.mark.parametrize("registered", ATLAS_FILES, ids=lambda registered: registered.name)
def test_every_atlas_file_is_credited(registered: Any) -> None:
    entry = _credited().get(registered.name)

    assert entry is not None, f"{registered.name} has no entry in {CREDITS}"
    assert entry["kind"] == "atlas"
    assert entry["title"] == registered.title


@pytest.mark.parametrize("registered", REGISTRATION_WEIGHTS, ids=lambda registered: registered.name)
def test_every_weight_file_is_credited(registered: Any) -> None:
    entry = _credited().get(registered.name)

    assert entry is not None, f"{registered.name} has no entry in {CREDITS}"
    assert entry["kind"] == "model"
    assert entry["title"] == registered.title


@pytest.mark.parametrize(
    "registered", (*ATLAS_FILES, *REGISTRATION_WEIGHTS), ids=lambda registered: registered.name
)
def test_a_credit_states_the_licence_of_its_registration(registered: Any) -> None:
    entry = _credited()[registered.name]

    if registered.licence == NOT_RECORDED:
        assert entry["licence"] is None
        assert entry["source"] is None
    else:
        assert entry["licence"] is not None
        assert _letters(registered.licence) in _letters(entry["licence"])
