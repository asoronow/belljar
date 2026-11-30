"""Section isolation with the real model must reproduce the masks recorded in the fixtures.

The fixtures hold, for three sections, the outline, hull, tissue and gap masks
of a reference run. These tests need the fixture folder and the model weights,
and are skipped without either.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

from belljar.registration.sam import load_sam_predictor
from belljar.registration.section_mask import isolate_section
from tests import registration_fixtures as fixtures

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from belljar.registration.section_mask import PointPromptPredictor

pytestmark = pytest.mark.slow

EXACT_STEMS = ("281", "R219_s010", "R309_s004")
MASK_NAMES = ("outline", "hull", "tissue", "gaps")
SAM_WEIGHTS = Path.home() / ".belljar" / "models" / "sam_vit_b.pth"

# With the torch build that recorded the fixtures (2.14.1, Apple GPU) every mask comes back bit
# for bit. Other builds round the model's output differently: torch 2.10.0 moves one outline pixel
# of 553,858 on R219_s010 on the Apple GPU, and one more of 1,116,754 on R309_s004 on the CPU.
# Hull, tissue and gaps were identical in every run measured.
MIN_MASK_IOU = 0.995


@pytest.fixture(scope="module")
def manifest() -> fixtures.RegistrationManifest:
    try:
        return fixtures.load_manifest()
    except FileNotFoundError as missing:
        pytest.skip(str(missing))


@pytest.fixture(scope="module")
def predictor() -> PointPromptPredictor:
    try:
        return load_sam_predictor(SAM_WEIGHTS)
    except FileNotFoundError as missing:
        pytest.skip(str(missing))


def _recorded_stages(stem: str) -> dict[str, NDArray]:
    path = fixtures.registration_fixtures_dir() / "exact" / f"{stem}_stages.npz"
    if not path.is_file():
        pytest.skip(f"registration fixture file not found: {path}")
    with np.load(path) as arrays:
        return {name: arrays[name] for name in (*MASK_NAMES, "rebuilt")}


def _iou(a: NDArray[np.bool_], b: NDArray[np.bool_]) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


@pytest.mark.parametrize("stem", EXACT_STEMS)
def test_recorded_section_masks_are_reproduced(
    stem: str, manifest: fixtures.RegistrationManifest, predictor: PointPromptPredictor
) -> None:
    recorded = _recorded_stages(stem)
    section = fixtures.load_section(manifest.exact[stem].section, manifest)

    masks = isolate_section(section.tissue, section.labels > 0, predictor)

    assert masks.rebuilt == bool(recorded["rebuilt"])
    for name in MASK_NAMES:
        assert recorded[name].any(), name
        assert _iou(getattr(masks, name), recorded[name]) >= MIN_MASK_IOU, name
