"""Section isolation with the real model must reproduce the masks recorded in the fixtures.

The fixtures hold, for three sections, the outline, hull, tissue and gap masks
of a reference run. These tests need the fixture folder, the model weights and
the model library, and are skipped without any of them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from belljar.registration.section_mask import isolate_section
from tests import registration_fixtures as fixtures
from tests import registration_recorded as recorded_runs
from tests.registration_recorded import EXACT_STEMS

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from belljar.registration.section_mask import PointPromptPredictor

pytestmark = pytest.mark.slow

EXACT_MASK_NAMES = ("hull", "tissue", "gaps")
# Torch builds round the model's output differently, so the outline may differ by a few pixels.
MAX_OUTLINE_DIFFERENCE_PX = 8


@pytest.fixture(scope="module")
def manifest() -> fixtures.RegistrationManifest:
    return recorded_runs.manifest()


@pytest.fixture(scope="module")
def predictor() -> PointPromptPredictor:
    return recorded_runs.sam_predictor()


def _recorded_stages(stem: str) -> dict[str, NDArray]:
    with np.load(recorded_runs.recorded_file(stem, "stages.npz")) as arrays:
        return {name: arrays[name] for name in ("outline", *EXACT_MASK_NAMES, "rebuilt")}


@pytest.mark.parametrize("stem", EXACT_STEMS)
def test_recorded_section_masks_are_reproduced(
    stem: str, manifest: fixtures.RegistrationManifest, predictor: PointPromptPredictor
) -> None:
    recorded = _recorded_stages(stem)
    section = fixtures.load_section(manifest.exact[stem].section, manifest)

    masks = isolate_section(section.tissue, section.labels > 0, predictor)

    assert masks.rebuilt == bool(recorded["rebuilt"])
    assert recorded["outline"].any()
    assert (masks.outline != recorded["outline"]).sum() <= MAX_OUTLINE_DIFFERENCE_PX
    for name in EXACT_MASK_NAMES:
        assert recorded[name].any(), name
        np.testing.assert_array_equal(getattr(masks, name), recorded[name], err_msg=name)
