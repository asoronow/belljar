"""The laminar step of the refinement on a flat synthetic cortex with layers of known depth.

The cortex is a slab: rows of empty slide, layer 1, four more layers and
white matter, each of its own brightness. A section is made from the atlas
image by reading it at a known shift along depth that is zero at both
surfaces of the cortex.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest

from belljar.config import RefinementConfig
from belljar.registration.refine_laminar import laminar_residual

if TYPE_CHECKING:
    from numpy.typing import NDArray

SHAPE = (260, 360)
LAYER_1, LAYER_2_3, LAYER_4, LAYER_5, LAYER_6, WHITE_MATTER = 11, 12, 13, 14, 15, 20
ROWS = {
    0: (0, 30),
    LAYER_1: (30, 50),
    LAYER_2_3: (50, 90),
    LAYER_4: (90, 110),
    LAYER_5: (110, 140),
    LAYER_6: (140, 170),
    WHITE_MATTER: (170, 260),
}
BRIGHTNESS = {
    0: 0,
    LAYER_1: 60,
    LAYER_2_3: 150,
    LAYER_4: 200,
    LAYER_5: 120,
    LAYER_6: 170,
    WHITE_MATTER: 70,
}
IDS: dict[str, Any] = {
    "isocortex_ids": np.array([LAYER_1, LAYER_2_3, LAYER_4, LAYER_5, LAYER_6]),
    "layer_1_ids": np.array([LAYER_1]),
    "layer_6_ids": np.array([LAYER_6]),
}

LAST_LAYER_1_ROW = ROWS[LAYER_1][1] - 1
FIRST_WHITE_MATTER_ROW = ROWS[WHITE_MATTER][0]
# From the last row of layer 1 to the first row of white matter.
THICKNESS = FIRST_WHITE_MATTER_ROW - LAST_LAYER_1_ROW
# Well inside the cortex: away from both surfaces and from the image sides.
CORE = (slice(60, 160), slice(30, 330))

SHIFT_PX = 5.0
EVERYWHERE = np.ones(SHAPE, bool)
SETTINGS = RefinementConfig(laminar_iterations=40)


def _slab() -> tuple[NDArray[np.uint8], NDArray[np.uint32]]:
    labels = np.zeros(SHAPE, np.uint32)
    grey = np.zeros(SHAPE, np.float32)
    for label_id, (first, stop) in ROWS.items():
        labels[first:stop] = label_id
        grey[first:stop] = BRIGHTNESS[label_id]
    return np.clip(cv2.GaussianBlur(grey, (0, 0), 2.0), 0, 255).astype(np.uint8), labels


def _depth_shift(amplitude: NDArray[np.float32]) -> NDArray[np.float32]:
    """A shift in pixels along depth, largest in the middle of the cortex and zero at its ends."""
    rows = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]][0]
    depth = np.clip((rows - LAST_LAYER_1_ROW) / THICKNESS, 0, 1)
    return (amplitude * np.sin(np.pi * depth)).astype(np.float32)


def _read_deeper(image: NDArray[np.uint8], shift: NDArray[np.float32]) -> NDArray[np.uint8]:
    """The image whose pixel shows what ``image`` shows ``shift`` pixels further down."""
    y, x = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]].astype(np.float32)
    return cv2.remap(image, x, y + shift, cv2.INTER_LINEAR)


@pytest.fixture(scope="module")
def atlas() -> NDArray[np.uint8]:
    return _slab()[0]


@pytest.fixture(scope="module")
def labels() -> NDArray[np.uint32]:
    return _slab()[1]


@pytest.fixture(scope="module")
def uniform_shift() -> NDArray[np.float32]:
    return _depth_shift(np.full(SHAPE, SHIFT_PX, np.float32))


@pytest.fixture(scope="module")
def residual(
    atlas: NDArray[np.uint8], labels: NDArray[np.uint32], uniform_shift: NDArray[np.float32]
) -> NDArray[np.float32]:
    tissue = _read_deeper(atlas, uniform_shift)
    return laminar_residual(tissue, atlas, labels, EVERYWHERE, settings=SETTINGS, **IDS)


class TestLaminarResidual:
    def test_known_depth_shift_is_recovered(
        self, residual: NDArray[np.float32], uniform_shift: NDArray[np.float32]
    ) -> None:
        error = np.abs(residual[..., 1] - uniform_shift)[CORE]

        assert uniform_shift[CORE].max() == pytest.approx(SHIFT_PX, abs=0.01)
        assert error.max() < 1.0
        assert error.mean() < 0.4
