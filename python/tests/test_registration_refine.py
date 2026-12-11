"""The refinement as a whole: corrected maps, and the refiner an alignment is handed."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest

from belljar.atlas.structure_groups import StructureGroups
from belljar.config import RefinementConfig
from belljar.registration.refine import SectionRefiner
from tests import registration_synthetic as synthetic

if TYPE_CHECKING:
    from numpy.typing import NDArray

ELSEWHERE = 7
NO_CORTEX = StructureGroups.from_structure_map({ELSEWHERE: {"name": "root", "id_path": "997"}})
QUICK = RefinementConfig(
    tile_iterations=30, tile_long_side=160, tile_feature_components=6, laminar_iterations=5
)


def _texture(shape: tuple[int, int], seed: int) -> NDArray[np.uint8]:
    noise = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
    smooth = cv2.GaussianBlur(noise, (0, 0), 4.0)
    smooth = (smooth - smooth.min()) / (smooth.max() - smooth.min())
    return (40 + 200 * smooth).astype(np.uint8)


def _identity_map(shape: tuple[int, int]) -> NDArray[np.float32]:
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    return np.stack([x, y], axis=-1)


class TestRefineMap:
    @pytest.fixture(scope="class")
    def atlas(self) -> NDArray[np.uint8]:
        return _texture((240, 320), seed=5)

    def test_map_that_is_off_by_a_shift_is_brought_back(self, atlas: NDArray[np.uint8]) -> None:
        # The section is the atlas itself, so the true map sends every pixel to itself.
        true_map = _identity_map(atlas.shape)
        off = true_map + np.array([2.5, -2.0], np.float32)
        labels = np.full(atlas.shape, ELSEWHERE, np.uint32)
        refiner = SectionRefiner(synthetic.derivative_features, NO_CORTEX, QUICK)

        refined = refiner.refine_map(atlas, atlas, labels, off, np.ones(atlas.shape, bool))

        inside = (slice(30, -30), slice(30, -30))
        error_before = np.linalg.norm(off - true_map, axis=-1)[inside]
        error_after = np.linalg.norm(refined - true_map, axis=-1)[inside]
        assert refined.shape == off.shape
        assert refined.dtype == np.float32
        assert np.median(error_before) == pytest.approx(3.2, abs=0.01)
        assert np.median(error_after) < 0.6
        assert np.percentile(error_after, 95) < 1.5
