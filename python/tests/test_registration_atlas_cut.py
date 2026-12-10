"""The pieces of the atlas cut, each on masks and labels built by hand."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest
import SimpleITK as sitk

from belljar.registration.atlas_cut import (
    Candidate,
    CutLengths,
    locate_cut,
    pick_candidate,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    BoolImage = NDArray[np.bool_]

SHAPE = (200, 240)
CORTEX, STRIATUM, VENTRICLE, CANAL = 315, 484682520, 73, 164
VENTRICLE_IDS = np.array([VENTRICLE, 81, CANAL])

SECTION = (slice(40, 160), slice(50, 190))
TEAR = (slice(40, 160), slice(110, 122))

BRIGHT, DARK = 200, 20

LENGTHS = CutLengths.for_pixel(10.0)


def _box(rows: slice, columns: slice, shape: tuple[int, int] = SHAPE) -> BoolImage:
    mask = np.zeros(shape, bool)
    mask[rows, columns] = True
    return mask


def _labelled(mask: BoolImage, label_id: int = CORTEX) -> NDArray[np.uint32]:
    return np.where(mask, label_id, 0).astype(np.uint32)


def _widest_px(mask: BoolImage) -> float:
    """Diameter of the largest disc that fits inside the mask."""
    padded = np.pad(mask.astype(np.uint8), 1)
    return 2 * float(cv2.distanceTransform(padded, cv2.DIST_L2, 5).max()) - 1


@pytest.fixture
def section() -> BoolImage:
    return _box(*SECTION)


@pytest.fixture
def tear() -> BoolImage:
    return _box(*TEAR)


class TestLocateCut:
    def test_torn_pixels_become_a_thin_cut_where_they_land_in_the_atlas(
        self, section: BoolImage, tear: BoolImage
    ) -> None:
        atlas_labels = _labelled(section)
        atlas = np.where(section, BRIGHT, 0).astype(np.uint8)
        atlas[:, 119] = DARK
        shift = sitk.TranslationTransform(2, (4.0, 0.0))

        cut = locate_cut(tear, shift, atlas, atlas_labels, VENTRICLE_IDS, LENGTHS)

        landed = _box(slice(40, 160), slice(114, 126))
        assert cut.any()
        assert not (cut & ~landed).any()
        assert _widest_px(cut) <= LENGTHS.width
        rows = np.flatnonzero(cut.any(axis=1))
        assert rows.min() <= 40 + 12 and rows.max() >= 160 - 12
        assert cut[60:140, 119].all()


class TestPickCandidate:
    MARGIN = 0.005

    @staticmethod
    def _pick(
        fit_first: float,
        kept: tuple[float, float | None],
        refit: tuple[float, float | None],
        margin: float = MARGIN,
    ) -> Candidate:
        """Choose between cut candidates given as (fit, brightness explained)."""
        return pick_candidate(
            fit_first=fit_first,
            fit_cut=kept[0],
            fit_cut_refit=refit[0],
            explained_cut=kept[1],
            explained_cut_refit=refit[1],
            margin=margin,
        )

    def test_candidate_that_explains_more_wins_though_the_other_fits_better(self) -> None:
        assert self._pick(0.93, (0.97, 0.48), (0.99, 0.38)) is Candidate.CUT
        assert self._pick(0.93, (0.99, 0.38), (0.97, 0.48)) is Candidate.CUT_REFIT
