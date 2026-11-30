"""The outline affine on masks related by a known affine transform."""

from __future__ import annotations

import numpy as np
import pytest
import SimpleITK as sitk

from belljar.registration.labels import dense_map
from belljar.registration.outline import outline_affine
from tests import registration_synthetic as synthetic


@pytest.fixture(scope="module")
def pair() -> synthetic.SyntheticPair:
    return synthetic.synthetic_pair(bend=False)


def test_known_affine_is_recovered_from_the_two_masks(pair: synthetic.SyntheticPair) -> None:
    transform = outline_affine(pair.mask, pair.atlas_labels > 0, threads=1)

    rows, columns = synthetic.landmarks(pair.mask)
    found = dense_map(transform, pair.mask.shape)[rows, columns]
    error = np.linalg.norm(found - pair.atlas_positions[rows, columns], axis=-1)
    assert len(rows) > 50
    assert error.mean() < 1.0
    matrix, _ = synthetic.affine_parameters()
    np.testing.assert_allclose(transform.GetMatrix(), matrix, atol=0.02)


def test_a_mask_fitted_to_itself_stays_where_it_is(pair: synthetic.SyntheticPair) -> None:
    transform = outline_affine(pair.mask, pair.mask, threads=1)

    np.testing.assert_allclose(transform.GetMatrix(), (1, 0, 0, 1), atol=1e-3)
    np.testing.assert_allclose(transform.GetTranslation(), (0, 0), atol=0.05)


def test_rectangles_are_laid_edge_on_edge() -> None:
    tissue_mask = np.zeros((300, 400), bool)
    tissue_mask[100:260, 150:350] = True
    atlas_mask = np.zeros((100, 120), bool)
    atlas_mask[10:50, 20:70] = True

    transform = outline_affine(tissue_mask, atlas_mask, threads=1)

    # A pixel covers half a pixel either side of its centre, so the rectangles' left edges are
    # at 149.5 and 19.5, and their top edges at 99.5 and 9.5.
    np.testing.assert_allclose(transform.GetMatrix(), (0.25, 0, 0, 0.25), atol=2e-3)
    np.testing.assert_allclose(transform.TransformPoint((149.5, 99.5)), (19.5, 9.5), atol=0.2)


def test_one_thread_gives_the_same_transform_every_time(pair: synthetic.SyntheticPair) -> None:
    one = outline_affine(pair.mask, pair.atlas_labels > 0, threads=1)
    two = outline_affine(pair.mask, pair.atlas_labels > 0, threads=1)

    assert one.GetParameters() == two.GetParameters()


def test_process_wide_thread_count_is_left_alone(pair: synthetic.SyntheticPair) -> None:
    before = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()

    outline_affine(pair.mask, pair.atlas_labels > 0, threads=before + 1)

    assert sitk.ProcessObject.GetGlobalDefaultNumberOfThreads() == before


def test_one_thread_does_not_depend_on_the_process_wide_thread_count(
    pair: synthetic.SyntheticPair,
) -> None:
    before = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    try:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
        alone = outline_affine(pair.mask, pair.atlas_labels > 0, threads=1)
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
        among_three = outline_affine(pair.mask, pair.atlas_labels > 0, threads=1)
    finally:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(before)

    assert alone.GetParameters() == among_three.GetParameters()


@pytest.mark.parametrize("empty", ["tissue", "atlas"])
def test_empty_mask_is_refused(pair: synthetic.SyntheticPair, empty: str) -> None:
    masks = {"tissue": pair.mask, "atlas": pair.atlas_labels > 0}
    masks[empty] = np.zeros_like(masks[empty])

    with pytest.raises(ValueError, match=f"the {empty} mask is empty"):
        outline_affine(masks["tissue"], masks["atlas"], threads=1)


def test_mask_that_is_not_an_image_is_refused(pair: synthetic.SyntheticPair) -> None:
    with pytest.raises(ValueError, match="tissue mask must be a 2-D image"):
        outline_affine(np.ones((4, 4, 3), bool), pair.atlas_labels > 0, threads=1)
