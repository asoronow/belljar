"""The mutual-information polish on a section bent away from its atlas slice."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import SimpleITK as sitk

from belljar.registration.labels import dense_map
from belljar.registration.polish import polish_transform
from tests import registration_synthetic as synthetic

if TYPE_CHECKING:
    from numpy.typing import NDArray

SAMPLING = (0.3, 0.3)


@pytest.fixture(scope="module")
def pair() -> synthetic.SyntheticPair:
    return synthetic.synthetic_pair()


@pytest.fixture(scope="module")
def affine() -> sitk.AffineTransform:
    """The affine part of the known map, which leaves the bend for the polish."""
    matrix, translation = synthetic.affine_parameters()
    transform = sitk.AffineTransform(2)
    transform.SetMatrix(matrix)
    transform.SetTranslation(translation)
    return transform


@pytest.fixture(scope="module")
def correction(pair: synthetic.SyntheticPair, affine: sitk.AffineTransform) -> sitk.Transform:
    return _polish(pair, affine)


def _polish(
    pair: synthetic.SyntheticPair, initial: sitk.Transform, *, threads: int = 1
) -> sitk.Transform:
    return polish_transform(
        pair.tissue,
        pair.atlas,
        pair.mask,
        pair.atlas_labels > 0,
        initial,
        sampling=SAMPLING,
        threads=threads,
    )


def _landmark_error(pair: synthetic.SyntheticPair, transform: sitk.Transform) -> NDArray:
    rows, columns = synthetic.landmarks(pair.mask)
    found = dense_map(transform, pair.mask.shape)[rows, columns]
    return np.linalg.norm(found - pair.atlas_positions[rows, columns], axis=-1)


def _after(initial: sitk.Transform, correction: sitk.Transform) -> sitk.CompositeTransform:
    """Section point -> atlas point: the correction first, then the initial transform."""
    composite = sitk.CompositeTransform(2)
    composite.AddTransform(initial)
    composite.AddTransform(correction)
    return composite


def test_polish_takes_out_a_bend_the_affine_leaves(
    pair: synthetic.SyntheticPair, affine: sitk.AffineTransform, correction: sitk.Transform
) -> None:
    before = _landmark_error(pair, affine)
    after = _landmark_error(pair, _after(affine, correction))
    assert before.mean() > 4.0
    assert after.mean() < 1.0


def test_correction_is_a_b_spline_over_the_section(
    pair: synthetic.SyntheticPair, correction: sitk.Transform
) -> None:
    assert correction.GetTransformEnum() == sitk.sitkBSplineTransform
    assert correction.GetDimension() == 2
    rows, columns = np.mgrid[0 : pair.mask.shape[0], 0 : pair.mask.shape[1]]
    moved = np.linalg.norm(
        dense_map(correction, pair.mask.shape) - np.stack([columns, rows], axis=-1), axis=-1
    )
    # A correction in section pixels is the bend in atlas pixels over the stretch.
    assert 5.0 < moved[pair.mask].max() < 20.0


def test_one_thread_gives_the_same_correction_every_time(
    pair: synthetic.SyntheticPair, affine: sitk.AffineTransform, correction: sitk.Transform
) -> None:
    again = _polish(pair, affine)

    assert again.GetParameters() == correction.GetParameters()


def test_initial_transform_is_left_as_it_was(
    pair: synthetic.SyntheticPair, affine: sitk.AffineTransform
) -> None:
    before = affine.GetParameters()

    _polish(pair, affine)

    assert affine.GetParameters() == before


def test_process_wide_thread_count_is_left_alone(
    pair: synthetic.SyntheticPair, affine: sitk.AffineTransform
) -> None:
    before = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()

    _polish(pair, affine, threads=before + 1)

    assert sitk.ProcessObject.GetGlobalDefaultNumberOfThreads() == before


def test_sampling_must_name_every_level(
    pair: synthetic.SyntheticPair, affine: sitk.AffineTransform
) -> None:
    with pytest.raises(ValueError, match="one sampling share per level, got 2 for 3 levels"):
        polish_transform(
            pair.tissue,
            pair.atlas,
            pair.mask,
            pair.atlas_labels > 0,
            affine,
            sampling=SAMPLING,
            threads=1,
            levels=3,
        )
