"""Dense registration of a synthetic section, with a stand-in for the feature model."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from belljar.config import DenseRegistrationConfig
from belljar.registration.dense import (
    DenseResult,
    Prepared,
    SectionInput,
    prepare,
    prepare_section,
    register_dense,
)
from belljar.registration.labels import (
    dense_map,
    sample_labels,
)
from tests import registration_synthetic as synthetic

if TYPE_CHECKING:
    import SimpleITK as sitk
    from numpy.typing import NDArray


COMPONENTS = 6
ORACLE_PX = 2.0


def _settings(**changes: Any) -> DenseRegistrationConfig:
    return DenseRegistrationConfig(feature_components=COMPONENTS, exact=True, **changes)


def _landmark_error(pair: synthetic.SyntheticPair, transform: sitk.Transform) -> NDArray:
    """Distance in atlas pixels between where landmarks are sent and where they came from."""
    rows, columns = synthetic.landmarks(pair.mask)
    found = dense_map(transform, pair.mask.shape)[rows, columns]
    return np.linalg.norm(found - pair.atlas_positions[rows, columns], axis=-1)


@pytest.fixture(scope="module")
def pair() -> synthetic.SyntheticPair:
    return synthetic.synthetic_pair()


@pytest.fixture(scope="module")
def section(pair: synthetic.SyntheticPair) -> SectionInput:
    return prepare_section(pair.tissue, pair.mask, synthetic.derivative_features, _settings())


@pytest.fixture(scope="module")
def prepared(pair: synthetic.SyntheticPair, section: SectionInput) -> Prepared:
    return prepare(
        section, pair.atlas, pair.atlas_labels, synthetic.derivative_features, _settings()
    )


@pytest.fixture(scope="module")
def full(prepared: Prepared) -> DenseResult:
    return register_dense(prepared, _settings())


class TestOracle:
    def test_known_deformation_is_recovered_to_under_two_atlas_pixels(
        self, pair: synthetic.SyntheticPair, full: DenseResult
    ) -> None:
        error = _landmark_error(pair, full.transform)

        assert len(error) > 50
        assert error.mean() < ORACLE_PX

    def test_labels_land_on_the_regions_they_were_cut_from(
        self, pair: synthetic.SyntheticPair, full: DenseResult
    ) -> None:
        truth = sample_labels(pair.atlas_labels, pair.atlas_positions)

        assert full.labels.shape == pair.tissue.shape
        assert full.labels.dtype == np.uint32
        assert set(np.unique(full.labels)) <= set(np.unique(pair.atlas_labels))
        assert (full.labels == truth)[pair.mask].mean() > 0.97
