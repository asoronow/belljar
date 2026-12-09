"""The DeMBA atlases of BrainGlobe as they lie on this machine.

These tests read the atlases of the young age ranges from BrainGlobe's own
directory and are skipped for an atlas that is not complete there. Nothing is
downloaded and nothing is written.
"""

from __future__ import annotations

import numpy as np
import pytest

from belljar.atlas.brainglobe_files import local_atlas
from belljar.atlas.provider import AtlasProvider
from belljar.config import ADULT, AGE_RANGE_ATLASES, PAINTED_REFERENCE

pytestmark = pytest.mark.slow

MAIN_OLFACTORY_BULB = 507
CEREBELLUM = 512
ISOCORTEX = 315
HYPOTHALAMUS = 1097

# BrainGlobe's value for the hemisphere it calls the right one.
RIGHT = 2


@pytest.fixture(
    scope="module",
    params=[atlas.atlas_name for age, atlas in AGE_RANGE_ATLASES.items() if age != ADULT],
)
def provider(request: pytest.FixtureRequest) -> AtlasProvider:
    name: str = request.param
    if not local_atlas(name).ready:
        pytest.skip(f"the atlas {name} is not in BrainGlobe's directory")
    atlas = AtlasProvider(name, reference_name=PAINTED_REFERENCE)
    atlas.prepare(fetch=False)
    return atlas


def _centre(provider: AtlasProvider, structure_id: int) -> tuple[float, float, float]:
    """Mean voxel of a structure and all its parts, on every fourth voxel of the annotation."""
    ids = [
        own
        for own, entry in provider.structure_map.items()
        if str(structure_id) in str(entry["id_path"]).split("/")
    ]
    coarse = provider.annotation[::4, ::4, ::4]
    planes, rows, columns = np.nonzero(np.isin(coarse, ids))
    assert planes.size > 0
    return float(planes.mean()) * 4, float(rows.mean()) * 4, float(columns.mean()) * 4


def test_axes_run_from_the_front_down_and_across_as_brainglobe_states(
    provider: AtlasProvider,
) -> None:
    metadata = provider.atlas.metadata

    assert metadata["orientation"] == "asr"
    assert tuple(metadata["shape"]) == provider.shape
    assert provider.resolution == (20.0, 20.0, 20.0)
    assert _centre(provider, MAIN_OLFACTORY_BULB)[0] < _centre(provider, CEREBELLUM)[0]
    assert _centre(provider, ISOCORTEX)[1] < _centre(provider, HYPOTHALAMUS)[1]


def test_cortex_is_centred_within_a_few_voxels_of_the_middle_column(
    provider: AtlasProvider,
) -> None:
    columns = provider.shape[2]

    # The metadata calls the atlas symmetric, which is how BrainGlobe comes to split it down
    # the middle column. The annotation is not a mirror image of itself, and its midline lies
    # up to a few voxels off that column.
    assert provider.atlas.metadata["symmetric"] is True
    assert abs(_centre(provider, ISOCORTEX)[2] - (columns - 1) / 2) < 8
    assert provider.hemisphere_annotation("L").shape[2] == columns // 2


def test_half_taken_as_one_hemisphere_is_the_one_brainglobe_calls_right(
    provider: AtlasProvider,
) -> None:
    columns = provider.shape[2]
    hemispheres = provider.atlas.hemispheres

    assert (hemispheres[:, :, : columns // 2] == RIGHT).all()
    assert (hemispheres[:, :, columns // 2 :] != RIGHT).all()
