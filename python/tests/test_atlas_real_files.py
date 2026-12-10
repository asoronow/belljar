"""The real atlas files through the provider.

These tests need ``annotation_10.nrrd`` and ``averaged_nissl_10.nrrd`` in
``~/.belljar/nrrd`` and are skipped without them. The files are only read:
they are linked into a home directory made for the test run, where the
manifest and the six gigabytes of decoded volumes are written.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from belljar.atlas.file_provider import FileAtlasProvider
from belljar.config import BelljarConfig
from belljar.types import ADULT_POSITION_ATLAS

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.slow

SHAPE = (1320, 800, 1140)

# Voxels of the left hemisphere, each with the id the 2022 annotation gives it and a part of
# the structure's name. The hippocampal strata and the layers of the main olfactory bulb are
# labelled in the 2022 release and merged into their parents in the 2017 one.
KNOWN_VOXELS = [
    ((702, 100, 400), 312782562, "Anterior area, layer 5"),
    ((702, 400, 285), 6, "internal capsule"),
    ((702, 194, 405), 415, "Field CA1, stratum radiatum"),
    ((702, 173, 751), 399, "Field CA1, stratum oriens"),
    ((660, 220, 330), 484682516, "corpus callosum, body"),
    ((120, 389, 443), 220, "Main olfactory bulb, granule layer"),
    ((120, 419, 506), 236, "Main olfactory bulb, mitral layer"),
    ((0, 0, 0), 0, "Lost in Warp"),
]


@pytest.fixture(scope="module")
def provider(real_atlas_home: Path) -> FileAtlasProvider:
    return FileAtlasProvider(BelljarConfig(home_dir=real_atlas_home))


def test_volumes_have_the_grid_and_types_of_the_atlas(provider: FileAtlasProvider) -> None:
    assert provider.shape == SHAPE
    assert provider.ap_range == (0, 1319)
    assert provider.annotation.shape == provider.reference.shape == SHAPE
    assert provider.annotation.dtype == np.uint32
    assert provider.reference.dtype == np.uint8
    assert isinstance(provider.annotation, np.memmap)
    assert isinstance(provider.reference, np.memmap)

    left_reference, left_annotation = provider.get_hemisphere("L")
    assert left_reference.shape == left_annotation.shape == (1320, 800, 570)


def test_adult_positions_name_the_planes_the_brain_of_the_annotation_lies_between(
    provider: FileAtlasProvider,
) -> None:
    assert provider.positions == ADULT_POSITION_ATLAS
    assert provider.labelled_planes == (1, 1319)
    assert not provider.annotation[0].any()


@pytest.mark.parametrize(("voxel", "structure_id", "name"), KNOWN_VOXELS)
def test_known_voxels_carry_the_ids_of_the_2022_release(
    provider: FileAtlasProvider, voxel: tuple[int, int, int], structure_id: int, name: str
) -> None:
    assert int(provider.annotation[voxel]) == structure_id
    assert provider.structure_map[structure_id]["name"] == name
