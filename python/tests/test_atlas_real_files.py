"""The real atlas files through the provider, and against the registration fixtures.

These tests need ``annotation_10.nrrd`` and ``averaged_nissl_10.nrrd`` in
``~/.belljar/nrrd`` and are skipped without them. The files are only read:
they are linked into a home directory made for the run, where the manifest
and the six gigabytes of decoded volumes are written, and the decoded volumes
are removed when the module is done.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

from belljar.atlas.file_provider import FileAtlasProvider
from belljar.atlas.files import ANNOTATION_2022, AVERAGED_NISSL
from belljar.atlas.intensity import rescale_slice
from belljar.config import BelljarConfig
from tests import registration_fixtures as fixtures

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.slow

SHAPE = (1320, 800, 1140)

# The slide around the brain is not zero in the averaged Nissl. It stays below this grey
# level, and the tissue above it.
NISSL_TISSUE_LEVEL = 12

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
def provider(tmp_path_factory: pytest.TempPathFactory) -> Iterator[FileAtlasProvider]:
    source = Path.home() / ".belljar" / "nrrd"
    files = (ANNOTATION_2022, AVERAGED_NISSL)
    missing = [file.file_name for file in files if not (source / file.file_name).is_file()]
    if missing:
        pytest.skip(f"atlas files not in {source}: {', '.join(missing)}")
    home = tmp_path_factory.mktemp("atlas_home")
    (home / "nrrd").mkdir()
    for file in files:
        (home / "nrrd" / file.file_name).symlink_to(source / file.file_name)
    config = BelljarConfig(home_dir=home)
    try:
        yield FileAtlasProvider(config)
    finally:
        shutil.rmtree(config.atlas_cache_dir, ignore_errors=True)


def _outline_overlap(annotation_plane: np.ndarray, nissl_plane: np.ndarray) -> float:
    labelled = annotation_plane > 0
    tissue = nissl_plane > NISSL_TISSUE_LEVEL
    return float((labelled & tissue).sum() / (labelled | tissue).sum())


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


@pytest.mark.parametrize(("voxel", "structure_id", "name"), KNOWN_VOXELS)
def test_known_voxels_carry_the_ids_of_the_2022_release(
    provider: FileAtlasProvider, voxel: tuple[int, int, int], structure_id: int, name: str
) -> None:
    assert int(provider.annotation[voxel]) == structure_id
    assert provider.structure_map[structure_id]["name"] == name


@pytest.mark.parametrize("plane", [120, 400, 702, 1000, 1250])
def test_every_id_of_a_plane_is_in_the_structure_map(
    provider: FileAtlasProvider, plane: int
) -> None:
    ids = np.unique(provider.annotation[plane])

    assert ids.size > 5
    assert [int(i) for i in ids if int(i) not in provider.structure_map] == []


@pytest.mark.parametrize("plane", [150, 300, 450, 600, 750, 900, 1050, 1200])
def test_annotation_and_nissl_show_the_same_brain_plane_for_plane(
    provider: FileAtlasProvider, plane: int
) -> None:
    annotation_plane = np.asarray(provider.annotation[plane])

    here = _outline_overlap(annotation_plane, provider.reference[plane])
    before = _outline_overlap(annotation_plane, provider.reference[plane - 30])
    after = _outline_overlap(annotation_plane, provider.reference[plane + 30])

    assert here > 0.95
    assert here > before + 0.01
    assert here > after + 0.01


def _sections_cut_straight() -> Iterator[fixtures.FixtureSection]:
    """The fixture sections whose atlas slice is a coronal plane of the whole left hemisphere.

    Each section's arrays are loaded as the iterator reaches it.
    """
    try:
        manifest = fixtures.load_manifest()
    except FileNotFoundError as missing:
        pytest.skip(str(missing))
    keys = [
        key
        for key, row in manifest.sections.items()
        if "slice" in row
        and row["slice"]["x_angle"] == 0
        and row["slice"]["y_angle"] == 0
        and row["slice"]["region"] == "A"
        and row["slice"]["hemisphere"] == "L"
    ]
    if not keys:
        pytest.skip("the fixture manifest records no section cut at zero angles")
    return (fixtures.load_section(key, manifest) for key in keys)


def test_fixture_label_slices_are_the_left_half_of_the_annotation_plane(
    provider: FileAtlasProvider,
) -> None:
    differing = [
        section.key
        for section in _sections_cut_straight()
        if not np.array_equal(
            section.labels, provider.annotation[section.manifest_row["slice"]["ap"]][:, :570]
        )
    ]

    assert differing == []


def test_fixture_atlas_slices_are_the_stretched_nissl_plane_within_a_few_grey_levels(
    provider: FileAtlasProvider,
) -> None:
    # The fixture slices were stretched from the 16-bit volume and the file holds 8 bits, so
    # the two differ by the rounding of the file and no more.
    for section in _sections_cut_straight():
        plane = provider.reference[section.manifest_row["slice"]["ap"]][:, :570]
        difference = np.abs(rescale_slice(plane).astype(int) - section.atlas.astype(int))

        assert difference.mean() < 2.0, section.key
        assert difference.max() <= 5, section.key
