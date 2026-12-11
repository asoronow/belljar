"""The atlas: its files, providers, age ranges, region tree, painted reference and NRRD cache."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, BinaryIO

import nrrd
import numpy as np
import pytest

from belljar.atlas import nrrd_cache
from belljar.atlas.factory import create_atlas_provider
from belljar.atlas.file_provider import FileAtlasProvider, load_structure_map
from belljar.atlas.files import AtlasFile, required_atlas_files
from belljar.atlas.hierarchy import RegionHierarchy
from belljar.atlas.nrrd_cache import (
    DecodeProgress,
    NrrdStreamError,
    VolumeHeader,
    open_volume,
)
from belljar.atlas.painted_reference import paint_reference, structure_intensities
from belljar.atlas.prepare import age_range_status, atlas_status, prepare_atlas
from belljar.atlas.provider import AtlasProvider, AtlasUnavailableError
from belljar.config import AtlasConfig, BelljarConfig
from belljar.io.verified_files import FileUnavailableError, ensure_file, ensure_files
from belljar.pipeline.count import CountStep
from tests import atlas_source
from tests.count_synthetic import AREA_A, LAYER_1, LAYER_2, ROOT, STRUCTURES

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from tests.weights_source import LocalSource

SmallFiles = tuple[AtlasFile, AtlasFile, AtlasFile]
SIZES = atlas_source.SIZES
ANNOTATION = atlas_source.annotation_volume()
AVERAGED = atlas_source.reference_volume(seed=1)
P4 = "demba_allen_seg_dev_mouse_p4_20um"
TUBEROMAMMILLARY = 1


def _config(home: Path, reference_name: str = "default") -> BelljarConfig:
    return BelljarConfig(
        home_dir=home,
        atlas=AtlasConfig(atlas_name="allen_ccfv3_2022_10um", reference_name=reference_name),
    )


def _write(folder: Path, volume: NDArray, name: str = "volume.nrrd") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(atlas_source.nrrd_bytes(volume, folder))
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _open(source: Path, cache_dir: Path, progress: DecodeProgress | None = None) -> NDArray:
    return open_volume(source, _sha256(source), cache_dir, progress=progress)


@pytest.fixture
def home(small_atlas_files: SmallFiles, tmp_path: Path) -> Path:
    """A home directory whose atlas files directory holds the annotation and the averaged Nissl."""
    home = tmp_path / "home"
    config = _config(home)
    assert ensure_files(required_atlas_files(config.atlas), config.atlas_files_dir) == []
    return home


@pytest.fixture
def cache_dir(tmp_path: Path) -> Path:
    return tmp_path / "cache"


@pytest.fixture
def decodes(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """The source files decoded, in order."""
    calls: list[Path] = []
    decode = nrrd_cache._decode

    def recording(
        source: Path, header: VolumeHeader, out: BinaryIO, progress: DecodeProgress | None
    ) -> None:
        calls.append(source)
        decode(source, header, out, progress)

    monkeypatch.setattr(nrrd_cache, "_decode", recording)
    return calls


def test_files_are_fetched_then_decoded_and_the_atlas_is_ready(
    small_atlas_files: SmallFiles, weights_source: LocalSource, tmp_path: Path
) -> None:
    config = _config(tmp_path / "home")
    events: list[str] = []

    errors = prepare_atlas(
        config,
        download=lambda file, done, total: events.append(f"download {file.file_name}"),
        decode=lambda done, total, message: events.append(message),
    )

    assert errors == []
    assert list(dict.fromkeys(events)) == [
        "download annotation_small.nrrd",
        "download averaged_small.nrrd",
        "Decoding annotation_small.nrrd into the cache",
        "Decoding averaged_small.nrrd into the cache",
    ]
    assert [volume.file.state for volume in atlas_status(config)] == ["verified"] * 2
    assert [volume.cache_built for volume in atlas_status(config)] == [True, True]
    requests = len(weights_source.requests)
    provider = FileAtlasProvider(config)
    np.testing.assert_array_equal(provider.annotation, atlas_source.annotation_volume())
    np.testing.assert_array_equal(provider.reference, atlas_source.reference_volume(seed=1))
    assert len(weights_source.requests) == requests


def test_missing_file_without_fetching_names_the_file_and_the_command(
    small_atlas_files: SmallFiles, weights_source: LocalSource, tmp_path: Path
) -> None:
    annotation, _, _ = small_atlas_files
    config = _config(tmp_path / "home")

    with pytest.raises(FileUnavailableError) as raised:
        ensure_file(annotation, config.atlas_files_dir, fetch=False)

    assert raised.value.file is annotation
    assert "annotation_small.nrrd" in str(raised.value)
    assert "belljar atlas fetch" in str(raised.value)
    assert weights_source.requests == []
    assert not config.atlas_files_dir.exists()


def test_hemisphere_is_the_left_half_or_the_whole(home: Path) -> None:
    provider = FileAtlasProvider(_config(home))

    whole_reference, whole_annotation = provider.get_hemisphere("W")
    left_reference, left_annotation = provider.get_hemisphere("L")

    assert whole_reference.shape == whole_annotation.shape == SIZES
    assert left_reference.shape == left_annotation.shape == (7, 5, 3)
    np.testing.assert_array_equal(left_reference, AVERAGED[:, :, :3])
    np.testing.assert_array_equal(left_annotation, ANNOTATION[:, :, :3])
    np.testing.assert_array_equal(left_annotation, whole_annotation[:, :, :2:-1])


def test_structures_are_those_of_the_2022_annotation() -> None:
    structures = load_structure_map()

    assert len(structures) == 1328
    assert structures[997] == {
        "name": "root",
        "acronym": "root",
        "color": (255, 255, 255),
        "id_path": "997",
    }
    assert structures[315]["name"] == "Isocortex"
    assert structures[315]["id_path"] == "997/8/567/688/695/315"
    assert max(structures) == 614454277


def test_default_settings_get_the_file_provider_with_the_averaged_nissl(tmp_path: Path) -> None:
    provider = create_atlas_provider(BelljarConfig(home_dir=tmp_path))

    assert isinstance(provider, FileAtlasProvider)
    assert provider.reference_name == "averaged_nissl"
    step = CountStep(BelljarConfig(home_dir=tmp_path))
    assert isinstance(step.atlas_provider, FileAtlasProvider)


def test_factory_gives_the_atlas_of_the_age_range_with_the_painted_reference(
    tmp_path: Path,
) -> None:
    config = BelljarConfig(home_dir=tmp_path, atlas=AtlasConfig(age_range="p4_6"))

    provider = create_atlas_provider(config)

    assert type(provider) is AtlasProvider
    assert (provider.atlas_name, provider.reference_name) == (P4, "painted")
    assert provider.paints_reference is True
    assert provider._atlas is None


def test_atlas_of_an_age_range_is_fetched_through_brainglobe(
    brainglobe: atlas_source.BrainGlobe, tmp_path: Path
) -> None:
    config = BelljarConfig(home_dir=tmp_path / "home", atlas=AtlasConfig(age_range="p18_27"))

    assert prepare_atlas(config) == []

    assert brainglobe.downloaded == ["demba_allen_seg_dev_mouse_p21_20um"]
    assert (brainglobe.directory / "demba_allen_seg_dev_mouse_p21_20um_v1.0").is_dir()
    assert not config.home_dir.exists()


def test_missing_atlas_is_refused_with_fetching_off(brainglobe: atlas_source.BrainGlobe) -> None:
    provider = AtlasProvider(P4, reference_name="painted")

    with pytest.raises(AtlasUnavailableError) as raised:
        provider.prepare(fetch=False)

    assert f"The atlas {P4} is not on this machine" in str(raised.value)
    assert "Run belljar atlas fetch --age-range p4_6 to download it" in str(raised.value)
    assert brainglobe.loaded == []


def test_every_age_range_is_listed_with_its_atlas_and_nothing_is_loaded(
    small_atlas_files: SmallFiles, brainglobe: atlas_source.BrainGlobe, tmp_path: Path
) -> None:
    brainglobe.place("demba_allen_seg_dev_mouse_p28_20um", version="1.1")
    config = _config(tmp_path / "home")

    statuses = age_range_status(config)

    assert [(status.age_range, status.atlas_name, status.on_disk) for status in statuses] == [
        ("adult", "allen_ccfv3_2022_10um", False),
        ("p28_55", "demba_allen_seg_dev_mouse_p28_20um", True),
        ("p18_27", "demba_allen_seg_dev_mouse_p21_20um", False),
        ("p11_17", "demba_allen_seg_dev_mouse_p14_20um", False),
        ("p7_10", "demba_allen_seg_dev_mouse_p8_20um", False),
        ("p4_6", "demba_allen_seg_dev_mouse_p4_20um", False),
    ]
    assert statuses[1].ages == "P28 to P55"
    assert brainglobe.loaded == []
    assert not config.home_dir.exists()


def test_label_counts_for_its_region_and_every_region_above() -> None:
    hierarchy = RegionHierarchy(STRUCTURES, include_layers=True)

    layer = hierarchy.region_of_label(LAYER_2)

    assert [region.acronym for region in hierarchy.regions.values()] == [
        "root",
        "A",
        "A1",
        "A2",
        "B",
    ]
    assert layer is not None
    assert layer.path == (ROOT, AREA_A, LAYER_2)


def test_layers_are_no_regions_and_count_for_the_area_above_them() -> None:
    hierarchy = RegionHierarchy(STRUCTURES, include_layers=False)

    assert [region.acronym for region in hierarchy.regions.values()] == ["root", "A", "B"]
    for layer in (LAYER_1, LAYER_2):
        region = hierarchy.region_of_label(layer)
        assert region is not None and region.acronym == "A"
    by_acronym = hierarchy.region_of_acronym("A1")
    assert by_acronym is not None and by_acronym.region_id == AREA_A


def test_painted_label_0_stays_0_and_the_blur_stays_inside_the_labels() -> None:
    labels = np.zeros((40, 40), dtype=np.uint32)
    labels[10:30, 10:30] = TUBEROMAMMILLARY

    painted = paint_reference(labels, load_structure_map(), 10.0)

    own = structure_intensities()[TUBEROMAMMILLARY]
    assert (painted[labels == 0] == 0).all()
    assert (painted[labels > 0] > 0).all()
    assert painted[10, 20] < own
    np.testing.assert_allclose(painted[20, 20], own, rtol=1e-5)


@pytest.mark.parametrize(
    "volume",
    [atlas_source.annotation_volume(), atlas_source.reference_volume()],
    ids=["uint32", "uint8"],
)
def test_cache_holds_what_pynrrd_reads(volume: NDArray, tmp_path: Path, cache_dir: Path) -> None:
    source = _write(tmp_path, volume)
    read, _ = nrrd.read(str(source))

    cached = _open(source, cache_dir)

    assert cached.shape == read.shape == SIZES
    assert cached.dtype == read.dtype == volume.dtype
    np.testing.assert_array_equal(cached, read)
    np.testing.assert_array_equal(cached, volume)


def test_cache_is_reused_without_decoding_again(
    tmp_path: Path, cache_dir: Path, decodes: list[Path]
) -> None:
    volume = atlas_source.annotation_volume()
    source = _write(tmp_path, volume)
    _open(source, cache_dir)
    calls: list[tuple[int, int, str]] = []

    again = _open(source, cache_dir, progress=lambda *call: calls.append(call))

    assert decodes == [source]
    assert calls == []
    np.testing.assert_array_equal(again, volume)


def test_cache_is_rebuilt_when_the_source_changes(
    tmp_path: Path, cache_dir: Path, decodes: list[Path]
) -> None:
    source = _write(tmp_path, atlas_source.reference_volume(seed=1))
    _open(source, cache_dir)
    changed = atlas_source.reference_volume(seed=2)
    _write(tmp_path, changed)

    cached = _open(source, cache_dir)

    assert decodes == [source, source]
    np.testing.assert_array_equal(cached, changed)
    assert [path.name for path in cache_dir.iterdir()] == [
        f"volume.{_sha256(source)}.c-order.npy"
    ]


def test_stream_that_is_cut_off_is_refused(tmp_path: Path, cache_dir: Path) -> None:
    source = _write(tmp_path, atlas_source.annotation_volume())
    source.write_bytes(source.read_bytes()[:-20])

    with pytest.raises(NrrdStreamError, match="is damaged"):
        _open(source, cache_dir)

    assert list(cache_dir.iterdir()) == []
