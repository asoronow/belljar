"""The atlas kept as files, served from small volumes in a home directory of the test."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import numpy as np
import pytest

from belljar.atlas import files as atlas_files
from belljar.atlas import nrrd_cache
from belljar.atlas.factory import create_atlas_provider
from belljar.atlas.file_provider import FileAtlasProvider, load_structure_map
from belljar.atlas.files import (
    AtlasFile,
    AtlasFileMismatchError,
    AtlasFileUnavailableError,
    ensure_atlas_files,
)
from belljar.atlas.nrrd_cache import DecodeProgress, UnsupportedNrrdError, VolumeHeader
from belljar.atlas.provider import AtlasProvider
from belljar.atlas.slicer import slice_atlas_and_annotation
from belljar.atlas.source import AtlasSource
from belljar.config import AtlasConfig, BelljarConfig
from belljar.evaluation.structures import StructureGroups
from belljar.io.verified_files import MANIFEST_NAME
from belljar.pipeline.count import CountStep
from tests import atlas_source

if TYPE_CHECKING:
    from pathlib import Path
    from typing import BinaryIO

    from tests.weights_source import LocalSource

SmallFiles = tuple[AtlasFile, AtlasFile, AtlasFile]
SIZES = atlas_source.SIZES
ANNOTATION = atlas_source.annotation_volume()
AVERAGED = atlas_source.reference_volume(seed=1)
SINGLE = atlas_source.reference_volume(seed=2)


def _config(home: Path, reference_name: str = "default") -> BelljarConfig:
    return BelljarConfig(
        home_dir=home,
        atlas=AtlasConfig(atlas_name="allen_ccfv3_2022_10um", reference_name=reference_name),
    )


@pytest.fixture
def home(small_atlas_files: SmallFiles, tmp_path: Path) -> Path:
    """A home directory whose atlas files directory holds the three small files."""
    home = tmp_path / "home"
    for reference_name in ("averaged_nissl", "single_brain_nissl"):
        ensure_atlas_files(_config(home, reference_name))
    return home


@pytest.fixture
def decodes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The names of the source files decoded, in order."""
    calls: list[str] = []
    decode = nrrd_cache._decode

    def recording(
        source: Path, header: VolumeHeader, out: BinaryIO, progress: DecodeProgress | None
    ) -> None:
        calls.append(source.name)
        decode(source, header, out, progress)

    monkeypatch.setattr(nrrd_cache, "_decode", recording)
    return calls


class TestVolumes:
    def test_annotation_and_reference_are_the_volumes_of_the_files(self, home: Path) -> None:
        provider = FileAtlasProvider(_config(home))

        assert provider.annotation.dtype == np.uint32
        assert provider.reference.dtype == np.uint8
        np.testing.assert_array_equal(provider.annotation, ANNOTATION)
        np.testing.assert_array_equal(provider.reference, AVERAGED)
        assert int(provider.annotation.max()) > 2**24

    def test_reference_follows_the_settings(self, home: Path) -> None:
        provider = FileAtlasProvider(_config(home, "single_brain_nissl"))

        assert provider.reference_name == "single_brain_nissl"
        np.testing.assert_array_equal(provider.reference, SINGLE)
        np.testing.assert_array_equal(provider.annotation, ANNOTATION)

    def test_default_reference_is_the_averaged_nissl(self, home: Path) -> None:
        provider = FileAtlasProvider(_config(home))

        assert provider.atlas_name == "allen_ccfv3_2022_10um"
        assert provider.reference_name == "averaged_nissl"

    def test_provider_names_the_files_it_reads_without_reading_them(
        self, small_atlas_files: SmallFiles, tmp_path: Path
    ) -> None:
        annotation, averaged, single = small_atlas_files

        assert FileAtlasProvider(_config(tmp_path)).files == (annotation, averaged)
        assert FileAtlasProvider(_config(tmp_path, "single_brain_nissl")).files == (
            annotation,
            single,
        )
        assert AtlasProvider("allen_mouse_10um").files == ()
        assert not (tmp_path / "nrrd").exists()

    def test_shape_and_range_come_from_the_header_without_decoding(
        self, home: Path, decodes: list[str]
    ) -> None:
        provider = FileAtlasProvider(_config(home))

        assert provider.shape == SIZES
        assert provider.ap_range == (0, SIZES[0] - 1)
        assert provider.resolution == (10.0, 10.0, 10.0)
        assert decodes == []
        assert not (home / "atlas_cache").exists()

    def test_volumes_are_mapped_from_the_cache_outside_the_files_directory(
        self, home: Path
    ) -> None:
        provider = FileAtlasProvider(_config(home))
        files_before = sorted(path.name for path in (home / "nrrd").iterdir())

        volumes = (provider.annotation, provider.reference)

        assert all(isinstance(volume, np.memmap) for volume in volumes)
        assert all(not volume.flags.writeable for volume in volumes)
        assert len(list((home / "atlas_cache").iterdir())) == 2
        assert sorted(path.name for path in (home / "nrrd").iterdir()) == files_before

    def test_hemisphere_is_the_left_half_or_the_whole(self, home: Path) -> None:
        provider = FileAtlasProvider(_config(home))

        whole_reference, whole_annotation = provider.get_hemisphere("W")
        left_reference, left_annotation = provider.get_hemisphere("L")

        assert whole_reference.shape == whole_annotation.shape == SIZES
        assert left_reference.shape == left_annotation.shape == (7, 5, 3)
        np.testing.assert_array_equal(left_reference, AVERAGED[:, :, :3])
        np.testing.assert_array_equal(left_annotation, ANNOTATION[:, :, :3])
        np.testing.assert_array_equal(left_annotation, whole_annotation[:, :, :2:-1])

    def test_slicer_reads_a_coronal_plane_from_the_mapped_volumes(self, home: Path) -> None:
        provider = FileAtlasProvider(_config(home))

        reference_slice, annotation_slice = slice_atlas_and_annotation(
            provider.reference, provider.annotation, 4
        )

        np.testing.assert_array_equal(reference_slice, AVERAGED[4])
        np.testing.assert_array_equal(annotation_slice, ANNOTATION[4])


class TestCache:
    def test_second_provider_maps_the_cache_without_decoding(
        self, home: Path, decodes: list[str]
    ) -> None:
        first = FileAtlasProvider(_config(home))
        _ = (first.annotation, first.reference)

        second = FileAtlasProvider(_config(home))

        np.testing.assert_array_equal(second.annotation, ANNOTATION)
        np.testing.assert_array_equal(second.reference, AVERAGED)
        assert decodes == ["annotation_small.nrrd", "averaged_small.nrrd"]

    def test_volume_is_decoded_once_per_provider_however_often_it_is_read(
        self, home: Path, decodes: list[str]
    ) -> None:
        provider = FileAtlasProvider(_config(home))

        assert provider.annotation is provider.annotation
        assert decodes == ["annotation_small.nrrd"]

    def test_decoding_reports_progress(self, home: Path) -> None:
        calls: list[tuple[int, int, str]] = []
        provider = FileAtlasProvider(_config(home), progress=lambda *call: calls.append(call))

        _ = provider.annotation

        assert calls == [
            (0, 1, "Decoding annotation_small.nrrd into the cache"),
            (1, 1, "Decoding annotation_small.nrrd into the cache"),
        ]

    def test_preparing_reports_to_the_progress_of_the_call_in_place_of_the_provider_s(
        self, home: Path
    ) -> None:
        made_with: list[str] = []
        prepared_with: list[str] = []
        provider = FileAtlasProvider(
            _config(home), progress=lambda done, needed, message: made_with.append(message)
        )

        provider.prepare(lambda done, needed, message: prepared_with.append(message))

        assert made_with == []
        assert prepared_with == [
            *["Decoding annotation_small.nrrd into the cache"] * 2,
            *["Decoding averaged_small.nrrd into the cache"] * 2,
        ]

    def test_decode_that_its_progress_stopped_is_done_by_the_next_preparation(
        self, home: Path, decodes: list[str]
    ) -> None:
        class Stopped(BaseException):
            pass

        def stopping(done: int, needed: int, message: str) -> None:
            raise Stopped

        provider = FileAtlasProvider(_config(home))

        with pytest.raises(Stopped):
            provider.prepare(stopping)
        left_in_the_cache = list(_config(home).atlas_cache_dir.iterdir())
        provider.prepare()

        assert left_in_the_cache == []
        assert decodes == ["annotation_small.nrrd", "annotation_small.nrrd", "averaged_small.nrrd"]
        assert np.array_equal(provider.annotation, ANNOTATION)

    def test_annotation_that_changed_is_decoded_again(
        self,
        home: Path,
        small_atlas_files: SmallFiles,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        decodes: list[str],
    ) -> None:
        annotation, _, _ = small_atlas_files
        _ = FileAtlasProvider(_config(home)).annotation
        changed = ANNOTATION + np.uint32(1)
        body = atlas_source.nrrd_bytes(changed, tmp_path)
        (home / "nrrd" / annotation.file_name).write_bytes(body)
        monkeypatch.setattr(
            atlas_files, "ANNOTATION_2022", atlas_source.atlas_file(body, annotation.file_name)
        )

        provider = FileAtlasProvider(_config(home))

        np.testing.assert_array_equal(provider.annotation, changed)
        assert decodes == ["annotation_small.nrrd", "annotation_small.nrrd"]
        assert len(list((home / "atlas_cache").iterdir())) == 1


class TestFilesThatAreNotReady:
    def test_missing_file_names_itself_and_the_command_and_is_not_downloaded(
        self, small_atlas_files: SmallFiles, weights_source: LocalSource, tmp_path: Path
    ) -> None:
        provider = FileAtlasProvider(_config(tmp_path / "empty"))

        with pytest.raises(AtlasFileUnavailableError) as annotation_error:
            _ = provider.annotation
        with pytest.raises(AtlasFileUnavailableError) as reference_error:
            _ = provider.reference
        with pytest.raises(AtlasFileUnavailableError):
            _ = provider.shape

        assert "annotation_small.nrrd is not in" in str(annotation_error.value)
        assert "Run `belljar atlas fetch`" in str(annotation_error.value)
        assert "averaged_small.nrrd is not in" in str(reference_error.value)
        assert "Run `belljar atlas fetch`" in str(reference_error.value)
        assert weights_source.requests == []
        assert not (tmp_path / "empty").exists()

    def test_file_that_is_not_the_registered_one_is_refused(
        self, home: Path, small_atlas_files: SmallFiles
    ) -> None:
        _, averaged, _ = small_atlas_files
        path = home / "nrrd" / averaged.file_name
        path.write_bytes(bytes(reversed(path.read_bytes())))

        with pytest.raises(AtlasFileMismatchError) as raised:
            _ = FileAtlasProvider(_config(home)).reference

        assert str(path) in str(raised.value)
        assert "belljar atlas fetch" in str(raised.value)
        assert not (home / "atlas_cache").exists()

    def test_file_left_by_the_desktop_app_is_checked_and_used_without_a_download(
        self, home: Path, weights_source: LocalSource
    ) -> None:
        (home / "nrrd" / MANIFEST_NAME).unlink()
        requests = len(weights_source.requests)

        provider = FileAtlasProvider(_config(home))

        np.testing.assert_array_equal(provider.annotation, ANNOTATION)
        assert len(weights_source.requests) == requests
        assert (home / "nrrd" / MANIFEST_NAME).exists()

    def test_reference_on_another_grid_than_the_annotation_is_refused_before_it_is_decoded(
        self,
        home: Path,
        small_atlas_files: SmallFiles,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        decodes: list[str],
    ) -> None:
        _, averaged, single = small_atlas_files
        body = atlas_source.nrrd_bytes(atlas_source.reference_volume((7, 6, 5)), tmp_path)
        (home / "nrrd" / averaged.file_name).write_bytes(body)
        other_grid = atlas_source.atlas_file(body, averaged.file_name)
        monkeypatch.setattr(
            atlas_files,
            "REFERENCE_FILES",
            {"averaged_nissl": other_grid, "single_brain_nissl": single},
        )

        with pytest.raises(UnsupportedNrrdError, match="are on one grid") as raised:
            _ = FileAtlasProvider(_config(home)).reference

        assert "averaged_small.nrrd has the sizes (7, 6, 5)" in str(raised.value)
        assert "annotation_small.nrrd the sizes (7, 5, 6)" in str(raised.value)
        assert decodes == []
        assert not (home / "atlas_cache").exists()

    def test_reference_that_is_not_8_bit_is_refused_before_it_is_decoded(
        self,
        home: Path,
        small_atlas_files: SmallFiles,
        monkeypatch: pytest.MonkeyPatch,
        decodes: list[str],
    ) -> None:
        annotation, _, single = small_atlas_files
        monkeypatch.setattr(
            atlas_files,
            "REFERENCE_FILES",
            {"averaged_nissl": annotation, "single_brain_nissl": single},
        )

        with pytest.raises(UnsupportedNrrdError, match="uint32 voxels where uint8 is expected"):
            _ = FileAtlasProvider(_config(home)).reference

        assert decodes == []


class TestStructureMap:
    def test_structures_are_those_of_the_2022_annotation(self) -> None:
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

    def test_entries_have_the_types_of_the_brainglobe_provider(self) -> None:
        brainglobe = AtlasProvider("test_atlas")
        brainglobe._atlas = MagicMock(
            structures={
                7: {
                    "name": "Region",
                    "acronym": "R",
                    "rgb_triplet": [1, 2, 3],
                    "structure_id_path": [997, 7],
                }
            }
        )
        expected = brainglobe.structure_map

        structures = load_structure_map()

        assert all(type(structure_id) is int for structure_id in structures)
        for structure_id, entry in structures.items():
            assert list(entry) == list(expected[7])
            assert type(entry["name"]) is str
            assert type(entry["acronym"]) is str
            assert type(entry["id_path"]) is str
            assert entry["id_path"].split("/")[-1] == str(structure_id)
            assert type(entry["color"]) is tuple
            assert len(entry["color"]) == 3
            assert all(type(level) is int and 0 <= level <= 255 for level in entry["color"])

    def test_id_0_is_lost_in_warp_as_in_the_brainglobe_provider(self) -> None:
        brainglobe = AtlasProvider("test_atlas")
        brainglobe._atlas = MagicMock(structures={})

        structures = load_structure_map()

        assert structures[0] == brainglobe.structure_map[0]
        assert structures[0]["acronym"] == "LIW"
        assert list(structures)[-1] == 0

    def test_every_evaluation_group_is_found(self) -> None:
        groups = StructureGroups.from_structure_map(load_structure_map())

        assert groups.missing() == []
        assert groups.dentate_granule.size == 1

    def test_structure_map_needs_none_of_the_atlas_files(self, tmp_path: Path) -> None:
        provider = FileAtlasProvider(_config(tmp_path / "empty"))

        assert provider.structure_map[997]["acronym"] == "root"
        assert provider.structure_map is provider.structure_map
        assert not (tmp_path / "empty").exists()

    def test_each_provider_has_a_structure_map_of_its_own(self, tmp_path: Path) -> None:
        first = FileAtlasProvider(_config(tmp_path)).structure_map
        first[997]["name"] = "changed"

        assert FileAtlasProvider(_config(tmp_path)).structure_map[997]["name"] == "root"


class TestFactory:
    def test_atlas_kept_as_files_gets_the_file_provider(self, tmp_path: Path) -> None:
        provider = create_atlas_provider(_config(tmp_path, "single_brain_nissl"))

        assert isinstance(provider, FileAtlasProvider)
        assert isinstance(provider, AtlasSource)
        assert provider.reference_name == "single_brain_nissl"

    def test_default_settings_get_the_file_provider_with_the_averaged_nissl(
        self, tmp_path: Path
    ) -> None:
        provider = create_atlas_provider(BelljarConfig(home_dir=tmp_path))

        assert isinstance(provider, FileAtlasProvider)
        assert provider.reference_name == "averaged_nissl"
        step = CountStep(BelljarConfig(home_dir=tmp_path))
        assert isinstance(step.atlas_provider, FileAtlasProvider)

    def test_progress_reaches_the_file_provider(self, home: Path) -> None:
        calls: list[tuple[int, int, str]] = []

        provider = create_atlas_provider(_config(home), progress=lambda *call: calls.append(call))
        _ = provider.reference

        assert [call[2] for call in calls] == ["Decoding averaged_small.nrrd into the cache"] * 2

    @pytest.mark.parametrize(
        ("atlas_name", "reference_name"),
        [
            ("allen_mouse_10um", "default"),
            ("allen_mouse_10um", "nissl"),
            ("waxholm_rat_39um", "default"),
        ],
    )
    def test_any_other_atlas_gets_brainglobe_with_its_reference_names(
        self, atlas_name: str, reference_name: str, tmp_path: Path
    ) -> None:
        config = BelljarConfig(
            home_dir=tmp_path,
            atlas=AtlasConfig(atlas_name=atlas_name, reference_name=reference_name),
        )

        provider = create_atlas_provider(config)

        assert type(provider) is AtlasProvider
        assert isinstance(provider, AtlasSource)
        assert (provider.atlas_name, provider.reference_name) == (atlas_name, reference_name)
        assert provider._atlas is None

    def test_pipeline_step_builds_its_provider_from_the_settings(self, tmp_path: Path) -> None:
        file_atlas = CountStep(_config(tmp_path)).atlas_provider
        brainglobe = CountStep(
            BelljarConfig(home_dir=tmp_path, atlas=AtlasConfig(atlas_name="allen_mouse_10um"))
        ).atlas_provider

        assert isinstance(file_atlas, FileAtlasProvider)
        assert type(brainglobe) is AtlasProvider

    def test_pipeline_step_keeps_the_provider_it_built(self, tmp_path: Path) -> None:
        step = CountStep(_config(tmp_path))

        assert step.atlas_provider is step.atlas_provider

    def test_pipeline_step_handed_a_provider_serves_that_one(self, tmp_path: Path) -> None:
        handed = AtlasProvider("allen_mouse_10um")
        step = CountStep(_config(tmp_path), atlas_provider=handed)

        assert step.atlas_provider is handed
