"""The atlas an age range selects, the painted reference, and BrainGlobe atlases on disk."""

from __future__ import annotations

from typing import TYPE_CHECKING, get_args
from unittest.mock import MagicMock

import numpy as np
import pytest
from pydantic import ValidationError

from belljar.atlas.brainglobe_files import REQUIRED_FILES, brainglobe_directory, local_atlas
from belljar.atlas.factory import create_atlas_provider
from belljar.atlas.file_provider import FileAtlasProvider, load_structure_map
from belljar.atlas.files import ANNOTATION_2022, reference_file, required_atlas_files
from belljar.atlas.intensity import rescale_slice
from belljar.atlas.painted_reference import paint_reference
from belljar.atlas.provider import KNOWN_ATLAS_NAMES, AtlasProvider, AtlasUnavailableError
from belljar.atlas.section_slice import slice_for_alignment
from belljar.config import (
    AGE_RANGE_ATLASES,
    DEMBA_ATLAS_PREFIX,
    AgeRange,
    AtlasConfig,
    BelljarConfig,
)
from belljar.evaluation.structures import StructureGroups
from belljar.types import SliceAlignment
from tests.atlas_source import ArrayAtlas

if TYPE_CHECKING:
    from pathlib import Path

    from belljar.atlas.files import AtlasFile
    from tests.atlas_source import BrainGlobe

P4 = "demba_allen_seg_dev_mouse_p4_20um"
CA1_STRATUM_ORIENS = 399
TUBEROMAMMILLARY, PARAFLOCCULUS = 1, 1025


class TestAgeRanges:
    def test_table_names_one_atlas_for_every_age_range(self) -> None:
        assert tuple(AGE_RANGE_ATLASES) == get_args(AgeRange)
        assert {name: atlas.atlas_name for name, atlas in AGE_RANGE_ATLASES.items()} == {
            "adult": "allen_ccfv3_2022_10um",
            "p28_55": "demba_allen_seg_dev_mouse_p28_20um",
            "p18_27": "demba_allen_seg_dev_mouse_p21_20um",
            "p11_17": "demba_allen_seg_dev_mouse_p14_20um",
            "p7_10": "demba_allen_seg_dev_mouse_p8_20um",
            "p4_6": "demba_allen_seg_dev_mouse_p4_20um",
        }

    def test_every_young_atlas_is_a_demba_atlas_brainglobe_knows(self) -> None:
        young = [atlas.atlas_name for name, atlas in AGE_RANGE_ATLASES.items() if name != "adult"]

        assert all(name.startswith(DEMBA_ATLAS_PREFIX) for name in young)
        assert set(young) <= set(KNOWN_ATLAS_NAMES)

    def test_default_settings_are_for_an_adult(self) -> None:
        atlas = AtlasConfig()

        assert atlas.age_range == "adult"
        assert atlas.selected_atlas_name == "allen_ccfv3_2022_10um"
        assert atlas.selected_reference_name == "averaged_nissl"

    def test_age_range_selects_its_atlas_and_the_painted_reference(self) -> None:
        atlas = AtlasConfig(age_range="p4_6")

        assert (atlas.atlas_name, atlas.reference_name) == ("allen_ccfv3_2022_10um", "default")
        assert atlas.selected_atlas_name == P4
        assert atlas.selected_reference_name == "painted"
        assert required_atlas_files(atlas) == ()

    def test_age_range_that_does_not_exist_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="age_range"):
            AtlasConfig.model_validate({"age_range": "p1_3"})

    @pytest.mark.parametrize("atlas_name", ["allen_mouse_10um", P4])
    def test_atlas_named_beside_a_young_age_range_is_refused(self, atlas_name: str) -> None:
        with pytest.raises(ValidationError) as raised:
            AtlasConfig(age_range="p4_6", atlas_name=atlas_name)

        message = str(raised.value)
        assert f"age_range is 'p4_6', which selects the atlas {P4}" in message
        assert f"atlas_name is {atlas_name!r}" in message
        assert "or set age_range to adult" in message

    def test_reference_of_the_adult_files_is_refused_with_a_young_age_range(self) -> None:
        with pytest.raises(ValidationError, match=f"the atlas in use is '{P4}'"):
            AtlasConfig(age_range="p4_6", reference_name="averaged_nissl")

    def test_settings_with_an_age_range_are_saved_and_loaded_as_they_are(
        self, tmp_path: Path
    ) -> None:
        saved = tmp_path / "config.json"
        BelljarConfig(home_dir=tmp_path, atlas=AtlasConfig(age_range="p11_17")).save(saved)

        atlas = BelljarConfig.load(saved).atlas

        assert atlas.age_range == "p11_17"
        assert atlas.selected_atlas_name == "demba_allen_seg_dev_mouse_p14_20um"

    def test_settings_take_another_age_range_and_keep_the_rest(self, tmp_path: Path) -> None:
        config = BelljarConfig(home_dir=tmp_path, atlas=AtlasConfig(cerebrum_parent_ids=["567"]))

        young = config.with_age_range("p7_10")

        assert young.atlas.selected_atlas_name == "demba_allen_seg_dev_mouse_p8_20um"
        assert young.atlas.cerebrum_parent_ids == ["567"]
        assert young.home_dir == tmp_path
        assert config.atlas.age_range == "adult"


class TestPaintedReferenceOfTheSettings:
    @pytest.mark.parametrize("atlas_name", ["allen_ccfv3_2022_10um", "allen_mouse_10um", P4])
    def test_any_atlas_takes_the_painted_reference(self, atlas_name: str) -> None:
        atlas = AtlasConfig(atlas_name=atlas_name, reference_name="painted")

        assert atlas.selected_reference_name == "painted"

    def test_painted_is_the_default_of_a_demba_atlas_however_it_is_selected(self) -> None:
        named = AtlasConfig(atlas_name="demba_allen_seg_dev_mouse_p10_20um")

        assert named.selected_reference_name == "painted"

    def test_default_of_another_brainglobe_atlas_is_left_to_brainglobe(self) -> None:
        assert AtlasConfig(atlas_name="allen_mouse_10um").selected_reference_name == "default"

    def test_additional_reference_of_a_young_atlas_can_still_be_named(self) -> None:
        atlas = AtlasConfig(age_range="p4_6", reference_name="allen_stpt")

        assert atlas.selected_reference_name == "allen_stpt"

    def test_painted_adult_atlas_is_read_from_the_annotation_alone(self) -> None:
        atlas = AtlasConfig(reference_name="painted")

        assert reference_file(atlas) is None
        assert required_atlas_files(atlas) == (ANNOTATION_2022,)


class TestProviders:
    def test_factory_gives_the_atlas_of_the_age_range_with_the_painted_reference(
        self, tmp_path: Path
    ) -> None:
        config = BelljarConfig(home_dir=tmp_path, atlas=AtlasConfig(age_range="p4_6"))

        provider = create_atlas_provider(config)

        assert type(provider) is AtlasProvider
        assert (provider.atlas_name, provider.reference_name) == (P4, "painted")
        assert provider.paints_reference is True
        assert provider._atlas is None

    def test_painted_brainglobe_atlas_has_no_reference_volume(self) -> None:
        provider = AtlasProvider(P4, reference_name="painted")
        provider._atlas = MagicMock()

        with pytest.raises(ValueError, match=f"{P4} is painted from the labels"):
            _ = provider.reference
        with pytest.raises(ValueError, match="is painted from the labels"):
            provider.get_hemisphere("L")

    def test_painted_file_atlas_reads_the_annotation_and_no_reference(
        self, small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile], tmp_path: Path
    ) -> None:
        from belljar.atlas.prepare import prepare_atlas

        annotation, _, _ = small_atlas_files
        config = BelljarConfig(home_dir=tmp_path, atlas=AtlasConfig(reference_name="painted"))
        prepare_atlas(config)

        provider = create_atlas_provider(config)

        assert isinstance(provider, FileAtlasProvider)
        assert provider.reference_name == "painted"
        assert provider.files == (annotation,)
        assert provider.hemisphere_annotation("L").shape == (7, 5, 3)
        with pytest.raises(ValueError, match="allen_ccfv3_2022_10um is painted from the labels"):
            _ = provider.reference

    def test_demba_atlas_names_the_2022_structures_its_own_list_leaves_out(self) -> None:
        provider = AtlasProvider(P4, reference_name="painted")
        provider._atlas = MagicMock(
            structures={
                382: {
                    "name": "Field CA1 of the atlas",
                    "acronym": "CA1",
                    "rgb_triplet": [1, 2, 3],
                    "structure_id_path": [997, 382],
                }
            }
        )

        structures = provider.structure_map

        assert structures[382]["name"] == "Field CA1 of the atlas"
        assert structures[CA1_STRATUM_ORIENS] == load_structure_map()[CA1_STRATUM_ORIENS]
        assert structures[0]["acronym"] == "LIW"
        assert list(structures)[-1] == 0
        assert StructureGroups.from_structure_map(structures).missing() == []

    def test_other_brainglobe_atlases_keep_the_structures_they_bring(self) -> None:
        provider = AtlasProvider("allen_mouse_10um")
        provider._atlas = MagicMock(structures={})

        assert list(provider.structure_map) == [0]


class TestBrainGlobeOnDisk:
    def test_directory_is_the_one_of_brainglobes_own_settings(self, brainglobe: BrainGlobe) -> None:
        assert brainglobe_directory() == brainglobe.directory
        assert local_atlas(P4) == ((), ())
        assert not local_atlas(P4).ready
        assert not brainglobe.directory.exists()

    def test_atlas_is_found_by_its_name_whatever_its_version(self, brainglobe: BrainGlobe) -> None:
        folder = brainglobe.place(P4, version="1.3")
        brainglobe.place("demba_allen_seg_dev_mouse_p4_25um")

        assert local_atlas(P4) == ((folder,), ())
        assert local_atlas(P4).ready

    def test_files_brainglobe_reads_an_atlas_from_are_the_ones_asked_of_a_folder(self) -> None:
        from brainglobe_atlasapi import descriptors

        assert REQUIRED_FILES == (
            descriptors.METADATA_FILENAME,
            descriptors.STRUCTURES_FILENAME,
            descriptors.ANNOTATION_FILENAME,
        )

    def test_empty_folder_is_not_an_atlas_that_is_ready(self, brainglobe: BrainGlobe) -> None:
        folder = brainglobe.place(P4, files=())

        found = local_atlas(P4)

        assert not found.ready
        assert found == ((folder,), ("metadata.json", "structures.json", "annotation.tiff"))

    @pytest.mark.parametrize("absent", REQUIRED_FILES)
    def test_folder_that_lacks_a_file_is_not_ready(
        self, brainglobe: BrainGlobe, absent: str
    ) -> None:
        brainglobe.place(P4, files=tuple(name for name in REQUIRED_FILES if name != absent))

        found = local_atlas(P4)

        assert not found.ready
        assert found.missing == (absent,)

    def test_metadata_that_is_not_json_is_named_with_the_reason(
        self, brainglobe: BrainGlobe
    ) -> None:
        folder = brainglobe.place(P4)
        (folder / "metadata.json").write_text("{cut off", encoding="utf-8")

        assert local_atlas(P4).missing == ("metadata.json (it is not JSON)",)

    def test_two_versions_are_both_found_and_neither_is_ready(
        self, brainglobe: BrainGlobe
    ) -> None:
        older = brainglobe.place(P4, version="1.0")
        newer = brainglobe.place(P4, version="1.1")

        found = local_atlas(P4)

        assert found.folders == (older, newer)
        assert not found.ready

    def test_incomplete_atlas_is_refused_with_fetching_off_and_left_as_it_is(
        self, brainglobe: BrainGlobe
    ) -> None:
        folder = brainglobe.place(P4, files=("metadata.json", "structures.json"))
        provider = AtlasProvider(P4, reference_name="painted")

        with pytest.raises(AtlasUnavailableError) as raised:
            provider.prepare(fetch=False)

        message = str(raised.value)
        assert f"The atlas {P4} is incomplete on this machine" in message
        assert f"{folder} lacks annotation.tiff" in message
        assert "belljar atlas fetch --age-range p4_6" in message
        assert sorted(path.name for path in folder.iterdir()) == [
            "metadata.json",
            "structures.json",
        ]
        assert brainglobe.loaded == [] and brainglobe.downloaded == []

    @pytest.mark.parametrize("files", [(), ("metadata.json", "structures.json")])
    def test_incomplete_atlas_is_fetched_again_with_fetching_on(
        self, brainglobe: BrainGlobe, files: tuple[str, ...]
    ) -> None:
        folder = brainglobe.place(P4, files=files)
        (folder / "left_over").write_text("of a download that stopped", encoding="utf-8")

        AtlasProvider(P4, reference_name="painted").prepare(fetch=True)

        assert brainglobe.downloaded == [P4]
        assert local_atlas(P4).ready
        assert not (folder / "left_over").exists()

    @pytest.mark.parametrize("fetch", [False, True])
    def test_two_versions_are_refused_as_brainglobe_refuses_them_and_both_are_kept(
        self, brainglobe: BrainGlobe, fetch: bool
    ) -> None:
        older = brainglobe.place(P4, version="1.0")
        newer = brainglobe.place(P4, version="1.1")

        with pytest.raises(AtlasUnavailableError) as raised:
            AtlasProvider(P4, reference_name="painted").prepare(fetch=fetch)

        message = str(raised.value)
        assert "several versions" in message and "Remove all but one" in message
        assert str(older) in message and str(newer) in message
        assert older.is_dir() and newer.is_dir()
        assert brainglobe.loaded == [] and brainglobe.downloaded == []

    @pytest.mark.parametrize(
        "content",
        [
            b"brainglobe_dir = /somewhere\n",
            b"[default_dirs]\nbrainglobe_dir = %(nowhere)s/atlases\n",
            b"[default_dirs]\nbrainglobe_dir = \xff\xfe/atlases\n",
            b"[default_dirs]\nbrainglobe_dir =\n",
            b"[other]\nbrainglobe_dir = /somewhere\n",
        ],
        ids=["no section", "interpolation", "not utf-8", "empty", "another section"],
    )
    def test_settings_that_cannot_be_read_state_no_directory(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: bytes
    ) -> None:
        (tmp_path / "bg_config.conf").write_bytes(content)
        monkeypatch.setenv("BRAINGLOBE_CONFIG_DIR", str(tmp_path))
        monkeypatch.setenv("HOME", str(tmp_path / "home"))

        assert brainglobe_directory() == tmp_path / "home" / ".brainglobe"
        assert local_atlas(P4) == ((), ())

    def test_directory_is_brainglobes_default_without_settings(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("BRAINGLOBE_CONFIG_DIR", str(tmp_path / "none"))
        monkeypatch.setenv("HOME", str(tmp_path))

        assert brainglobe_directory() == tmp_path / ".brainglobe"

    def test_atlas_on_disk_is_loaded_without_a_download(self, brainglobe: BrainGlobe) -> None:
        brainglobe.place(P4)
        brainglobe.online = False
        provider = AtlasProvider(P4, reference_name="painted")

        provider.prepare(fetch=False)

        assert provider.shape == (7, 5, 6)
        assert brainglobe.loaded == [P4]
        assert brainglobe.downloaded == []

    def test_missing_atlas_is_downloaded_by_a_prepare_with_fetching_on(
        self, brainglobe: BrainGlobe
    ) -> None:
        provider = AtlasProvider(P4, reference_name="painted")

        provider.prepare()

        assert provider.resolution == (20.0, 20.0, 20.0)
        assert provider.version == "1.0"
        assert brainglobe.downloaded == [P4]
        assert brainglobe.loaded == [P4]

    @pytest.mark.parametrize(
        "read", ["atlas", "annotation", "shape", "resolution", "structure_map", "labelled_planes"]
    )
    def test_reading_a_missing_atlas_downloads_nothing(
        self, brainglobe: BrainGlobe, read: str
    ) -> None:
        provider = AtlasProvider(P4, reference_name="painted")

        with pytest.raises(AtlasUnavailableError, match="belljar atlas fetch --age-range p4_6"):
            getattr(provider, read)

        assert brainglobe.loaded == [] and brainglobe.downloaded == []
        assert not brainglobe.directory.exists()

    def test_atlas_on_disk_is_loaded_when_it_is_first_read(self, brainglobe: BrainGlobe) -> None:
        brainglobe.place(P4)
        brainglobe.online = False

        assert AtlasProvider(P4, reference_name="painted").shape == (7, 5, 6)
        assert brainglobe.loaded == [P4] and brainglobe.downloaded == []

    def test_missing_atlas_is_refused_with_fetching_off(self, brainglobe: BrainGlobe) -> None:
        provider = AtlasProvider(P4, reference_name="painted")

        with pytest.raises(AtlasUnavailableError) as raised:
            provider.prepare(fetch=False)

        assert f"The atlas {P4} is not on this machine" in str(raised.value)
        assert "Run belljar atlas fetch --age-range p4_6 to download it" in str(raised.value)
        assert brainglobe.loaded == []

    def test_atlas_no_age_range_selects_is_fetched_by_its_name(
        self, brainglobe: BrainGlobe
    ) -> None:
        with pytest.raises(AtlasUnavailableError, match="whose atlas_name is allen_mouse_25um"):
            AtlasProvider("allen_mouse_25um").prepare(fetch=False)

    def test_download_that_fails_names_the_atlas_and_how_to_fetch_it(
        self, brainglobe: BrainGlobe
    ) -> None:
        brainglobe.online = False

        with pytest.raises(AtlasUnavailableError) as raised:
            AtlasProvider(P4, reference_name="painted").prepare()

        message = str(raised.value)
        assert f"The atlas {P4} is not on this machine and could not be downloaded" in message
        assert "No internet connection" in message
        assert "belljar atlas fetch --age-range p4_6" in message


def _labelled_atlas(width: int, reference_name: str = "painted") -> ArrayAtlas:
    """An atlas of two structures side by side in each half, mirrored about the midline."""
    shape = (12, 30, width)
    annotation = np.zeros(shape, dtype=np.uint32)
    annotation[:, 4:26, 2 : width // 4] = TUBEROMAMMILLARY
    annotation[:, 4:26, width // 4 : width // 2] = PARAFLOCCULUS
    annotation[:, :, width - width // 2 :] = annotation[:, :, : width // 2][:, :, ::-1]
    reference = np.where(annotation > 0, 90, 0).astype(np.uint8)
    structures = {
        TUBEROMAMMILLARY: {"name": "One", "id_path": "997/567/1"},
        PARAFLOCCULUS: {"name": "Other", "id_path": "997/343/1025"},
    }
    return ArrayAtlas(reference, annotation, structures, reference_name=reference_name)


def _alignment(**changes: object) -> SliceAlignment:
    values: dict[str, object] = {
        "section_name": "s0",
        "ap_position": 5.0,
        "x_angle": 0.0,
        "y_angle": 0.0,
        **changes,
    }
    return SliceAlignment(**values)  # type: ignore[arg-type]


class TestPaintedSlice:
    @pytest.mark.parametrize("tilt_model", ["rotation", "linear"])
    def test_reference_slice_is_painted_from_the_labels_and_stretched(
        self, tilt_model: str
    ) -> None:
        atlas = _labelled_atlas(570)

        cut = slice_for_alignment(atlas, _alignment(tilt_model=tilt_model))

        np.testing.assert_array_equal(cut.labels, atlas.annotation[5])
        painted = paint_reference(cut.labels, atlas.structure_map, cut.pixel_um)
        np.testing.assert_array_equal(cut.reference, rescale_slice(painted))
        assert cut.reference.dtype == np.uint8
        assert (cut.reference[cut.labels == 0] == 0).all()
        assert len(np.unique(cut.reference[cut.labels > 0])) > 2

    @pytest.mark.parametrize("width", [570, 571, 1140, 64])
    @pytest.mark.parametrize("reference_name", ["painted", "array_reference"])
    def test_left_hemisphere_is_half_the_width_of_whichever_atlas(
        self, width: int, reference_name: str
    ) -> None:
        atlas = _labelled_atlas(width, reference_name)

        left = slice_for_alignment(atlas, _alignment(hemisphere="L"))

        assert left.labels.shape == left.reference.shape == (30, width // 2)
        np.testing.assert_array_equal(left.labels, atlas.annotation[5][:, : width // 2])
        assert set(np.unique(left.labels)) == {0, TUBEROMAMMILLARY, PARAFLOCCULUS}

    def test_region_is_cut_out_of_a_painted_slice_by_the_structures_of_its_atlas(self) -> None:
        atlas = _labelled_atlas(64)

        cerebrum = slice_for_alignment(atlas, _alignment(region="C"), ["567"])

        assert set(np.unique(cerebrum.labels)) == {0, TUBEROMAMMILLARY}
        assert (cerebrum.reference[cerebrum.labels == 0] == 0).all()

    def test_position_counts_the_planes_of_the_atlas_in_use(self) -> None:
        atlas = _labelled_atlas(64)

        with pytest.raises(ValueError, match="planes run from 0 to 11"):
            slice_for_alignment(atlas, _alignment(ap_position=12.0))
