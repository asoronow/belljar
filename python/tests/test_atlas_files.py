"""The registry of atlas files, and which of them a configuration asks for."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from belljar.atlas import files as atlas_files
from belljar.atlas.files import (
    ANNOTATION_2022,
    ATLAS_FILES,
    AVERAGED_NISSL,
    SINGLE_BRAIN_NISSL,
    AtlasFile,
    AtlasFileMismatchError,
    AtlasFiles,
    AtlasFileUnavailableError,
    ensure_atlas_files,
    reference_file,
    required_atlas_files,
)
from belljar.config import AtlasConfig, BelljarConfig
from belljar.io.verified_files import MANIFEST_NAME, file_status

if TYPE_CHECKING:
    from pathlib import Path

    from tests.weights_source import LocalSource

SmallFiles = tuple[AtlasFile, AtlasFile, AtlasFile]


def _config(home: Path, reference_name: str = "default") -> BelljarConfig:
    return BelljarConfig(
        home_dir=home,
        atlas=AtlasConfig(atlas_name="allen_ccfv3_2022_10um", reference_name=reference_name),
    )


class TestRegistry:
    def test_files_are_registered_with_their_sizes_and_hashes(self) -> None:
        assert ATLAS_FILES == (ANNOTATION_2022, AVERAGED_NISSL, SINGLE_BRAIN_NISSL)
        assert (ANNOTATION_2022.file_name, ANNOTATION_2022.size, ANNOTATION_2022.sha256) == (
            "annotation_10.nrrd",
            69514309,
            "2c0f34a848211bf75bc23fa5a164f2f1dea0b8b6b12c439815e986702e2eba7b",
        )
        assert (AVERAGED_NISSL.file_name, AVERAGED_NISSL.size, AVERAGED_NISSL.sha256) == (
            "averaged_nissl_10.nrrd",
            479037095,
            "783bf32089c5a93e60f922e8c7ec0ad15e94e4f37ade0315b1849dcd9380f9a8",
        )
        assert (
            SINGLE_BRAIN_NISSL.file_name,
            SINGLE_BRAIN_NISSL.size,
            SINGLE_BRAIN_NISSL.sha256,
        ) == (
            "atlas_10.nrrd",
            390208800,
            "e6db9ee2cd9a5a1fe60e9b6adddcd237bb3562431173e21d9e9e7116c81645b7",
        )

    @pytest.mark.parametrize("file", ATLAS_FILES, ids=lambda file: file.name)
    def test_each_file_is_fetched_over_https_under_its_own_name(self, file: AtlasFile) -> None:
        assert file.url == (
            f"https://storage.googleapis.com/belljar_updates/atlas/{file.file_name}"
        )
        assert file.title
        assert file.licence

    def test_averaged_nissl_carries_its_licence_and_the_credit_it_requires(self) -> None:
        credit = AVERAGED_NISSL.credit

        assert AVERAGED_NISSL.licence == "CC-BY-4.0"
        assert credit is not None
        assert credit.startswith("Piluso S, Verasztó C, Carey H, et al. (2024).")
        assert "An extended and improved CCFv3 annotation and Nissl atlas" in credit
        assert "https://doi.org/10.5281/zenodo.14034334" in credit
        assert "https://creativecommons.org/licenses/by/4.0/" in credit
        assert "planes 35 to 1354 kept" in credit
        assert "rescaled linearly to 8 bits" in credit

    def test_annotation_is_credited_to_the_allen_institute(self) -> None:
        credit = ANNOTATION_2022.credit

        assert credit is not None
        assert "2022 release" in credit
        assert "https://doi.org/10.1016/j.cell.2020.04.007" in credit
        assert "https://alleninstitute.org/terms-of-use/" in credit

    def test_file_of_unknown_source_has_no_credit(self) -> None:
        assert SINGLE_BRAIN_NISSL.credit is None
        assert SINGLE_BRAIN_NISSL.licence == "not recorded"

    def test_file_names_are_distinct_and_spare_the_manifest(self) -> None:
        file_names = [file.file_name for file in ATLAS_FILES]

        assert len(set(file_names)) == len(file_names)
        assert MANIFEST_NAME not in file_names


class TestFilesOfAConfiguration:
    def test_files_live_where_the_desktop_app_keeps_them(self, tmp_path: Path) -> None:
        config = BelljarConfig(home_dir=tmp_path)

        assert config.atlas_files_dir == tmp_path / "nrrd"
        assert config.atlas_cache_dir.parent == tmp_path
        assert config.atlas_cache_dir != config.atlas_files_dir

    @pytest.mark.parametrize(
        ("reference_name", "expected"),
        [
            ("default", AVERAGED_NISSL),
            ("averaged_nissl", AVERAGED_NISSL),
            ("single_brain_nissl", SINGLE_BRAIN_NISSL),
        ],
    )
    def test_annotation_always_and_the_reference_chosen(
        self, reference_name: str, expected: AtlasFile
    ) -> None:
        atlas = AtlasConfig(atlas_name="allen_ccfv3_2022_10um", reference_name=reference_name)

        assert reference_file(atlas) == expected
        assert required_atlas_files(atlas) == (ANNOTATION_2022, expected)

    def test_default_settings_ask_for_the_annotation_and_the_averaged_nissl(self) -> None:
        atlas = BelljarConfig().atlas

        assert (atlas.atlas_name, atlas.reference_name) == ("allen_ccfv3_2022_10um", "default")
        assert required_atlas_files(atlas) == (ANNOTATION_2022, AVERAGED_NISSL)

    def test_settings_saved_with_a_brainglobe_atlas_still_load(self, tmp_path: Path) -> None:
        saved = tmp_path / "config.json"
        saved.write_text(
            json.dumps(
                {
                    "atlas": {
                        "atlas_name": "allen_mouse_10um",
                        "reference_name": "nissl",
                        "cerebrum_parent_ids": ["567"],
                        "use_legacy": False,
                    }
                }
            )
        )

        atlas = BelljarConfig.load(saved).atlas

        assert (atlas.atlas_name, atlas.reference_name) == ("allen_mouse_10um", "nissl")
        assert atlas.cerebrum_parent_ids == ["567"]
        assert required_atlas_files(atlas) == ()

    def test_reference_the_atlas_does_not_have_is_refused_by_the_settings(self) -> None:
        with pytest.raises(ValidationError) as raised:
            AtlasConfig(atlas_name="allen_ccfv3_2022_10um", reference_name="nissl")

        message = str(raised.value)
        assert "reference_name is 'nissl'" in message
        assert "Its references are default, averaged_nissl, single_brain_nissl, painted." in message
        assert "needs atlas_name set to that atlas as well, for example allen_mouse_10um" in (
            " ".join(message.split())
        )

    def test_settings_that_name_a_brainglobe_reference_without_its_atlas_are_refused(
        self, tmp_path: Path
    ) -> None:
        saved = tmp_path / "config.json"
        saved.write_text(json.dumps({"atlas": {"reference_name": "nissl"}}))

        with pytest.raises(ValidationError, match="for example allen_mouse_10um"):
            BelljarConfig.load(saved)

    @pytest.mark.parametrize("reference_name", ["averaged_nissl", "single_brain_nissl"])
    def test_reference_of_the_file_atlas_is_refused_with_a_brainglobe_atlas(
        self, reference_name: str
    ) -> None:
        with pytest.raises(ValidationError) as raised:
            AtlasConfig(atlas_name="allen_mouse_10um", reference_name=reference_name)

        message = str(raised.value)
        assert f"reference_name is {reference_name!r}" in message
        assert "the atlas in use is 'allen_mouse_10um', a BrainGlobe atlas" in message
        assert "Use allen_ccfv3_2022_10um as well" in message
        assert "or set reference_name to default, to painted" in message

    def test_brainglobe_atlas_needs_none_of_the_files(self) -> None:
        atlas = AtlasConfig(atlas_name="allen_mouse_10um", reference_name="nissl")

        assert required_atlas_files(atlas) == ()
        with pytest.raises(ValueError, match="served by BrainGlobe"):
            reference_file(atlas)


class TestEnsureAtlasFiles:
    def test_annotation_and_default_reference_are_fetched_into_the_atlas_directory(
        self, small_atlas_files: SmallFiles, weights_source: LocalSource, tmp_path: Path
    ) -> None:
        annotation, averaged, _ = small_atlas_files
        config = _config(tmp_path / "home")
        calls: list[tuple[str, int, int]] = []

        found = ensure_atlas_files(
            config, progress=lambda file, done, total: calls.append((file.name, done, total))
        )

        directory = tmp_path / "home" / "nrrd"
        assert found == AtlasFiles(
            annotation=directory / annotation.file_name, reference=directory / averaged.file_name
        )
        assert hashlib.sha256(found.annotation.read_bytes()).hexdigest() == annotation.sha256
        assert hashlib.sha256(found.reference.read_bytes()).hexdigest() == averaged.sha256
        assert weights_source.paths == ["/annotation_small.nrrd", "/averaged_small.nrrd"]
        assert calls[0] == ("annotation_small", 0, annotation.size)
        assert calls[-1] == ("averaged_small", averaged.size, averaged.size)

    def test_other_reference_is_fetched_when_the_settings_choose_it(
        self, small_atlas_files: SmallFiles, weights_source: LocalSource, tmp_path: Path
    ) -> None:
        _, _, single = small_atlas_files
        config = _config(tmp_path / "home", "single_brain_nissl")

        found = ensure_atlas_files(config)

        assert found.reference == config.atlas_files_dir / single.file_name
        assert weights_source.paths == ["/annotation_small.nrrd", "/single_small.nrrd"]

    def test_file_the_desktop_app_left_is_checked_and_not_downloaded(
        self, small_atlas_files: SmallFiles, weights_source: LocalSource, tmp_path: Path
    ) -> None:
        annotation, averaged, _ = small_atlas_files
        config = _config(tmp_path / "home")
        ensure_atlas_files(config)
        (config.atlas_files_dir / MANIFEST_NAME).unlink()
        requests = len(weights_source.requests)

        ensure_atlas_files(config, fetch=False)

        assert len(weights_source.requests) == requests
        assert file_status(annotation, config.atlas_files_dir).state == "verified"
        assert file_status(averaged, config.atlas_files_dir).state == "verified"

    def test_missing_file_without_fetching_names_the_file_and_the_command(
        self, small_atlas_files: SmallFiles, weights_source: LocalSource, tmp_path: Path
    ) -> None:
        annotation, _, _ = small_atlas_files
        config = _config(tmp_path / "home")

        with pytest.raises(AtlasFileUnavailableError) as raised:
            ensure_atlas_files(config, fetch=False)

        assert raised.value.file is annotation
        assert "annotation_small.nrrd" in str(raised.value)
        assert "belljar atlas fetch" in str(raised.value)
        assert weights_source.requests == []
        assert not config.atlas_files_dir.exists()

    def test_file_that_is_not_the_registered_one_is_refused_and_left(
        self, small_atlas_files: SmallFiles, tmp_path: Path
    ) -> None:
        annotation, _, _ = small_atlas_files
        config = _config(tmp_path / "home")
        config.atlas_files_dir.mkdir(parents=True)
        path = config.atlas_files_dir / annotation.file_name
        path.write_bytes(bytes(annotation.size))

        with pytest.raises(AtlasFileMismatchError) as raised:
            ensure_atlas_files(config)

        assert str(path) in str(raised.value)
        assert "belljar atlas fetch" in str(raised.value)
        assert path.read_bytes() == bytes(annotation.size)

    def test_brainglobe_atlas_has_no_files_to_ensure(self, tmp_path: Path) -> None:
        config = BelljarConfig(
            home_dir=tmp_path / "home", atlas=AtlasConfig(atlas_name="allen_mouse_10um")
        )

        with pytest.raises(ValueError, match="served by BrainGlobe"):
            ensure_atlas_files(config)

    def test_progress_and_fetch_are_taken_by_keyword_only(self, tmp_path: Path) -> None:
        with pytest.raises(TypeError, match="positional"):
            ensure_atlas_files(_config(tmp_path), None, False)

    def test_registry_is_read_when_called(
        self, small_atlas_files: SmallFiles, tmp_path: Path
    ) -> None:
        annotation, averaged, _ = small_atlas_files

        assert atlas_files.required_atlas_files(_config(tmp_path).atlas) == (annotation, averaged)
