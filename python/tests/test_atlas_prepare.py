"""Making the atlas ready ahead of its first use, and telling how far along it is."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

import numpy as np

from belljar.atlas import files as atlas_files
from belljar.atlas.file_provider import FileAtlasProvider
from belljar.atlas.files import AtlasFile, AtlasFileUnavailableError
from belljar.atlas.nrrd_cache import UnsupportedNrrdError
from belljar.atlas.prepare import atlas_status, prepare_atlas
from belljar.config import AtlasConfig, BelljarConfig
from tests import atlas_source

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

    from tests.weights_source import LocalSource

SmallFiles = tuple[AtlasFile, AtlasFile, AtlasFile]


def _config(home: Path, reference_name: str = "default") -> BelljarConfig:
    return BelljarConfig(
        home_dir=home,
        atlas=AtlasConfig(atlas_name="allen_ccfv3_2022_10um", reference_name=reference_name),
    )


class TestPrepareAtlas:
    def test_files_are_fetched_then_decoded_and_the_atlas_is_ready(
        self, small_atlas_files: SmallFiles, weights_source: LocalSource, tmp_path: Path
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

    def test_atlas_that_is_ready_is_left_alone(
        self, small_atlas_files: SmallFiles, weights_source: LocalSource, tmp_path: Path
    ) -> None:
        config = _config(tmp_path / "home")
        prepare_atlas(config)
        requests = len(weights_source.requests)
        events: list[object] = []

        errors = prepare_atlas(
            config,
            download=lambda *call: events.append(call),
            decode=lambda *call: events.append(call),
        )

        assert errors == []
        assert events == []
        assert len(weights_source.requests) == requests

    def test_nothing_is_decoded_while_a_file_is_missing(
        self,
        small_atlas_files: SmallFiles,
        weights_source: LocalSource,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        absent = atlas_source.atlas_file(
            b"not served", "absent.nrrd", weights_source.url("absent.nrrd")
        )
        monkeypatch.setattr(atlas_files, "ANNOTATION_2022", absent)
        config = _config(tmp_path / "home")
        decoded: list[object] = []

        errors = prepare_atlas(config, decode=lambda *call: decoded.append(call))

        assert [type(error) for error in errors] == [AtlasFileUnavailableError]
        assert decoded == []
        assert [volume.file.state for volume in atlas_status(config)] == ["missing", "verified"]
        assert [volume.cache_built for volume in atlas_status(config)] == [False, False]
        assert not config.atlas_cache_dir.exists()

    def test_file_that_cannot_be_decoded_is_reported_and_not_raised(
        self,
        small_atlas_files: SmallFiles,
        weights_source: LocalSource,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        _, _, single = small_atlas_files
        signed = atlas_source.nrrd_bytes(np.zeros((7, 5, 6), dtype=np.int16), tmp_path)
        undecodable = atlas_source.served_atlas_file(weights_source, signed, "signed.nrrd")
        monkeypatch.setattr(
            atlas_files,
            "REFERENCE_FILES",
            {"averaged_nissl": undecodable, "single_brain_nissl": single},
        )

        errors = prepare_atlas(_config(tmp_path / "home"))

        assert [type(error) for error in errors] == [UnsupportedNrrdError]

    def test_brainglobe_atlas_is_left_to_brainglobe(
        self, weights_source: LocalSource, tmp_path: Path
    ) -> None:
        config = BelljarConfig(
            home_dir=tmp_path / "home", atlas=AtlasConfig(atlas_name="allen_mouse_10um")
        )

        assert prepare_atlas(config) == []
        assert atlas_status(config) == []
        assert weights_source.requests == []
        assert not config.home_dir.exists()


class TestAtlasStatus:
    def test_status_tells_the_file_and_its_cache_and_changes_nothing(
        self, small_atlas_files: SmallFiles, weights_source: LocalSource, tmp_path: Path
    ) -> None:
        annotation, _, single = small_atlas_files
        config = _config(tmp_path / "home", "single_brain_nissl")

        annotation_status, reference_status = atlas_status(config)

        assert annotation_status.file.file is annotation
        assert reference_status.file.file is single
        assert annotation_status.file.state == "missing"
        assert annotation_status.cache_built is False
        assert annotation_status.cache_path == (
            config.atlas_cache_dir / f"annotation_small.{annotation.sha256}.c-order.npy"
        )
        assert weights_source.requests == []
        assert not config.home_dir.exists()

    def test_cache_of_one_reference_does_not_count_for_the_other(
        self, small_atlas_files: SmallFiles, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        prepare_atlas(_config(home))

        _, single_status = atlas_status(_config(home, "single_brain_nissl"))

        assert (single_status.file.state, single_status.cache_built) == ("missing", False)


class TestLazyDecode:
    def test_provider_decodes_on_first_use_and_logs_the_file_and_the_time_it_took(
        self,
        small_atlas_files: SmallFiles,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        config = _config(tmp_path / "home")
        atlas_files.ensure_atlas_files(config)
        provider = FileAtlasProvider(config)

        with caplog.at_level(logging.INFO, logger="belljar.atlas.nrrd_cache"):
            _ = provider.annotation

        messages = [
            record.getMessage()
            for record in caplog.records
            if record.name == "belljar.atlas.nrrd_cache" and record.levelno == logging.INFO
        ]
        assert len(messages) == 2
        assert messages[0].startswith("Decoding ")
        assert "annotation_small.nrrd" in messages[0]
        assert re.fullmatch(r"Decoded annotation_small\.nrrd in \d+\.\d s", messages[1])

    def test_provider_prepares_both_volumes(
        self, small_atlas_files: SmallFiles, tmp_path: Path
    ) -> None:
        config = _config(tmp_path / "home")
        atlas_files.ensure_atlas_files(config)

        FileAtlasProvider(config).prepare()

        assert [volume.cache_built for volume in atlas_status(config)] == [True, True]
