"""Tests for the belljar command-line interface."""

from pathlib import Path

import pytest

from belljar.atlas.files import AtlasFile
from belljar.cli import main
from belljar.config import AtlasConfig, BelljarConfig
from belljar.io.model_files import WeightFile
from tests.weights_source import LocalSource

CONSTANT_OUTPUT = [0.5, 0.5, 0.05, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
STEMS = ["sec_a", "sec_b"]


class TestModels:
    @pytest.fixture
    def home(self, tmp_path: Path) -> Path:
        return tmp_path / "home"

    @pytest.fixture
    def config(self, tmp_path: Path, home: Path) -> str:
        path = tmp_path / "config.json"
        BelljarConfig(home_dir=home).save(path)
        return str(path)

    def test_status_lists_missing_files_without_fetching_them(
        self,
        small_registry: tuple[WeightFile, WeightFile],
        weights_source: LocalSource,
        config: str,
        home: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        assert main(["--config", config, "models", "status"]) == 0

        lines = capsys.readouterr().out.splitlines()
        assert lines[0] == f"Models directory: {home / 'models'}"
        assert lines[1].split(maxsplit=4) == [
            "sam_small.pth",
            "missing",
            "0.0",
            "MB",
            "Test weights sam_small.pth (Apache-2.0)",
        ]
        assert lines[2].split()[:2] == ["dinov2_small.safetensors", "missing"]
        assert len(lines) == 3
        assert weights_source.requests == []
        assert not home.exists()

    def test_fetch_downloads_what_is_missing_and_shows_progress(
        self,
        small_registry: tuple[WeightFile, WeightFile],
        weights_source: LocalSource,
        config: str,
        home: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        sam, dinov2 = small_registry

        assert main(["--config", config, "models", "fetch"]) == 0

        captured = capsys.readouterr()
        assert (home / "models" / sam.file_name).stat().st_size == sam.size
        assert (home / "models" / dinov2.file_name).stat().st_size == dinov2.size
        assert weights_source.paths == ["/sam_small.pth", "/dinov2_small.safetensors"]
        assert [line.split()[1] for line in captured.out.splitlines()[1:]] == ["verified"] * 2
        assert "[  0.0%] sam_small.pth 0.0 MB of 0.0 MB" in captured.err
        assert "[100.0%] dinov2_small.safetensors 0.0 MB of 0.0 MB\n" in captured.err


class TestAtlas:
    @pytest.fixture
    def home(self, tmp_path: Path) -> Path:
        return tmp_path / "home"

    @staticmethod
    def _config(tmp_path: Path, home: Path, atlas: AtlasConfig) -> str:
        path = tmp_path / "config.json"
        BelljarConfig(home_dir=home, atlas=atlas).save(path)
        return str(path)

    @pytest.fixture
    def config(self, tmp_path: Path, home: Path) -> str:
        return self._config(tmp_path, home, AtlasConfig(atlas_name="allen_ccfv3_2022_10um"))

    def test_status_lists_the_files_of_the_configured_reference_without_fetching(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        weights_source: LocalSource,
        config: str,
        home: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        assert main(["--config", config, "atlas", "status"]) == 0

        lines = capsys.readouterr().out.splitlines()
        assert lines[0] == f"Atlas files directory: {home / 'nrrd'}"
        assert lines[1].split(maxsplit=4) == [
            "annotation_small.nrrd",
            "missing",
            "0.0",
            "MB",
            "Test atlas annotation_small.nrrd (CC-BY-4.0)",
        ]
        assert lines[2].split()[:2] == ["averaged_small.nrrd", "missing"]
        assert lines[3] == f"Atlas cache directory: {home / 'atlas_cache'}"
        assert [line.split(maxsplit=1) for line in lines[4:6]] == [
            ["annotation_small.nrrd", "not decoded"],
            ["averaged_small.nrrd", "not decoded"],
        ]
        assert weights_source.requests == []
        assert not home.exists()

    def test_fetch_downloads_what_is_missing_and_shows_progress(
        self,
        small_atlas_files: tuple[AtlasFile, AtlasFile, AtlasFile],
        weights_source: LocalSource,
        config: str,
        home: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        annotation, averaged, _ = small_atlas_files

        assert main(["--config", config, "atlas", "fetch"]) == 0

        captured = capsys.readouterr()
        assert (home / "nrrd" / annotation.file_name).stat().st_size == annotation.size
        assert (home / "nrrd" / averaged.file_name).stat().st_size == averaged.size
        assert weights_source.paths == ["/annotation_small.nrrd", "/averaged_small.nrrd"]
        lines = captured.out.splitlines()
        assert [line.split()[1] for line in lines[1:3]] == ["verified"] * 2
        assert "[  0.0%] annotation_small.nrrd 0.0 MB of 0.0 MB" in captured.err
        assert "[100.0%] averaged_small.nrrd 0.0 MB of 0.0 MB\n" in captured.err
