"""Tests for the belljar command-line interface."""

import logging
from pathlib import Path
from typing import Any

import pytest

from belljar.atlas import factory
from belljar.atlas.files import AtlasFile
from belljar.cli import main
from belljar.config import AtlasConfig, BelljarConfig
from belljar.io.model_files import WeightFile
from belljar.io.project import Project
from belljar.pipeline import project_run
from belljar.types import StepResult
from tests import count_synthetic
from tests.project_images import write_png
from tests.weights_source import LocalSource


class TestRun:
    @pytest.fixture
    def config(self, tmp_path: Path) -> str:
        path = tmp_path / "config.json"
        BelljarConfig(home_dir=tmp_path / "home").save(path)
        return str(path)

    @pytest.fixture
    def brain(self, tmp_path: Path) -> Path:
        images = [write_png(tmp_path / f"{stem}.png") for stem in ("s1", "s2")]
        return Project.create(tmp_path / "brain", images).folder

    def test_steps_are_run_in_order_in_the_project_each_asked_what_the_options_say(
        self, config: str, brain: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asked: list[tuple[str, dict[str, Any]]] = []

        def ran(name: str, settings: Any, params: Any, progress: Any, make: Any) -> StepResult:
            asked.append((name, params.model_dump(exclude_unset=True, exclude={"project"})))
            assert params.project == brain
            return StepResult(success=True)

        monkeypatch.setattr(project_run, "run_in_project", ran)

        code = main(
            ["--config", config, "run", "--project", str(brain), "--polarity", "brightfield"]
            + ["--detection-model", "cells.pt", "--pixel-size-um", "0.65", "--include-layers"]
        )

        assert code == 0
        assert asked == [
            ("estimate", {"model_path": None, "uncertainty": False}),
            ("align", {"polarity": "brightfield"}),
            ("detect", {"model_path": Path("cells.pt")}),
            ("count", {"include_layers": True, "pixel_size_um": 0.65}),
        ]

    def test_run_stops_at_the_step_that_fails_and_says_why(
        self, config: str, brain: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.ERROR):
            code = main(["--config", config, "run", "--project", str(brain)])

        assert code == 1
        assert "Step 'estimate' failed" in caplog.text
        assert "Step 'align'" not in caplog.text
        assert Project.open(brain).state.sections[0].steps == {}

    def test_run_without_a_project_is_refused(self, config: str) -> None:
        with pytest.raises(SystemExit) as refused:
            main(["--config", config, "run"])

        assert refused.value.code == 2


class TestCollate:
    def test_count_files_are_added_up_into_one_table_in_the_output_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        atlas = count_synthetic.atlas()
        monkeypatch.setattr(factory, "create_atlas_provider", lambda config: atlas)
        for name in ("s1", "s2"):
            count_synthetic.write_section(tmp_path, name)
        assert count_synthetic.count_in_project(tmp_path).success
        counts = tmp_path / "project" / "counts" / "count_results.csv"

        code = main(["collate", "--input-csv", str(counts), "--output-dir", str(tmp_path / "out")])

        assert code == 0
        rows = count_synthetic.read_table(tmp_path / "out" / "collated_results.csv")
        assert {row["sections"] for row in rows} == {"2"}
        assert {row["acronym"]: row["count"] for row in rows if row["channel"] == "0"} == {
            "root": "20",
            "A": "12",
            "B": "8",
            "outside": "4",
        }

    def test_file_that_is_not_there_is_refused(self, tmp_path: Path) -> None:
        absent = str(tmp_path / "absent.csv")

        assert main(["collate", "--input-csv", absent, "--output-dir", str(tmp_path)]) == 1
        assert not (tmp_path / "collated_results.csv").exists()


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
