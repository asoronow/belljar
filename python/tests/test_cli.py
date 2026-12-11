"""Tests for the belljar command-line interface."""

import csv
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import pytest
import torch

from belljar.atlas.files import AtlasFile
from belljar.cli import main
from belljar.config import AtlasConfig, BelljarConfig
from belljar.io.detection_files import encode_detections
from belljar.registration.weights import WeightFile
from belljar.types import DetectionResult
from tests.weights_source import LocalSource

CONSTANT_OUTPUT = [0.5, 0.5, 0.05, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
STEMS = ["sec_a", "sec_b"]


@pytest.fixture
def constant_model(tmp_path: Path) -> Path:
    from belljar.estimation.predictor import SliceEstimator

    model = SliceEstimator(num_outputs=9, dropout_rate=0.2, orthogonalize=True, pretrained=False)
    with torch.no_grad():
        model.fc.weight.zero_()
        model.fc.bias.copy_(torch.tensor(CONSTANT_OUTPUT))
    model_path = tmp_path / "constant_model.pt"
    torch.save({"model_state_dict": model.state_dict()}, str(model_path))
    return model_path


@pytest.fixture
def sections(tmp_path: Path, structured_tissue) -> Path:
    img_dir = tmp_path / "sections"
    img_dir.mkdir()
    for stem in STEMS:
        cv2.imwrite(str(img_dir / f"{stem}.png"), structured_tissue)
    return img_dir


@pytest.fixture
def detections(tmp_path: Path) -> Path:
    pred_dir = tmp_path / "detections"
    pred_dir.mkdir()
    for stem in STEMS:
        result = DetectionResult(
            boxes=[[10.0, 10.0, 20.0, 20.0], [100.0, 200.0, 110.0, 210.0]],
            scores=[0.9, 0.9],
            image_width=256,
            image_height=256,
        )
        (pred_dir / f"{stem}.json").write_bytes(encode_detections([result]))
    return pred_dir


@pytest.fixture
def fast_config(tmp_path: Path) -> Path:
    config = BelljarConfig(home_dir=tmp_path / "home")
    config.registration.processing_resolution = 128
    config.registration.rigid_iterations = 5
    config.registration.affine_iterations = 5
    config.registration.bspline_iterations = 5
    config.registration.bspline_grid_size = 3
    path = tmp_path / "config.json"
    config.save(path)
    return path


class TestRunPipeline:
    def test_run_end_to_end_with_prepared_detections(
        self, tmp_path, sections, detections, constant_model, fast_config, structured_provider
    ) -> None:
        output_dir = tmp_path / "run_out"
        with patch(
            "belljar.pipeline.base.create_atlas_provider", return_value=structured_provider
        ):
            code = main(
                [
                    "--config", str(fast_config),
                    "run",
                    "--input-dir", str(sections),
                    "--output-dir", str(output_dir),
                    "--model-path", str(constant_model),
                    "--detections-dir", str(detections),
                    "--pixel-size-um", "0.65",
                    "--no-fetch",
                ]
            )
        assert code == 0

        estimates = json.loads((output_dir / "estimates" / "estimates.json").read_text())
        assert {a["section_name"] for a in estimates["alignments"]} == set(STEMS)
        for stem in STEMS:
            report = json.loads((output_dir / "aligned" / f"Report_{stem}.json").read_text())
            assert report["method"]["name"] == "classical"
            assert "no download was asked for" in report["method"]["fallback_reason"]
        assert not (tmp_path / "home").exists()

        with open(output_dir / "counts" / "count_results.csv", newline="") as file:
            counts = list(csv.DictReader(file))
        assert {row["section"] for row in counts} == set(STEMS)
        assert (output_dir / "counts" / "colocalization.csv").is_file()

        with open(output_dir / "results" / "collated_results.csv", newline="") as file:
            collated = list(csv.DictReader(file))
        assert {row["rollup"] for row in collated} == {"full"}
        assert {row["sections"] for row in collated} == {str(len(STEMS))}
        total = sum(int(row["count"]) for row in collated)
        assert total == 2 * len(STEMS)


class TestRefusals:
    def test_run_without_a_pixel_size_exits_1_before_any_step_and_writes_nothing(
        self, tmp_path: Path, sections, detections, caplog
    ) -> None:
        with patch("belljar.pipeline.estimate.EstimateStep.run") as estimate:
            code = main(
                [
                    "run",
                    "--input-dir",
                    str(sections),
                    "--output-dir",
                    str(tmp_path / "run_out"),
                    "--model-path",
                    str(tmp_path / "model.pt"),
                    "--detections-dir",
                    str(detections),
                ]
            )

        assert code == 1
        estimate.assert_not_called()
        assert any("pixel_size_um" in record.getMessage() for record in caplog.records)
        assert not (tmp_path / "run_out").exists()

    def test_align_that_may_not_fall_back_fails_and_says_why(
        self, tmp_path: Path, sections: Path, structured_provider, caplog
    ) -> None:
        home = tmp_path / "home"
        config = tmp_path / "config.json"
        BelljarConfig(home_dir=home).save(config)
        estimates = tmp_path / "estimates.json"
        row = {"section_name": STEMS[0], "ap_position": 50, "x_angle": 0.0, "y_angle": 0.0}
        estimates.write_text(json.dumps({"alignments": [row]}))

        with patch(
            "belljar.pipeline.base.create_atlas_provider", return_value=structured_provider
        ):
            code = main(
                [
                    "--config", str(config),
                    "align",
                    "--input-dir", str(sections),
                    "--output-dir", str(tmp_path / "aligned"),
                    "--estimates", str(estimates),
                    "--no-fetch",
                    "--no-fallback",
                ]
            )

        assert code == 1
        errors = [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]
        assert any("weights of the dense registration are unavailable" in e for e in errors)
        assert any("no download was asked for" in error for error in errors)
        assert list((tmp_path / "aligned").iterdir()) == []
        assert not home.exists()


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
