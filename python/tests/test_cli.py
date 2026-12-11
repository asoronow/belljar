"""Tests for the belljar command-line interface."""

import csv
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import tifffile
import torch

from belljar import cli
from belljar.atlas import factory
from belljar.atlas.files import AtlasFile
from belljar.cli import main
from belljar.config import AtlasConfig, BelljarConfig
from belljar.io.detection_files import encode_detections
from belljar.io.model_files import WeightFile
from belljar.io.project import Project
from belljar.pipeline import base, project_run
from belljar.pipeline.folders import (
    AlignFolder,
    CollateFolder,
    CountFolder,
    DetectFolder,
    EstimateFolder,
    FolderParams,
)
from belljar.types import DetectionResult, StepResult
from tests import alignment_synthetic as world
from tests import count_synthetic
from tests import registration_synthetic as synthetic
from tests.project_images import write_png
from tests.weights_source import LocalSource

CONSTANT_OUTPUT = [0.5, 0.5, 0.05, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
STEMS = ["brightfield", "intact"]


@pytest.fixture
def constant_model(tmp_path: Path) -> Path:
    """The weights of an estimator that places every section at the same plane."""
    from belljar.estimation.predictor import SliceEstimator

    model = SliceEstimator(num_outputs=9, dropout_rate=0.2, orthogonalize=True, pretrained=False)
    with torch.no_grad():
        model.fc.weight.zero_()
        model.fc.bias.copy_(torch.tensor(CONSTANT_OUTPUT))
    model_path = tmp_path / "constant_model.pt"
    torch.save({"model_state_dict": model.state_dict()}, str(model_path))
    return model_path


@pytest.fixture
def sections(tmp_path: Path) -> Path:
    return world.write_slides(tmp_path / "sections", STEMS)


@pytest.fixture
def detections(tmp_path: Path) -> Path:
    """Two cells for each section, on images of the size of the slides."""
    height, width = synthetic.synthetic_slide(torn=False).tissue.shape
    folder = tmp_path / "detections"
    folder.mkdir()
    for stem in STEMS:
        result = DetectionResult(
            boxes=[[10.0, 10.0, 20.0, 20.0], [100.0, 200.0, 110.0, 210.0]],
            scores=[0.9, 0.9],
            image_width=width,
            image_height=height,
        )
        (folder / f"{stem}.json").write_bytes(encode_detections([result]))
    return folder


@pytest.fixture
def synthetic_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The atlas and the models of the synthetic slides, for commands run from their options.

    Returns:
        The file of the settings, whose home directory holds the stand-in weights.
    """
    home = tmp_path / "home"
    world.place_weights(home)
    world.register_stand_in_weights(monkeypatch)
    world.stand_in_loaders(monkeypatch)
    atlas = world.atlas()
    monkeypatch.setattr(base, "create_atlas_provider", lambda config: atlas)
    monkeypatch.setattr(factory, "create_atlas_provider", lambda config: atlas)
    path = tmp_path / "config.json"
    world.config(home).save(path)
    return path


class TestRunOnAFolder:
    def test_run_end_to_end_with_prepared_detections(
        self,
        tmp_path: Path,
        sections: Path,
        detections: Path,
        constant_model: Path,
        synthetic_world: Path,
    ) -> None:
        output_dir = tmp_path / "run_out"

        code = main(
            [
                "--config", str(synthetic_world),
                "run",
                "--input-dir", str(sections),
                "--output-dir", str(output_dir),
                "--model-path", str(constant_model),
                "--detections-dir", str(detections),
                "--pixel-size-um", "0.65",
                "--no-fetch",
                "--no-fallback",
            ]
        )

        assert code == 0
        estimates = json.loads((output_dir / "estimates" / "estimates.json").read_text())
        assert {a["section_name"] for a in estimates["alignments"]} == set(STEMS)
        assert sorted(path.name for path in (output_dir / "aligned").iterdir()) == sorted(
            f"{kind}_{stem}.{extension}"
            for stem in STEMS
            for kind, extension in (
                ("Annotation", "tif"),
                ("Report", "json"),
                ("Atlas", "png"),
                ("Label", "png"),
                ("Composite", "png"),
            )
        )
        for stem in STEMS:
            report = json.loads((output_dir / "aligned" / f"Report_{stem}.json").read_text())
            assert report["method"] == {"name": "dense", "fallback_reason": None}
        assert not (output_dir / "detections").exists()

        with open(output_dir / "counts" / "count_results.csv", newline="") as file:
            counts = list(csv.DictReader(file))
        assert {row["section"] for row in counts} == set(STEMS)
        assert (output_dir / "counts" / "colocalization.csv").is_file()

        with open(output_dir / "results" / "collated_results.csv", newline="") as file:
            collated = list(csv.DictReader(file))
        assert {row["rollup"] for row in collated} == {"full"}
        assert {row["sections"] for row in collated} == {str(len(STEMS))}

    def test_steps_are_run_in_order_each_on_the_folder_of_the_one_before(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        sections, out = tmp_path / "sections", tmp_path / "out"
        sections.mkdir()
        asked: list[FolderParams] = []

        def ran(config: BelljarConfig, progress: Any, params: FolderParams) -> StepResult:
            asked.append(params)
            if isinstance(params, EstimateFolder):
                params.output_dir.mkdir(parents=True)
                row = {"section_name": "s1", "ap_position": 50, "x_angle": 0.0, "y_angle": 0.0}
                (params.output_dir / "estimates.json").write_text(
                    json.dumps({"alignments": [row], "positions_atlas": world.POSITIONS_ATLAS})
                )
            elif isinstance(params, CountFolder):
                params.output_dir.mkdir(parents=True)
                (params.output_dir / "count_results.csv").write_text("")
            return StepResult(success=True)

        monkeypatch.setattr(cli, "run_folder", ran)
        monkeypatch.setattr(EstimateFolder, "input_errors", lambda self: [])
        monkeypatch.setattr(DetectFolder, "input_errors", lambda self: [])
        monkeypatch.setattr(CountFolder, "input_errors", lambda self: [])

        with caplog.at_level(logging.INFO):
            code = main(
                ["run", "--input-dir", str(sections), "--output-dir", str(out)]
                + ["--model-path", "estimator.pt", "--uncertainty", "--detection-model", "cells.pt"]
                + ["--pixel-size-um", "0.65", "--include-layers", "--polarity", "brightfield"]
                + ["--colocalization", "iou", "--colocalization-threshold", "0.3"]
            )

        assert code == 0
        estimate, align, detect, count, collate = asked
        assert estimate == EstimateFolder(
            input_dir=sections,
            output_dir=out / "estimates",
            model_path=Path("estimator.pt"),
            uncertainty=True,
        )
        assert isinstance(align, AlignFolder)
        assert (align.input_dir, align.output_dir) == (sections, out / "aligned")
        assert [alignment.section_name for alignment in align.alignments] == ["s1"]
        assert align.positions_atlas is not None and align.positions_atlas.planes == world.PLANES
        assert (align.polarity, align.pixel_size_um) == ("brightfield", 0.65)
        assert detect == DetectFolder(
            input_dir=sections, output_dir=out / "detections", model_path=Path("cells.pt")
        )
        assert count == CountFolder(
            predictions_dir=out / "detections",
            annotations_dir=out / "aligned",
            output_dir=out / "counts",
            pixel_size_um=0.65,
            include_layers=True,
            colocalization_method="iou",
            colocalization_threshold=0.3,
        )
        assert collate == CollateFolder(
            input_csv=out / "counts" / "count_results.csv",
            output_dir=out / "results",
            include_layers=True,
        )
        told = [record.getMessage() for record in caplog.records]
        assert [line for line in told if line.startswith("===")] == [
            "=== Step 1/5: Estimate ===",
            "=== Step 2/5: Align ===",
            "=== Step 3/5: Detect ===",
            "=== Step 4/5: Count ===",
            "=== Step 5/5: Collate ===",
            "=== Pipeline complete ===",
        ]
        assert "Step 'Estimate' completed successfully" in told
        assert f"Results: {out / 'results'}" in told

    def test_run_without_a_pixel_size_exits_1_before_any_step_and_writes_nothing(
        self,
        tmp_path: Path,
        sections: Path,
        detections: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        asked: list[FolderParams] = []
        monkeypatch.setattr(cli, "run_folder", lambda *given: asked.append(given[-1]))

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
        assert asked == []
        assert any("pixel_size_um" in record.getMessage() for record in caplog.records)
        assert not (tmp_path / "run_out").exists()

    def test_run_without_cells_to_count_or_a_model_to_detect_them_is_refused(
        self, tmp_path: Path, sections: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        code = main(
            ["run", "--input-dir", str(sections), "--output-dir", str(tmp_path / "run_out")]
            + ["--pixel-size-um", "0.65"]
        )

        assert code == 1
        assert "one of --detection-model and --detections-dir is required" in caplog.text
        assert not (tmp_path / "run_out").exists()


class TestFolderCommands:
    @pytest.fixture
    def config(self, tmp_path: Path) -> str:
        path = tmp_path / "config.json"
        BelljarConfig(home_dir=tmp_path / "home").save(path)
        return str(path)

    def test_max_projection_writes_a_plane_for_each_stack(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        stacks = tmp_path / "stacks"
        stacks.mkdir()
        stack = np.ones((4, 16, 16), dtype=np.uint16)
        tifffile.imwrite(
            stacks / "s1.tif", stack, photometric="minisblack", metadata={"axes": "ZYX"}
        )

        with caplog.at_level(logging.INFO):
            code = main(
                ["max_projection", "--input-dir", str(stacks), "--output-dir", str(tmp_path / "o")]
            )

        assert code == 0
        assert tifffile.imread(tmp_path / "o" / "s1.tif").shape == (16, 16)
        told = [record.getMessage() for record in caplog.records]
        assert "Step 'Max Projection' completed successfully" in told
        assert f"Output: {tmp_path / 'o'}" in told

    def test_command_on_a_folder_that_is_not_there_exits_1_and_says_so(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        absent = tmp_path / "absent"

        code = main(
            ["max_projection", "--input-dir", str(absent), "--output-dir", str(tmp_path / "o")]
        )

        assert code == 1
        assert f"Validation error: Input directory does not exist: {absent}" in caplog.text
        assert not (tmp_path / "o").exists()

    def test_sharpen_takes_its_options_and_writes_a_tiff_for_each_image(
        self, tmp_path: Path
    ) -> None:
        images = tmp_path / "images"
        images.mkdir()
        cv2.imwrite(str(images / "s1.png"), np.full((32, 32), 90, dtype=np.uint8))

        code = main(
            ["sharpen", "--input-dir", str(images), "--output-dir", str(tmp_path / "sharp")]
            + ["--equalize", "--radius", "2", "--amount", "1.5"]
        )

        assert code == 0
        assert tifffile.imread(tmp_path / "sharp" / "s1.tif").shape == (32, 32)

    def test_estimate_writes_the_table_of_estimates_with_the_hemisphere_asked_for(
        self, tmp_path: Path, sections: Path, constant_model: Path, config: str
    ) -> None:
        code = main(
            ["--config", config, "estimate", "--input-dir", str(sections)]
            + ["--output-dir", str(tmp_path / "estimates"), "--model-path", str(constant_model)]
            + ["--hemisphere", "R"]
        )

        assert code == 0
        table = json.loads((tmp_path / "estimates" / "estimates.json").read_text())
        assert [row["section_name"] for row in table["alignments"]] == STEMS
        assert {row["hemisphere"] for row in table["alignments"]} == {"R"}

    def test_estimate_with_a_model_that_is_not_there_exits_1(
        self, tmp_path: Path, sections: Path, config: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        absent = tmp_path / "absent.pt"

        code = main(
            ["--config", config, "estimate", "--input-dir", str(sections)]
            + ["--output-dir", str(tmp_path / "estimates"), "--model-path", str(absent)]
        )

        assert code == 1
        assert f"Validation error: Model file not found: {absent}" in caplog.text

    def test_align_reads_the_estimates_and_writes_the_labels_of_each_section(
        self, tmp_path: Path, sections: Path, synthetic_world: Path
    ) -> None:
        estimates = tmp_path / "estimates.json"
        estimates.write_text(
            json.dumps(
                {"alignments": world.rows(["intact"]), "positions_atlas": world.POSITIONS_ATLAS}
            )
        )

        code = main(
            ["--config", str(synthetic_world), "align", "--input-dir", str(sections)]
            + ["--output-dir", str(tmp_path / "aligned"), "--estimates", str(estimates)]
            + ["--pixel-size-um", "0.65", "--polarity", "fluorescence"]
        )

        assert code == 0
        assert sorted(path.name for path in (tmp_path / "aligned").iterdir()) == [
            "Annotation_intact.tif",
            "Atlas_intact.png",
            "Composite_intact.png",
            "Label_intact.png",
            "Report_intact.json",
        ]
        report = json.loads((tmp_path / "aligned" / "Report_intact.json").read_text())
        assert report["polarity"]["source"] == "user"

    def test_align_without_the_weights_fails_and_says_why_with_or_without_the_fallback_option(
        self,
        tmp_path: Path,
        sections: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        home = tmp_path / "home"
        config = tmp_path / "config.json"
        BelljarConfig(home_dir=home).save(config)
        world.register_stand_in_weights(monkeypatch)
        atlas = world.atlas()
        monkeypatch.setattr(base, "create_atlas_provider", lambda config: atlas)
        estimates = tmp_path / "estimates.json"
        estimates.write_text(
            json.dumps(
                {"alignments": world.rows(["intact"]), "positions_atlas": world.POSITIONS_ATLAS}
            )
        )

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
        assert "Step 'Align' failed" in errors
        assert "  The model Test weights sam_stand_in.pth is not ready on this machine." in errors
        assert any("no download was asked for" in error for error in errors)
        assert list((tmp_path / "aligned").iterdir()) == []
        assert not home.exists()

    def test_align_with_estimates_that_cannot_be_read_exits_1(
        self, tmp_path: Path, sections: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        estimates = tmp_path / "estimates.json"
        estimates.write_text("{}")

        code = main(
            ["align", "--input-dir", str(sections), "--output-dir", str(tmp_path / "aligned")]
            + ["--estimates", str(estimates)]
        )

        assert code == 1
        assert f"{estimates} has no 'alignments' list" in caplog.text
        assert not (tmp_path / "aligned").exists()

    def test_detect_with_a_model_that_is_not_there_exits_1(
        self, tmp_path: Path, sections: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        absent = tmp_path / "absent.pt"

        code = main(
            ["detect", "--input-dir", str(sections), "--output-dir", str(tmp_path / "cells")]
            + ["--model-path", str(absent), "--no-visualizations"]
        )

        assert code == 1
        assert f"Validation error: Model file does not exist: {absent}" in caplog.text
        assert not (tmp_path / "cells").exists()

    def test_detect_builds_the_request_its_options_state(
        self, tmp_path: Path, sections: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        weights = tmp_path / "cells.pt"
        weights.write_bytes(b"weights")
        asked: list[FolderParams] = []

        def ran(config: BelljarConfig, progress: Any, params: FolderParams) -> StepResult:
            asked.append(params)
            return StepResult(success=True)

        monkeypatch.setattr(cli, "run_folder", ran)

        code = main(
            ["detect", "--input-dir", str(sections), "--output-dir", str(tmp_path / "cells")]
            + ["--model-path", str(weights), "--no-visualizations"]
        )

        assert code == 0
        assert asked == [
            DetectFolder(
                input_dir=sections,
                output_dir=tmp_path / "cells",
                model_path=weights,
                save_visualizations=False,
            )
        ]

    def test_count_writes_its_tables_from_the_two_folders(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        atlas = count_synthetic.atlas()
        monkeypatch.setattr(factory, "create_atlas_provider", lambda config: atlas)
        predictions, annotations = count_synthetic.write_section(tmp_path, "s1")

        code = main(
            ["count", "--predictions-dir", str(predictions), "--annotations-dir", str(annotations)]
            + ["--output-dir", str(tmp_path / "counts"), "--pixel-size-um", "0.65"]
            + ["--include-layers", "--colocalization", "centroid_in_box"]
        )

        assert code == 0
        rows = count_synthetic.read_table(tmp_path / "counts" / "count_results.csv")
        assert {row["section"] for row in rows} == {"s1"}
        assert "A1" in {row["acronym"] for row in rows}
        assert (tmp_path / "counts" / "colocalization.csv").is_file()

    def test_count_without_a_pixel_size_exits_1_and_writes_nothing(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        predictions, annotations = count_synthetic.write_section(tmp_path, "s1")

        code = main(
            ["count", "--predictions-dir", str(predictions), "--annotations-dir", str(annotations)]
            + ["--output-dir", str(tmp_path / "counts")]
        )

        assert code == 1
        assert "Invalid arguments" in caplog.text and "pixel_size_um" in caplog.text
        assert not (tmp_path / "counts").exists()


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
        assert main(["--config", config, "run"]) == 1


class TestCollate:
    def test_count_files_are_added_up_into_one_table_in_the_output_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        atlas = count_synthetic.atlas()
        monkeypatch.setattr(factory, "create_atlas_provider", lambda config: atlas)
        for name in ("s1", "s2"):
            count_synthetic.write_section(tmp_path, name)
        assert count_synthetic.count_in_project(tmp_path).success
        counts = tmp_path / "project" / "counts" / "count_results.csv"

        with caplog.at_level(logging.INFO):
            code = main(
                ["collate", "--input-csv", str(counts), "--output-dir", str(tmp_path / "out")]
            )

        assert code == 0
        rows = count_synthetic.read_table(tmp_path / "out" / "collated_results.csv")
        assert "Step 'Collate' completed successfully" in caplog.text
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
